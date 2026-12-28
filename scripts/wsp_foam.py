"""WSP Arm B: FOAM (arXiv:2611.16905) vs Adam at equal wall clock on the same slice.

FOAM update for W in R^{m x n} (Algorithm 1 of the paper):
    R <- b2 R + (1-b2) G^T G                       input-side factor (n x n)
    if t % pf == 0 and off(Q^T R Q) > tol: Q <- eigh(R)
    M <- b1 M + (1-b1) G                           first moment
    G_rot <- G Q ,  M_rot <- M Q
    r <- b2 r + (1-b2) mean_j(G_rot^2)             (m,)
    c <- b2 c + (1-b2) mean_i(G_rot^2)             (n,)
    r_hat, c_hat, M_hat bias-corrected
    tau <- tr(R) / (||r_hat||_1 ||c_hat||_1)
    v_hat <- tau r_hat c_hat^T                     factored second moment
    U_rot <- M_hat_rot / (sqrt(v_hat) + eps)
    W <- W - lr * U_rot Q^T

Params that are not 2D or whose input side is too large (bank 16x4096, gab.mix 128x2176,
small vectors, 3D tensors) fall back to Adam with the same (b1,b2,eps) so the only
difference is the preconditioner. Decoupled weight decay is 0 for both optimizers.

Protocol:
  * fit rows: deterministic sample of --fit-rows from <fit-data>:<fit-split> (TRAIN rows),
    identical minibatch order for both optimizers;
  * val rows: <val-data>:validation[:val-rows], used for reporting + retention guard only;
  * objective: policy soft-MultiPV CE + masked HL-Gauss value CE (same as eval_weights),
    model.eval() (S1 jitter/S2 uniformity are from-scratch regularizers and are off);
  * both optimizers get the same wall-clock budget per config (eval time counted);
  * phase 1 lr sweep picks the best lr per optimizer, phase 2 is the equal-wall-clock run.

Usage:
  python scripts/wsp_foam.py --sweep-seconds 40 --seconds 600 \
      --out results/prototype/wsp_foam_stage3.json
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from chess_model.features import PackedShard, move  # noqa: E402
from chess_model.model import HLGaussTarget, legal_mask_full, move_logits_full  # noqa: E402
from wsp_proto import eval_weights, load_model  # noqa: E402

NEG_INF = -1e9
KEYS = ("piece", "ep", "stm", "castling", "halfmove", "rep", "slots")


def foam_eligible(name: str, p: torch.Tensor) -> bool:
    if p.ndim != 2:
        return False
    m, n = p.shape
    return min(m, n) >= 16 and n <= 1024


class FoamOptimizer:
    """FOAM on eligible 2D weights, Adam fallback elsewhere (no weight decay)."""

    def __init__(self, model, lr, b1=0.9, b2=0.95, eps=1e-8, pf=10, tol=0.01, mode="foam"):
        self.lr, self.b1, self.b2, self.eps, self.pf, self.tol = lr, b1, b2, eps, pf, tol
        self.mode = mode
        self.t = 0
        self.specs = []
        for name, p in model.named_parameters():
            p.requires_grad_(True)
            use_foam = mode == "foam" and foam_eligible(name, p)
            d = {"name": name, "p": p, "foam": use_foam,
                 "M": torch.zeros_like(p, dtype=torch.float32)}
            if use_foam:
                m, n = p.shape
                d["R"] = torch.zeros(n, n, device=p.device, dtype=torch.float32)
                d["Q"] = torch.eye(n, device=p.device, dtype=torch.float32)
                d["r"] = torch.zeros(m, device=p.device, dtype=torch.float32)
                d["c"] = torch.zeros(n, device=p.device, dtype=torch.float32)
            else:
                d["V"] = torch.zeros_like(p, dtype=torch.float32)
            self.specs.append(d)

    @property
    def n_foam_params(self):
        return sum(d["p"].numel() for d in self.specs if d["foam"])

    @torch.no_grad()
    def step(self):
        self.t += 1
        t = self.t
        b1, b2, eps, lr = self.b1, self.b2, self.eps, self.lr
        for d in self.specs:
            p = d["p"]
            g = p.grad
            if g is None:
                continue
            g = g.float()
            d["M"].mul_(b1).add_(g, alpha=1.0 - b1)
            if not d["foam"]:
                v = d["V"]
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                mh = d["M"] / (1.0 - b1 ** t)
                vh = v / (1.0 - b2 ** t)
                p.add_(mh / (vh.sqrt() + eps), alpha=-lr)
                continue
            R, Q = d["R"], d["Q"]
            R.addmm_(g.T, g, beta=b2, alpha=1.0 - b2)
            if t % self.pf == 0:
                B = Q.T @ R @ Q
                off = float((B - torch.diag(torch.diagonal(B))).norm() / B.norm().clamp_min(1e-30))
                if off > self.tol:
                    Q = torch.linalg.eigh(R).eigenvectors
                    d["Q"] = Q
            G_rot = g @ Q
            M_rot = d["M"] @ Q
            sq = G_rot * G_rot
            d["r"].mul_(b2).add_(sq.mean(dim=1), alpha=1.0 - b2)
            d["c"].mul_(b2).add_(sq.mean(dim=0), alpha=1.0 - b2)
            bc2 = 1.0 - b2 ** t
            r_hat = d["r"] / bc2
            c_hat = d["c"] / bc2
            M_hat = M_rot / (1.0 - b1 ** t)
            # trace matching at the bias-corrected scale (deviation from Alg.1: tr(R)/(1-b2^t)
            # instead of tr(R), avoiding the 1/(1-b2^t)=20x step inflation at t=1)
            tau = float(torch.diagonal(R).sum()) / bc2 / float(
                (r_hat.sum().abs() * c_hat.sum().abs()).clamp_min(1e-30))
            v_hat = tau * torch.outer(r_hat, c_hat)
            U_rot = M_hat / (v_hat.sqrt() + eps)
            p.add_(U_rot @ Q.T, alpha=-lr)


def compute_loss(model, cfg, hlg, shard, idx, device, use_bf16):
    b = move(shard.batch(idx), device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
        out = model(**{k: b[k] for k in KEYS})
    plane, promo = out["plane"].float(), out["promo"].float()
    mask = legal_mask_full(b["legal"], b["piece"])
    logits = move_logits_full(plane, promo).float().masked_fill(~mask, NEG_INF)
    logp = F.log_softmax(logits, dim=-1)
    nt = b["n_tgt"]
    ar = torch.arange(b["tgt_move"].shape[1], device=device)[None, :]
    valid = (ar < nt[:, None]).float()
    tg = b["tgt_move"].clamp(0, logits.shape[1] - 1)
    nll = -(logp.gather(-1, tg) * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    v = hlg.value_from_score(b["score"], b["stm"], b["flags"])
    ce, _ = hlg.loss(out["value_logits"], v)
    vw = (b["flags"] & 1).float()
    loss = nll.mean() + (ce * vw).sum() / vw.sum().clamp_min(1.0)
    return loss


def run_config(args, ckpt_path, cfg0, fit_shard, fit_idx, val_shard, val_idx,
               device, use_bf16, mode, lr, seconds, val_every, do_guard,
               base_val, tag):
    """Train one optimizer config for `seconds` wall clock; return trajectory + best state."""
    t_start = time.time()
    model, cfg, sd = load_model(ckpt_path, device)
    model.eval()
    hlg = HLGaussTarget(bins=cfg.value_bins, device=device)
    opt = FoamOptimizer(model, lr=lr, mode=mode)
    order = np.random.default_rng(args.step_seed).permutation(len(fit_idx))
    ptr = 0
    batch = args.batch
    traj, steps = [], 0
    best = None
    best_state = None
    guard_tripped = False
    last_val_t = -1e9
    loss_acc, loss_n = 0.0, 0
    while True:
        elapsed = time.time() - t_start
        if elapsed >= seconds:
            break
        if ptr + batch > len(order):
            ptr = 0
            order = np.random.default_rng(args.step_seed + steps + 1).permutation(len(fit_idx))
        sel = fit_idx[order[ptr:ptr + batch]]
        ptr += batch
        for d in opt.specs:
            d["p"].grad = None
        loss = compute_loss(model, cfg, hlg, fit_shard, sel, device, use_bf16)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()), args.grad_clip)
        opt.step()
        steps += 1
        loss_acc += float(loss.detach()); loss_n += 1
        now = time.time() - t_start
        if now - last_val_t >= val_every:
            last_val_t = now
            m = eval_weights(model, cfg, val_shard, val_idx, device, use_bf16, args.val_batch)
            m.update({"sec": round(now, 1), "step": steps, "lr": lr, "opt": mode,
                      "fit_loss": round(loss_acc / max(loss_n, 1), 4)})
            loss_acc, loss_n = 0.0, 0
            traj.append(m)
            total = m["policy_ce"] + m["value_ce"]
            if best is None or total < best["policy_ce"] + best["value_ce"]:
                best = m
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            print(f"[{tag}] {mode} lr={lr:g} sec={now:.0f} step={steps} "
                  f"fit={m['fit_loss']:.4f} val_pce={m['policy_ce']:.4f} "
                  f"val_vce={m['value_ce']:.4f} top1={m['top1']:.4f} "
                  f"steps/s={steps / max(now, 1e-6):.2f}", flush=True)
            if do_guard and base_val is not None:
                if m["policy_ce"] > base_val["policy_ce"] + args.guard_nats:
                    guard_tripped = True
                    print(f"[{tag}] guard flag: val_pce {m['policy_ce']:.4f} > "
                          f"{base_val['policy_ce']:.4f}+{args.guard_nats}", flush=True)
    # final eval
    m = eval_weights(model, cfg, val_shard, val_idx, device, use_bf16, args.val_batch)
    m.update({"sec": round(time.time() - t_start, 1), "step": steps, "lr": lr, "opt": mode,
              "fit_loss": round(loss_acc / max(loss_n, 1), 4)})
    traj.append(m)
    if best is None or m["policy_ce"] + m["value_ce"] < best["policy_ce"] + best["value_ce"]:
        best = m
        best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    print(f"[{tag}] FINAL {mode} lr={lr:g} step={steps} sec={m['sec']:.0f} "
          f"fit={m['fit_loss']:.4f} val_pce={m['policy_ce']:.4f} "
          f"val_vce={m['value_ce']:.4f} top1={m['top1']:.4f}", flush=True)
    return {"opt": mode, "lr": lr, "seconds": seconds, "steps": steps,
            "steps_per_sec": round(steps / max(m["sec"], 1e-6), 3),
            "final": m, "best": best, "guard_tripped": guard_tripped,
            "trajectory": traj}, best_state


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/gab_stage3/model.pt")
    ap.add_argument("--fit-data", default="datasets/packed/proto_v2")
    ap.add_argument("--fit-split", default="train")
    ap.add_argument("--fit-rows", type=int, default=16384)
    ap.add_argument("--val-data", default="datasets/packed/proto_v1")
    ap.add_argument("--val-rows", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--val-batch", type=int, default=512)
    ap.add_argument("--row-seed", type=int, default=7777)
    ap.add_argument("--step-seed", type=int, default=20260101)
    ap.add_argument("--sweep-seconds", type=float, default=40.0)
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--val-every", type=float, default=30.0)
    ap.add_argument("--lrs-adam", type=float, nargs="*", default=[1e-5, 3e-5, 1e-4])
    ap.add_argument("--lrs-foam", type=float, nargs="*", default=[3e-5, 1e-4, 3e-4])
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--guard-nats", type=float, default=0.005)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-prefix", default="checkpoints/gab_wsp_b")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (not args.no_bf16) and device == "cuda"
    t0 = time.time()

    fit_shard = PackedShard(str(ROOT / args.fit_data))
    fit_all = fit_shard.split(args.fit_split)
    rs = np.random.default_rng(args.row_seed)
    fit_idx = np.sort(rs.choice(len(fit_all), size=min(args.fit_rows, len(fit_all)),
                                replace=False))
    fit_idx = fit_all[fit_idx]
    val_shard = PackedShard(str(ROOT / args.val_data))
    val_idx = val_shard.split("validation")[: args.val_rows]

    _, cfg0, _ = load_model(args.ckpt, "cpu")
    model0, cfg, _ = load_model(args.ckpt, device)
    base_val = eval_weights(model0, cfg, val_shard, val_idx, device, use_bf16, args.val_batch)
    base_val = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in base_val.items()}
    n_foam = sum(p.numel() for n, p in model0.named_parameters() if foam_eligible(n, p))
    n_tot = sum(p.numel() for _, p in model0.named_parameters())
    print(f"[base] val_pce={base_val['policy_ce']:.4f} val_vce={base_val['value_ce']:.4f} "
          f"top1={base_val['top1']:.4f} | foam params {n_foam}/{n_tot} "
          f"({100 * n_foam / n_tot:.1f}%) | device={device} bf16={use_bf16}", flush=True)
    del model0

    sweep_rows = []
    best_lr = {}
    if args.skip_sweep:
        best_lr = {"adam": args.lrs_adam[0], "foam": args.lrs_foam[0]}
    else:
        for mode, lrs in (("adam", args.lrs_adam), ("foam", args.lrs_foam)):
            rows = []
            for lr in lrs:
                r, _ = run_config(args, args.ckpt, cfg0, fit_shard, fit_idx, val_shard, val_idx,
                                  device, use_bf16, mode, lr, args.sweep_seconds,
                                  val_every=1e9, do_guard=False, base_val=None,
                                  tag=f"sweep/{mode}/{lr:g}")
                rows.append({"lr": lr, "final": r["final"], "steps": r["steps"],
                             "steps_per_sec": r["steps_per_sec"]})
                sweep_rows.append(rows[-1])
            best = min(rows, key=lambda r: r["final"]["policy_ce"] + r["final"]["value_ce"])
            best_lr[mode] = best["lr"]
            print(f"[sweep] best {mode} lr={best['lr']:g} "
                  f"total_ce={best['final']['policy_ce'] + best['final']['value_ce']:.4f}",
                  flush=True)

    main_runs = {}
    for mode in ("adam", "foam"):
        lr = best_lr[mode]
        r, state = run_config(args, args.ckpt, cfg0, fit_shard, fit_idx, val_shard, val_idx,
                              device, use_bf16, mode, lr, args.seconds,
                              val_every=args.val_every, do_guard=True, base_val=base_val,
                              tag=f"main/{mode}")
        main_runs[mode] = r
        keep = state is not None and r["best"]["policy_ce"] <= base_val["policy_ce"] + args.guard_nats
        if keep:
            cdir = ROOT / f"{args.save_prefix}_{mode}"
            cdir.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg0, "model": state, "step": r["steps"],
                        "args": {**vars(args), "mode": mode, "lr": lr}},
                       cdir / "model.pt")
            r["saved_ckpt"] = str(cdir / "model.pt")

    def tot(m):
        return m["policy_ce"] + m["value_ce"]

    a, f = main_runs["adam"], main_runs["foam"]
    verdict = {
        "adam_best_total_ce": tot(a["best"]), "foam_best_total_ce": tot(f["best"]),
        "adam_final_total_ce": tot(a["final"]), "foam_final_total_ce": tot(f["final"]),
        "delta_foam_minus_adam_final_total_ce": tot(f["final"]) - tot(a["final"]),
        "delta_foam_minus_adam_best_total_ce": tot(f["best"]) - tot(a["best"]),
        "delta_vs_base": {
            "adam_final": tot(a["final"]) - (base_val["policy_ce"] + base_val["value_ce"]),
            "foam_final": tot(f["final"]) - (base_val["policy_ce"] + base_val["value_ce"]),
        },
        "gate": "green-light FOAM if it beats Adam at equal wall clock by >0.01 nats total CE",
        "foam_wins": tot(f["best"]) < tot(a["best"]) - 0.01,
    }
    out = {
        "arm": "B: FOAM (arXiv:2611.16905) vs Adam at equal wall clock",
        "base_ckpt": args.ckpt,
        "fit": f"{args.fit_data}:{args.fit_split} rows={args.fit_rows} (row_seed={args.row_seed})",
        "val": f"{args.val_data}:validation[:{args.val_rows}]",
        "device": device, "bf16": use_bf16,
        "param_budget": {"total": n_tot, "foam_eligible": n_foam, "foam_share": n_foam / n_tot},
        "foam_hyper": {"b1": 0.9, "b2": 0.95, "eps": 1e-8, "pf": 10, "tol": 0.01, "wd": 0.0},
        "base_val": base_val,
        "sweep": sweep_rows,
        "best_lr": best_lr,
        "main": {k: {kk: vv for kk, vv in v.items()} for k, v in main_runs.items()},
        "verdict": verdict,
        "wall_seconds": round(time.time() - t0, 1),
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[done] verdict={json.dumps(verdict)} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
