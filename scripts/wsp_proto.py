"""WSP prototype: P1 closed-form value-head refit + P2 1-scalar checkpoint merge sweep.

P1: cache the value-head penultimate features z (post-GELU, d=value_hidden) and the
HL-Gauss target distribution on the frozen proto_v1 validation slice; fit a closed-form
ridge solve W* = (Z^T Z + lam I)^-1 Z^T P on half the rows and measure soft-target CE
on the other half (held out), vs the shipped value_out logits.

P2: sweep a single interpolation coefficient w between gab_stage3 and gab_stage4_iter1
(identical architecture), measure policy CE / top-1 / value CE on the same frozen slice,
and report whether any interior point beats both endpoints.

Usage:
  python scripts/wsp_proto.py --out results/prototype/wsp_proto.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_model.features import PackedShard, move  # noqa: E402
from chess_model.model import (  # noqa: E402
    HLGaussTarget,
    MiniChessformerGAB,
    ModelConfig,
    legal_mask_full,
    move_logits_full,
)

NEG_INF = -1e9
KEYS = ("piece", "ep", "stm", "castling", "halfmove", "rep", "slots")


def load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig.from_json(ck["config"])
    model = MiniChessformerGAB(cfg).to(device)
    sd = ck.get("ema") or ck["model"]
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, cfg, sd


@torch.no_grad()
def cache_value_features(args, device: str, use_bf16: bool):
    """Return clean value-head pre-activations z (first _value call per forward),
    shipped logits, HL-Gauss target distributions and values."""
    model, cfg, _ = load_model(args.ckpt_a, device)
    shard = PackedShard(str(ROOT / args.data))
    idx = shard.split("validation")[: args.limit]
    hlg = HLGaussTarget(bins=cfg.value_bins, device=device)

    zs, ps, base_logits, vs = [], [], [], []
    captured = []

    def hook(_mod, inp, _out):
        captured.append(inp[0].detach())

    handle = model.value_out.register_forward_hook(hook)
    t0 = time.time()
    for start in range(0, len(idx), args.batch):
        captured.clear()
        b = move(shard.batch(idx[start:start + args.batch]), device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(**{k: b[k] for k in KEYS})
        zs.append(captured[0].float().cpu().numpy())  # clean path, not the S1 jittered one
        base_logits.append(out["value_logits"].float().cpu().numpy())
        v = hlg.value_from_score(b["score"], b["stm"], b["flags"])
        ps.append(hlg.targets(v).float().cpu().numpy())
        vs.append(v.float().cpu().numpy())
    handle.remove()
    w0 = model.value_out.weight.detach().float().cpu().numpy().T.copy()   # (256,128)
    b0 = model.value_out.bias.detach().float().cpu().numpy().copy()        # (128,)
    return {
        "Z": np.concatenate(zs).astype(np.float64),
        "P": np.concatenate(ps).astype(np.float64),
        "L": np.concatenate(base_logits).astype(np.float64),
        "V": np.concatenate(vs).astype(np.float64),
        "centers": hlg.centers.cpu().numpy().astype(np.float64),
        "W0": w0.astype(np.float64),
        "b0": b0.astype(np.float64),
        "seconds": round(time.time() - t0, 1),
    }


def _soft_ce_np(logits, target):
    m = logits.max(axis=-1, keepdims=True)
    lse = m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True))
    return float(-(target * (logits - lse)).sum(axis=-1).mean())


def p1_closed_form_value_head(args, device: str, use_bf16: bool) -> dict:
    """P1: can a fresh readout on the same frozen features beat the shipped head?

    Tests: (a) ridge on probability targets (diagnostic), (b) ridge on log-probability
    targets, (c) LBFGS on the true soft-target CE initialised from the shipped head,
    (d) same from scratch (linear-readout ceiling on 2048 fit rows).
    """
    f = cache_value_features(args, device, use_bf16)
    Z, P, L, V, centers = f["Z"], f["P"], f["L"], f["V"], f["centers"]
    N = Z.shape[0]
    n_fit = N // 2
    Zf, Zh = Z[:n_fit], Z[n_fit:]
    Pf, Ph = P[:n_fit], P[n_fit:]
    n_bins = P.shape[1]

    baseline_ce = _soft_ce_np(L[n_fit:], Ph)
    q = np.exp(L[n_fit:] - L[n_fit:].max(-1, keepdims=True))
    q /= q.sum(-1, keepdims=True)
    baseline_mse = float((((q * centers[None, :]).sum(-1) - V[n_fit:]) ** 2).mean())

    # (a)(b) closed-form ridge on P and on log P
    Zfa = np.concatenate([Zf, np.ones((n_fit, 1))], axis=1)
    Zha = np.concatenate([Zh, np.ones((N - n_fit, 1))], axis=1)
    G = Zfa.T @ Zfa
    d = Zfa.shape[1]
    trace_d = float(np.trace(G[:-1, :-1]) / (d - 1))
    ridge_rows = []
    logP = np.log(np.clip(Pf, 1e-6, 1.0))
    B_log = Zfa.T @ logP
    for lam in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
        reg = lam * trace_d
        A = G + reg * np.eye(d)
        A[-1, -1] -= reg
        Wp = np.linalg.solve(A, Zfa.T @ Pf)
        Wl = np.linalg.solve(A, B_log)
        ridge_rows.append({
            "lambda_rel": lam,
            "prob_target_ce": _soft_ce_np(Zha @ Wp, Ph),
            "log_target_ce": _soft_ce_np(Zha @ Wl, Ph),
        })

    # (c)(d) LBFGS multinomial logistic regression on the soft-target CE
    Zf_t = torch.tensor(Zf, dtype=torch.float64, device=device)
    Pf_t = torch.tensor(Pf, dtype=torch.float64, device=device)
    Zh_t = torch.tensor(Zh, dtype=torch.float64, device=device)
    Ph_t = torch.tensor(Ph, dtype=torch.float64, device=device)

    def ce_of(Z_, W, b_):
        logp = torch.log_softmax(Z_ @ W + b_, dim=-1)
        return float(-(Ph_t * logp).sum(-1).mean())

    def fit_lbfgs(W_init, b_init, wd, iters=60):
        W = torch.nn.Parameter(torch.tensor(W_init, dtype=torch.float64, device=device))
        b = torch.nn.Parameter(torch.tensor(b_init, dtype=torch.float64, device=device))
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20,
                                tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logp = torch.log_softmax(Zf_t @ W + b, dim=-1)
            loss = -(Pf_t * logp).sum(-1).mean() + wd * (W.float() ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return ce_of(Zh_t, W, b), ce_of(Zf_t, W, b), W.detach(), b.detach()

    lbfgs_rows = []
    for wd in [0.0, 1e-4, 1e-3, 1e-2]:
        h_ce_warm, f_ce_warm, _, _ = fit_lbfgs(f["W0"], f["b0"], wd)
        h_ce_scratch, f_ce_scratch, _, _ = fit_lbfgs(np.zeros_like(f["W0"]), np.zeros(n_bins), wd)
        lbfgs_rows.append({
            "weight_decay": wd,
            "warm_init_holdout_ce": h_ce_warm, "warm_init_fit_ce": f_ce_warm,
            "scratch_init_holdout_ce": h_ce_scratch, "scratch_init_fit_ce": f_ce_scratch,
        })
    best_warm = min(r["warm_init_holdout_ce"] for r in lbfgs_rows)
    best_scratch = min(r["scratch_init_holdout_ce"] for r in lbfgs_rows)
    best_closed = min(min(r["prob_target_ce"], r["log_target_ce"]) for r in ridge_rows)
    best = min(best_warm, best_scratch, best_closed)

    return {
        "arm": "P1 value-head re-solve on frozen features (closed-form ridge + LBFGS)",
        "checkpoint": args.ckpt_a,
        "data": f"{args.data}:validation[:{args.limit}]",
        "n_rows": N, "n_fit": n_fit, "n_holdout": N - n_fit,
        "feature_dim": int(Z.shape[1]),
        "baseline_holdout_value_ce": baseline_ce,
        "baseline_holdout_value_mse": baseline_mse,
        "ridge_sweep": ridge_rows,
        "lbfgs_sweep": lbfgs_rows,
        "best_holdout_ce": {"closed_form_ridge": best_closed,
                            "lbfgs_warm_init": best_warm,
                            "lbfgs_scratch_init": best_scratch},
        "delta_value_ce": best - baseline_ce,
        "feature_cache_seconds": f["seconds"],
        "gate": "Arm A worth funding if baseline - best_holdout_ce >= 0.01 nats",
        "gate_pass": (baseline_ce - best) >= 0.01,
    }


@torch.no_grad()
def eval_weights(model: MiniChessformerGAB, cfg, shard: PackedShard, idx, device, use_bf16, batch):
    hlg = HLGaussTarget(bins=cfg.value_bins, device=device)
    pce_sum, vce_sum, vw_sum, top1, n = 0.0, 0.0, 0.0, 0, 0
    for start in range(0, len(idx), batch):
        b = move(shard.batch(idx[start:start + batch]), device)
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
        if tg.ndim == 2:
            nll = -(logp.gather(-1, tg) * valid).sum(-1) / valid.sum(-1).clamp_min(1)
            best = tg[:, 0]
        else:
            nll = -logp.gather(-1, tg.unsqueeze(-1)).squeeze(-1)
            best = tg
        pce_sum += float(nll.sum())
        top1 += int((logits.argmax(-1) == best).sum())
        v = hlg.value_from_score(b["score"], b["stm"], b["flags"])
        vw = (b["flags"] & 1).float()
        ce, _ = hlg.loss(out["value_logits"], v)
        vce_sum += float((ce * vw).sum())
        vw_sum += float(vw.sum())
        n += b["piece"].shape[0]
    return {"policy_ce": pce_sum / n, "top1": top1 / n,
            "value_ce": vce_sum / max(vw_sum, 1.0), "n": n}


def p2_merge_sweep(args, device: str, use_bf16: bool) -> dict:
    model, cfg, sd_a = load_model(args.ckpt_a, device)
    _, _, sd_b = load_model(args.ckpt_b, device)
    shard = PackedShard(str(ROOT / args.data))
    idx = shard.split("validation")[: args.limit]

    t0 = time.time()
    rows = []
    keys = [k for k in sd_a if k in sd_b and torch.is_floating_point(sd_a[k])]
    for w in args.grid:
        merged = dict(sd_a)
        for k in keys:
            merged[k] = (1.0 - w) * sd_a[k].float() + w * sd_b[k].float()
        model.load_state_dict(merged, strict=False)
        m = eval_weights(model, cfg, shard, idx, device, use_bf16, args.batch)
        m["w"] = w
        rows.append(m)
        print(f"w={w:.2f} policy_ce={m['policy_ce']:.4f} top1={m['top1']:.4f} value_ce={m['value_ce']:.4f}")
    best = min(rows, key=lambda r: r["policy_ce"] + r["value_ce"])
    a, b = rows[0], rows[-1]
    return {
        "arm": "P2 1-scalar evolutionary merge sweep (grid)",
        "ckpt_a_w0": args.ckpt_a,
        "ckpt_b_w1": args.ckpt_b,
        "data": f"{args.data}:validation[:{args.limit}]",
        "grid": rows,
        "best": best,
        "endpoints": {"a": {"policy_ce": a["policy_ce"], "value_ce": a["value_ce"]},
                       "b": {"policy_ce": b["policy_ce"], "value_ce": b["value_ce"]}},
        "delta_vs_best_endpoint_total_ce": best["policy_ce"] + best["value_ce"] - min(a["policy_ce"] + a["value_ce"], b["policy_ce"] + b["value_ce"]),
        "gate": "green-light per-block genome if interior best beats both endpoints by >0.005 nats policy CE",
        "seconds": round(time.time() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["p1", "p2", "both"], default="both")
    ap.add_argument("--ckpt-a", default="checkpoints/gab_stage4_iter1/model.pt")
    ap.add_argument("--ckpt-b", default="checkpoints/gab_stage3/model.pt")
    ap.add_argument("--data", default="datasets/packed/proto_v1")
    ap.add_argument("--limit", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--grid", type=float, nargs="*", default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (not args.no_bf16) and device == "cuda"
    res = {"device": device, "bf16": use_bf16}
    if args.mode in ("p1", "both"):
        # ckpt-a is the value-head refit target; for P2 ckpt-a is w=0 endpoint
        res["p1"] = p1_closed_form_value_head(args, device, use_bf16)
        print(json.dumps(res["p1"], indent=2))
    if args.mode in ("p2", "both"):
        res["p2"] = p2_merge_sweep(args, device, use_bf16)
        print(json.dumps({k: v for k, v in res["p2"].items() if k != "grid"}, indent=2))

    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
