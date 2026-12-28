"""WSP Arm C2: weight-space Evolution Strategies fine-tune of a MiniChessformer checkpoint.

Recipe (arXiv:2509.24372, "ES at scale"):
    theta <- theta + alpha/(N*sigma) * sum_n A_n * n_n
    n_n = rms(theta_layer) * eps_n , eps ~ N(0,1) (antithetic pairs), A = centered
    rank-normalised rewards, no Adam / no momentum / no mirroring.

Split discipline (pinned constraint):
  * fitness rows are carved from proto_v2 TRAIN (rows the model never validated on);
  * proto_v1 validation rows are used ONLY for the final retention guard
    (reject if val policy CE worsens by more than --guard-nats).

Usage:
  python scripts/wsp_es.py --gens 20 --pairs 15 --out results/prototype/wsp_es_stage3.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from chess_model.features import PackedShard  # noqa: E402
from wsp_proto import eval_weights, load_model  # noqa: E402


def params_of(model):
    return [(n, p) for n, p in model.named_parameters()]


@torch.no_grad()
def set_theta(model, theta, rms, sigma, seeds, signs, device, mode):
    """Write theta + sum_k sign_k * sigma * scale * eps(seed_k) into the model."""
    for (name, p) in params_of(model):
        p.copy_(theta[name])
    for seed, sign in zip(seeds, signs):
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))
        for (name, p) in params_of(model):
            eps = torch.randn(p.shape, generator=g, device=device, dtype=torch.float32)
            scale = sigma * (rms[name] if mode == "rms" else 1.0)
            p.add_(eps * (sign * scale))


@torch.no_grad()
def accumulate_noise(model, rms, acc, coef, seed, sign, device, mode):
    """acc += coef * sign * scale * eps(seed) (same order as set_theta)."""
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    for (name, p) in params_of(model):
        eps = torch.randn(p.shape, generator=g, device=device, dtype=torch.float32)
        scale = rms[name] if mode == "rms" else 1.0
        acc[name].add_(eps, alpha=float(coef * sign * scale))


def reward_of(model, cfg, shard, idx, device, use_bf16, batch):
    m = eval_weights(model, cfg, shard, idx, device, use_bf16, batch)
    r = -(m["policy_ce"] + m["value_ce"])
    return r, m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/gab_stage3/model.pt")
    ap.add_argument("--fit-data", default="datasets/packed/proto_v2")
    ap.add_argument("--fit-split", default="train")
    ap.add_argument("--fit-rows", type=int, default=4096)
    ap.add_argument("--val-data", default="datasets/packed/proto_v1")
    ap.add_argument("--val-rows", type=int, default=4096)
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--pairs", type=int, default=15)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--sigma-end", type=float, default=0.01)
    ap.add_argument("--step-rel", type=float, default=0.004,
                    help="per-generation update size as a fraction of weight RMS (theta-RMS units)")
    ap.add_argument("--step-rel-end", type=float, default=0.001,
                    help="end of the linear step-size schedule")
    ap.add_argument("--sigma-mode", choices=["rms", "abs"], default="rms")
    ap.add_argument("--scan-sigmas", type=float, nargs="*",
                    default=[0.001, 0.005, 0.01, 0.02, 0.05])
    ap.add_argument("--guard-nats", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--row-seed", type=int, default=7777)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-ckpt", default="checkpoints/gab_es_stage3")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (not args.no_bf16) and device == "cuda"
    t0 = time.time()

    model, cfg, sd = load_model(args.ckpt, device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    # ---- data (fitness from train rows, val only for the guard) ----
    fit_shard = PackedShard(str(ROOT / args.fit_data))
    fit_all = fit_shard.split(args.fit_split)
    rs = np.random.default_rng(args.row_seed)
    fit_idx = np.sort(rs.choice(len(fit_all), size=min(args.fit_rows, len(fit_all)), replace=False))
    fit_idx = fit_all[fit_idx]

    val_shard = PackedShard(str(ROOT / args.val_data))
    val_idx = val_shard.split("validation")[: args.val_rows]

    theta = {n: p.detach().float().clone() for n, p in params_of(model)}
    rms = {n: float(torch.sqrt(torch.mean(t ** 2)).item()) for n, t in theta.items()}

    base_r, base_m = reward_of(model, cfg, fit_shard, fit_idx, device, use_bf16, args.batch)
    base_val = eval_weights(model, cfg, val_shard, val_idx, device, use_bf16, args.batch)
    print(f"[base] fit policy_ce={base_m['policy_ce']:.4f} value_ce={base_m['value_ce']:.4f} "
          f"| val policy_ce={base_val['policy_ce']:.4f} value_ce={base_val['value_ce']:.4f} "
          f"top1={base_val['top1']:.4f}")

    # ---- sigma sensitivity scan (what size of perturbation does the model tolerate?) ----
    scan_rows = []
    for si, sig in enumerate(args.scan_sigmas):
        rs_vals, pieces = [], []
        for k, sign in enumerate((1.0, -1.0)):
            seed = args.seed * 100003 + 900000 + si * 2 + k
            set_theta(model, theta, rms, sig, [seed], [sign], device, args.sigma_mode)
            r, m = reward_of(model, cfg, fit_shard, fit_idx, device, use_bf16, args.batch)
            rs_vals.append(r)
            pieces.append({"policy_ce": m["policy_ce"], "value_ce": m["value_ce"]})
        scan_rows.append({"sigma": sig, "scale_mode": args.sigma_mode,
                          "mean_reward": float(np.mean(rs_vals)),
                          "delta_reward_vs_base": float(np.mean(rs_vals) - base_r),
                          "candidates": pieces})
        print(f"[scan] sigma={sig:g} mean_delta_reward={np.mean(rs_vals) - base_r:+.4f} "
              f"policy_ce={np.mean([p['policy_ce'] for p in pieces]):.4f}")
    set_theta(model, theta, rms, 0.0, [], [], device, args.sigma_mode)

    # ---- ES loop ----
    acc = {n: torch.zeros_like(t) for n, t in theta.items()}
    gens_rows = []
    N = 2 * args.pairs
    for gen in range(args.gens):
        frac = gen / max(args.gens - 1, 1)
        sigma = args.sigma + (args.sigma_end - args.sigma) * frac
        # base fitness for this generation: restore current theta first
        set_theta(model, theta, rms, 0.0, [], [], device, args.sigma_mode)
        cur_r, cur_m = reward_of(model, cfg, fit_shard, fit_idx, device, use_bf16, args.batch)
        cand_seeds, cand_signs, rewards, pieces = [], [], [], []
        for i in range(args.pairs):
            seed = args.seed * 100003 + gen * 1000 + i
            for sign in (1.0, -1.0):
                cand_seeds.append(seed)
                cand_signs.append(sign)
        for seed, sign in zip(cand_seeds, cand_signs):
            set_theta(model, theta, rms, sigma, [seed], [sign], device, args.sigma_mode)
            r, m = reward_of(model, cfg, fit_shard, fit_idx, device, use_bf16, args.batch)
            rewards.append(r)
            pieces.append({"policy_ce": m["policy_ce"], "value_ce": m["value_ce"]})
        rewards = np.asarray(rewards, dtype=np.float64)
        # antithetic within-pair advantages: cancels the even (curvature) term at large sigma
        r_plus = rewards[0::2]
        r_minus = rewards[1::2]
        d = r_plus - r_minus
        rank = np.argsort(np.argsort(d)).astype(np.float64)  # 0..pairs-1
        pair_adv = rank - rank.mean()
        if pair_adv.std() > 1e-12:
            pair_adv = pair_adv / pair_adv.std()
        else:
            pair_adv = np.zeros_like(pair_adv)
        A = np.zeros(N, dtype=np.float64)
        A[0::2] = pair_adv
        A[1::2] = -pair_adv

        for n in acc:
            acc[n].zero_()
        for k in range(N):
            if abs(A[k]) < 1e-9:
                continue
            accumulate_noise(model, rms, acc, A[k], cand_seeds[k], cand_signs[k],
                             device, args.sigma_mode)
        # normalise the accumulated direction to the scheduled theta-RMS step size
        step_target = args.step_rel + (args.step_rel_end - args.step_rel) * frac
        theta_rms = float(np.sqrt(sum(float((t ** 2).sum().item()) for t in theta.values())
                                  / sum(t.numel() for t in theta.values())))
        acc_rms = float(np.sqrt(sum(float((a ** 2).sum().item()) for a in acc.values())
                                / sum(a.numel() for a in acc.values())))
        coef = (step_target * theta_rms / acc_rms) if acc_rms > 0 else 0.0
        alpha_eff = coef * N * sigma
        step_sq, param_sq = 0.0, 0.0
        for n in theta:
            delta = acc[n] * coef
            theta[n].add_(delta)
            step_sq += float((delta ** 2).sum().item())
            param_sq += float((theta[n] ** 2).sum().item())
        n_params = sum(theta[n].numel() for n in theta)
        step_rel = float(np.sqrt(step_sq / n_params) / (np.sqrt(param_sq / n_params) + 1e-12))
        gen_row = {
            "gen": gen, "sigma": sigma, "step_target": step_target, "step_rel_rms": step_rel,
            "alpha_eff": float(alpha_eff),
            "base_reward": float(cur_r),
            "best_reward": float(rewards.max()),
            "mean_reward": float(rewards.mean()),
            "best_delta_vs_base": float(rewards.max() - cur_r),
            "pair_diff_std": float(d.std()),
            "pair_diff_max": float(d.max()),
            "cand_policy_ce_min": float(min(p["policy_ce"] for p in pieces)),
            "cand_policy_ce_median": float(np.median([p["policy_ce"] for p in pieces])),
            "seconds": round(time.time() - t0, 1),
        }
        gens_rows.append(gen_row)
        print(f"[gen {gen}] sigma={sigma:.4f} base_r={cur_r:.4f} best_r={rewards.max():.4f} "
              f"best_delta={rewards.max() - cur_r:+.4f} pair_std={d.std():.4f} "
              f"step_rel={step_rel:.5f} alpha_eff={alpha_eff:.5f} t={gen_row['seconds']}s")

    # ---- restore the final theta into the model and score it ----
    set_theta(model, theta, rms, 0.0, [], [], device, args.sigma_mode)
    final_r, final_m = reward_of(model, cfg, fit_shard, fit_idx, device, use_bf16, args.batch)
    final_val = eval_weights(model, cfg, val_shard, val_idx, device, use_bf16, args.batch)
    guard_ok = (final_val["policy_ce"] - base_val["policy_ce"]) <= args.guard_nats
    print(f"[final] fit policy_ce={final_m['policy_ce']:.4f} value_ce={final_m['value_ce']:.4f} "
          f"| val policy_ce={final_val['policy_ce']:.4f} value_ce={final_val['value_ce']:.4f} "
          f"top1={final_val['top1']:.4f} guard_ok={guard_ok}")

    # ---- save checkpoint (only if the retention guard passes) ----
    ckpt_path = None
    if guard_ok and args.save_ckpt and args.save_ckpt.lower() not in ("", "none"):
        out_dir = ROOT / args.save_ckpt
        out_dir.mkdir(parents=True, exist_ok=True)
        new_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        payload = {
            "config": ck["config"], "model": new_sd, "ema": new_sd,
            "step": ck.get("step", 0),
            "metrics": {"fit_policy_ce": final_m["policy_ce"], "fit_value_ce": final_m["value_ce"],
                        "val_policy_ce": final_val["policy_ce"], "val_value_ce": final_val["value_ce"],
                        "val_top1": final_val["top1"]},
            "args": {"method": "wsp_es", "base_ckpt": args.ckpt, **vars(args)},
        }
        torch.save(payload, out_dir / "model.pt")
        ckpt_path = str(out_dir / "model.pt")
        print(f"saved {ckpt_path}")

    res = {
        "arm": "C2 weight-space ES fine-tune (antithetic, rank-normalised)",
        "base_checkpoint": args.ckpt,
        "fitness_data": f"{args.fit_data}:{args.fit_split} rows={len(fit_idx)} (row_seed={args.row_seed})",
        "val_data": f"{args.val_data}:validation[:{len(val_idx)}] (guard only)",
        "config": {"gens": args.gens, "pairs": args.pairs, "N": N, "sigma": args.sigma,
                   "sigma_end": args.sigma_end, "step_rel": args.step_rel,
                   "step_rel_end": args.step_rel_end,
                   "sigma_mode": args.sigma_mode, "seed": args.seed,
                   "guard_nats": args.guard_nats, "device": device, "bf16": use_bf16},
        "base": {"fit": base_m, "val": base_val},
        "sigma_scan": scan_rows,
        "generations": gens_rows,
        "final": {"fit": final_m, "val": final_val},
        "guard": {"val_policy_ce_base": base_val["policy_ce"],
                  "val_policy_ce_final": final_val["policy_ce"],
                  "delta_val_policy_ce": final_val["policy_ce"] - base_val["policy_ce"],
                  "delta_val_value_ce": final_val["value_ce"] - base_val["value_ce"],
                  "pass": bool(guard_ok)},
        "checkpoint_saved": ckpt_path,
        "seconds": round(time.time() - t0, 1),
    }
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
