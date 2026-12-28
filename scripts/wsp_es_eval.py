"""Paired bootstrap comparison of two checkpoints on a frozen slice.

Computes per-row policy NLL (soft MultiPV target), top-1 hit and masked value CE for both
checkpoints on the same rows and reports the paired mean difference with a 95% bootstrap CI.

Usage:
  python scripts/compare_ckpts.py --ckpt-a checkpoints/gab_stage3/model.pt \
      --ckpt-b checkpoints/gab_es_stage3/model.pt --rows 4096 \
      --out results/prototype/wsp_es_stage3_vs_base.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from chess_model.features import PackedShard, move  # noqa: E402
from chess_model.model import HLGaussTarget, legal_mask_full, move_logits_full  # noqa: E402
from wsp_proto import load_model  # noqa: E402

NEG_INF = -1e9
KEYS = ("piece", "ep", "stm", "castling", "halfmove", "rep", "slots")


@torch.no_grad()
def per_row(model, cfg, shard, idx, device, use_bf16, batch):
    hlg = HLGaussTarget(bins=cfg.value_bins, device=device)
    pol, top1, val = [], [], []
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
        nll = -(logp.gather(-1, tg) * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        best = tg[:, 0]
        pol.append(nll.float().cpu().numpy())
        top1.append((logits.argmax(-1) == best).float().cpu().numpy())
        v = hlg.value_from_score(b["score"], b["stm"], b["flags"])
        ce, _ = hlg.loss(out["value_logits"], v)
        w = (b["flags"] & 1).float()
        val.append((ce.float() * w).cpu().numpy())
        val.append(w.cpu().numpy())
    v = np.asarray(val)
    n = len(v) // 2
    return np.concatenate(pol), np.concatenate(top1), v[:n], v[n:]


def boot(a, b, n_boot=4000, seed=0):
    """mean(b - a) with 95% bootstrap CI over rows."""
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", default="checkpoints/gab_stage3/model.pt")
    ap.add_argument("--ckpt-b", default="checkpoints/gab_es_stage3/model.pt")
    ap.add_argument("--data", default="datasets/packed/proto_v1")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (not args.no_bf16) and device == "cuda"
    shard = PackedShard(str(ROOT / args.data))
    idx = shard.split(args.split)[: args.rows]

    res = {"ckpt_a": args.ckpt_a, "ckpt_b": args.ckpt_b,
           "data": f"{args.data}:{args.split}[:{len(idx)}]", "rows": int(len(idx))}
    ms = {}
    for tag, path in (("a", args.ckpt_a), ("b", args.ckpt_b)):
        model, cfg, _ = load_model(path, device)
        ms[tag] = per_row(model, cfg, shard, idx, device, use_bf16, args.batch)
        del model
        torch.cuda.empty_cache()
    pol_a, t1_a, vce_a, vw_a = ms["a"]
    pol_b, t1_b, vce_b, vw_b = ms["b"]

    res["policy_ce_a"] = float(pol_a.mean())
    res["policy_ce_b"] = float(pol_b.mean())
    res["policy_ce_delta"], lo, hi = boot(pol_a, pol_b)
    res["policy_ce_ci95"] = [lo, hi]
    res["top1_a"] = float(t1_a.mean())
    res["top1_b"] = float(t1_b.mean())
    res["top1_delta"], lo, hi = boot(t1_a, t1_b)
    res["top1_ci95"] = [lo, hi]
    res["value_ce_a"] = float(vce_a.sum() / vw_a.sum())
    res["value_ce_b"] = float(vce_b.sum() / vw_b.sum())
    res["value_ce_delta"] = float(res["value_ce_b"] - res["value_ce_a"])
    res["n_rows_policy_improved"] = int((pol_b < pol_a).sum())
    res["frac_rows_worse"] = float((pol_b > pol_a).mean())
    res["total_ce_delta"] = res["policy_ce_delta"] + res["value_ce_delta"]

    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
