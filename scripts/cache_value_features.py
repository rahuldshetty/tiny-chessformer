"""Phase 1 helper: cache pooled value-head inputs of a frozen checkpoint.

Runs the frozen model over a seeded slice of a packed shard and saves what the
value head sees (RMSNorm input = mean-pooled final hidden state, 256-d) plus the
shipped HL-Gauss expected value and the score targets. Lets the WDL head be
refit/compared without paying a full trunk forward pass per experiment.

Example:
  python scripts/cache_value_features.py --ckpt checkpoints/gab_stage3/model.pt ^
      --shard datasets/packed/proto_v1 --split validation --n 8192 --seed 1234 ^
      --out results/phase1/val_feats.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from chess_model.features import PackedShard, move  # noqa: E402
from chess_model.inference import ModelPlayer  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/gab_stage3/model.pt")
    p.add_argument("--shard", default="datasets/packed/proto_v1")
    p.add_argument("--split", default="validation")
    p.add_argument("--n", type=int, default=8192)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    player = ModelPlayer.from_checkpoint(str(ROOT / args.ckpt), device=device)
    model, cfg = player.model, player.cfg
    centers = player._centers.float().cpu().numpy().astype(np.float64)

    shard = PackedShard(str(ROOT / args.shard))
    idx_all = shard.split(args.split)
    rng = np.random.default_rng(args.seed)
    if args.n < len(idx_all):
        idx = rng.choice(idx_all, size=args.n, replace=False)
    else:
        idx = idx_all
    print(f"[cache] shard={args.shard} split={args.split} rows={len(idx)}/{len(idx_all)}", flush=True)

    cap = []
    handle = model.value_norm.register_forward_hook(lambda m, inp, out: cap.append(inp[0].detach()))
    pooled_chunks, exp_chunks, score_chunks, stm_chunks, flag_chunks = [], [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(idx), args.batch):
            bi = idx[start:start + args.batch]
            b = move(shard.batch(bi), device)
            cap.clear()
            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(**{k: b[k] for k in ("piece", "ep", "stm", "castling", "halfmove", "rep", "slots")})
                pooled = cap[0].float()
                q = torch.softmax(out["value_logits"].float(), -1)
                exp_old = (q * player._centers[None, :]).sum(-1)
            pooled_chunks.append(pooled.half().cpu().numpy())
            exp_chunks.append(exp_old.float().cpu().numpy())
            score_chunks.append(b["score"].cpu().numpy().astype(np.int16))
            stm_chunks.append(b["stm"].cpu().numpy().astype(np.int8))
            flag_chunks.append(b["flags"].cpu().numpy().astype(np.int16))
            done = min(start + args.batch, len(idx))
            if (start // args.batch) % 20 == 0 or done == len(idx):
                print(f"[cache] {done}/{len(idx)} rows {done / max(time.time() - t0, 1e-6):.0f} rows/s", flush=True)
    handle.remove()

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        pooled=np.concatenate(pooled_chunks, 0),
        exp_old=np.concatenate(exp_chunks, 0),
        score=np.concatenate(score_chunks, 0),
        stm=np.concatenate(stm_chunks, 0),
        flags=np.concatenate(flag_chunks, 0),
    )
    meta = {
        "ckpt": args.ckpt, "shard": args.shard, "split": args.split, "n": int(len(idx)),
        "seed": args.seed, "d": int(cfg.d), "value_bins": int(cfg.value_bins),
        "seconds": round(time.time() - t0, 1), "rows": int(len(idx)),
    }
    (out_path.with_suffix(".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[cache] wrote {out_path} shape={np.concatenate(pooled_chunks, 0).shape} in {meta['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
