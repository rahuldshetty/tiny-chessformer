"""Combine packed shards into one training shard (Stage 4 replay mix).

Usage:
  python scripts/mix_shards.py --out datasets/packed/mix_stage4 \
      --src datasets/packed/mined_v1:0 --src datasets/packed/proto_v2:400000

Each --src is `<packed_dir>:<count>` where count 0 means "all rows".
Rows are sampled randomly (seeded) from the source shard; the output dir
holds states.bin, legal.bin, splits/train.jsonl and meta.json.
The shuffled train split interleaves sources so every batch mixes replay data
with freshly mined/relabelled data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chess_data import schema as S  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "splits").mkdir(exist_ok=True)
    rng = np.random.default_rng(args.seed)

    specs = []
    for tok in args.src:
        d, c = tok.rsplit(":", 1)
        src = Path(d) if Path(d).is_absolute() else ROOT / d
        specs.append((src, int(c)))

    plan = []
    total = 0
    for src, count in specs:
        n = (src / "states.bin").stat().st_size // S.STATE_BYTES
        if count <= 0:
            idx = np.arange(n)
        elif count > n:
            # oversample the (small) mined shard so it carries a real share of the mix
            idx = rng.choice(n, size=count, replace=True)
        else:
            idx = rng.choice(n, size=count, replace=False)
        plan.append((src, idx))
        total += len(idx)

    order = []  # (src_i, row_i)
    for k, (src, idx) in enumerate(plan):
        order.extend((k, int(i)) for i in idx)
    order = [order[i] for i in rng.permutation(len(order))]

    state_dtype = S.STATE_DTYPE
    with open(out / "states.bin", "wb") as fs, open(out / "legal.bin", "wb") as fl:
        maps = []
        for src, idx in plan:
            maps.append((
                np.memmap(src / "states.bin", dtype=state_dtype, mode="r"),
                np.memmap(src / "legal.bin", dtype=np.uint64, mode="r").reshape(-1, S.LEGAL_U64),
            ))
        written = 0
        for k, i in order:
            st, lg = maps[k][0][i], maps[k][1][i]
            fs.write(st.tobytes())
            fl.write(np.asarray(lg, dtype="<u8").tobytes())
            written += 1
            if written % 50000 == 0:
                print(f"written {written}/{total}", flush=True)

    with open(out / "splits" / "train.jsonl", "w", encoding="utf-8") as f:
        for i in range(total):
            f.write(json.dumps({"i": i}) + "\n")

    meta = {
        "schema": "MiniChessformer-GAB packed v1",
        "records": total,
        "sources": [{"dir": str(s.relative_to(ROOT)) if s.is_relative_to(ROOT) else str(s),
                     "rows": int(len(idx))} for s, idx in plan],
        "seed": args.seed,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
