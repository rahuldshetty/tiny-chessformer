"""Reserve the held-out validation split for a packed shard (arg-driven sibling of make_split.py).

Writes <data>/ids.jsonl and <data>/splits/{train,validation}.jsonl + split_manifest.json
via auto_distil_kit.splits.create_split. No sanity rescan (that was done once in make_split.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chess_data import schema as S  # noqa: E402
from auto_distil_kit import splits  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--val-fraction", type=float, default=0.01)
    ap.add_argument("--max-val", type=int, default=120000)
    a = ap.parse_args()

    pack = Path(a.data)
    n = (pack / "states.bin").stat().st_size // S.STATE_BYTES
    n_legal = (pack / "legal.bin").stat().st_size // S.LEGAL_BYTES
    assert n == n_legal, (n, n_legal)
    ids = pack / "ids.jsonl"
    with open(ids, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write('{"i": %d}\n' % i)
    res = splits.create_split(
        source=ids,
        output_dir=pack / "splits",
        seed=a.seed,
        validation_fraction=a.val_fraction,
        max_validation_samples=a.max_val,
    )
    print("records", n)
    print(res if not isinstance(res, dict) else {k: v for k, v in res.items() if k != "files"})
    val = np.fromiter((l for l in open(pack / "splits" / "validation.jsonl", encoding="utf-8")), dtype=object)
    print("validation rows", len(val))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
