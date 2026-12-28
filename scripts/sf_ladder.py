"""Stockfish node ladder for our model: measure arena Elo at several SF node budgets.

Example:
  python scripts/sf_ladder.py --row policy --nodes 1,10,50 --units 12 \
      --out-dir results/arena/ladder
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT = "checkpoints/gab_stage3/model.pt"


def spec(row: str, nodes: int) -> str:
    if row == "policy":
        return f"policy:ckpt={CKPT},T=0"
    return f"mcts:ckpt={CKPT},sims=32,batch=32"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", choices=["policy", "mcts"], required=True)
    ap.add_argument("--nodes", default="1,10,50")
    ap.add_argument("--units", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-seconds", type=float, default=1500.0,
                    help="stop starting new levels past this wall-clock budget")
    ap.add_argument("--out-dir", default="results/arena/ladder")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for nodes in [int(x) for x in args.nodes.split(",")]:
        if time.time() - t0 > args.max_seconds:
            rows.append({"nodes": nodes, "status": "skipped_budget"})
            print(f"[ladder] skip nodes={nodes} (budget)", flush=True)
            continue
        tag = f"{args.row}_sf{nodes}"
        cmd = [
            sys.executable, str(ROOT / "scripts" / "run_arena.py"),
            "--a", spec(args.row, nodes), "--b", f"sf:nodes={nodes}",
            "--units", str(args.units), "--seed", str(args.seed),
            "--workers", "1", "--out-dir", args.out_dir, "--tag", tag,
        ]
        t = time.time()
        print(f"[ladder] start {tag}", flush=True)
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        dt = time.time() - t
        summary_path = out_dir / tag / "summary.json"
        entry = {"nodes": nodes, "tag": tag, "seconds": round(dt, 1),
                 "returncode": proc.returncode}
        if summary_path.exists():
            s = json.loads(summary_path.read_text())
            entry.update({k: s[k] for k in
                          ("a", "b", "wins_a", "draws", "losses_a", "score_a",
                           "elo", "elo_ci95", "mean_plies", "units")
                          if k in s})
        else:
            entry["stderr_tail"] = proc.stderr[-800:]
        rows.append(entry)
        print(f"[ladder] done {tag}: {json.dumps(entry)}", flush=True)

    out = out_dir / f"{args.row}_ladder.json"
    out.write_text(json.dumps({"row": args.row, "ckpt": CKPT,
                               "units": args.units, "seed": args.seed,
                               "levels": rows}, indent=2))
    print(f"[ladder] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
