"""Phase 0 hard-mode sweep: batched MCTS sims ladder vs Stockfish 10,000 nodes.

Runs the arena sequentially for each sims value on the SAME opening units and seed
so the rows are comparable (paired). Each row writes results/arena/hard_sweep/sims<N>/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arena import arena  # noqa: E402

CKPT = "checkpoints/gab_stage3/model.pt"
CONFIGS = [
    (32, 32),
    (200, 64),
    (800, 64),
]


def main() -> None:
    units = 12
    seed = 1234
    rows = []
    for sims, batch in CONFIGS:
        a = f"mcts:ckpt={CKPT},sims={sims},batch={batch}"
        b = "sf:nodes=10000"
        tag = f"sims{sims}"
        t0 = time.perf_counter()
        print(f"=== starting {tag} a={a} b={b} units={units} seed={seed}", flush=True)
        arena.main(["--a", a, "--b", b, "--units", str(units), "--seed", str(seed),
                    "--workers", "1", "--out-dir", "results/arena/hard_sweep", "--tag", tag])
        s = json.loads((ROOT / "results/arena/hard_sweep" / tag / "summary.json").read_text())
        rows.append({"sims": sims, "batch": batch, "wins": s["wins_a"], "draws": s["draws"],
                     "losses": s["losses_a"], "score": s["score_a"], "elo": s["elo"],
                     "elo_ci95": s["elo_ci95"], "mean_plies": s["mean_plies"],
                     "seconds": s["seconds"], "wall": round(time.perf_counter() - t0, 1)})
        print(f"=== done {tag}: W{s['wins_a']} D{s['draws']} L{s['losses_a']} "
              f"Elo {s['elo']} ({s['elo_ci95']}) in {rows[-1]['wall']}s", flush=True)

    out = ROOT / "results/arena/hard_sweep/sweep_summary.json"
    out.write_text(json.dumps({"ckpt": CKPT, "units": units, "seed": seed,
                               "opponent": "sf:nodes=10000", "rows": rows}, indent=2))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
