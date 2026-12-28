"""Benchmark batched vs sequential MCTS for MiniChessformer-GAB.

Reports net evals/s and leaf-sims/s for several (batch, sims) settings, plus the
selected move vs policy-argmax so we can see that search actually changes the move.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_model.inference import ModelPlayer  # noqa: E402

POSITIONS = [
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 0 8",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4rrk1/pp1n1ppp/2pb4/3p4/3P4/2NB1N2/PPP2PPP/R2QR1K1 b - - 1 12",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/gab_stage3/model.pt")
    ap.add_argument("--device", default="")
    ap.add_argument("--budgets", default="32:8,32:32,200:8,200:32,200:64,800:64,800:128")
    ap.add_argument("--out", default="results/arena/bench_mcts.json")
    args = ap.parse_args()

    player = ModelPlayer.from_checkpoint(str(ROOT / args.ckpt), device=args.device or None)
    boards = [chess.Board(f) for f in POSITIONS]

    # sanity: batched eval == single eval
    plane_b, promo_b, val_b = player.evaluate_boards(boards[:3])
    pl0, pr0, v0 = player.evaluate(boards[0])
    d_val = abs(float(val_b[0]) - v0)

    rows = []
    for spec in args.budgets.split(","):
        sims_s, batch_s = spec.split(":")
        sims, batch = int(sims_s), int(batch_s)
        t0 = time.perf_counter()
        moves = []
        for b in boards:
            moves.append(player.select_move_mcts(b, sims=sims, batch=batch).uci())
        dt = time.perf_counter() - t0
        # evals: 1 root + sims leaves per move
        evals = (sims + 1) * len(boards)
        rows.append({"sims": sims, "batch": batch, "moves": moves,
                     "sec_total": round(dt, 3),
                     "sec_per_move": round(dt / len(boards), 3),
                     "evals_per_s": round(evals / dt, 1),
                     "sims_per_s": round(sims / (dt / len(boards)), 1)})
        print(f"sims={sims:5d} batch={batch:4d}  {dt/len(boards):7.3f}s/move  "
              f"{evals/dt:8.1f} evals/s  moves={moves}", flush=True)

    # policy-argmax reference + sequential baseline timing at sims=32
    greedy = [player.select_move(b).uci() for b in boards]
    t0 = time.perf_counter()
    seq_moves = [player.select_move_mcts_sequential(b, sims=32).uci() for b in boards]
    dt_seq = time.perf_counter() - t0
    print(f"sequential sims=32 (batch=1) {dt_seq/len(boards):.3f}s/move moves={seq_moves}", flush=True)

    out = {"ckpt": args.ckpt, "positions": POSITIONS, "value_mismatch": d_val,
           "greedy_moves": greedy, "sequential_sims32": {"moves": seq_moves,
           "sec_per_move": round(dt_seq / len(boards), 3)}, "sweep": rows}
    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p)


if __name__ == "__main__":
    main()
