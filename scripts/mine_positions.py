"""Stage 4 mining loop, step 1: play games and record failure positions.

Plays two kinds of games with the current checkpoint:
  * self-play   (both sides = model, temperature sampled)
  * sparring    (model vs Stockfish at a fixed node budget)

At every model-to-move position the model's policy distribution and value are
recorded together with a cheap shallow Stockfish probe (best move + stm-POV
expected score).  A position is kept as a mining candidate when any of:
  * model top-1 move != Stockfish best move                 (policy disagreement)
  * |model value - SF expected score| > value_err_tol        (value error)
  * normalised policy entropy (H / log n_legal) > entropy_tol (uncertainty)

Outputs:
  <out>.jsonl        one line per unique candidate FEN (4-field FEN + stats)
  <out>.summary.json run configuration and aggregate stats

The Full FEN (with halfmove/fullmove counters) is stored as `fen`; FENs are
deduplicated on the 4-field key.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arena.arena import DEFAULT_OPENINGS as OPENINGS, DEFAULT_STOCKFISH  # noqa: E402
from chess_model.inference import ModelPlayer  # noqa: E402
from chess_data import schema as S  # noqa: E402


def sf_expected_stm(info: dict) -> float:
    """Shallow Stockfish probe -> stm-POV expected score in [-1, 1]."""
    sc = info["score"].white()  # white POV
    v = sc.score(mate_score=30000)
    if v is None:
        return 0.0
    return float(math.tanh(v / 350.0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/gab_stage3/model.pt")
    ap.add_argument("--out", default="results/stage4/mine_iter1.jsonl")
    ap.add_argument("--stockfish", default=DEFAULT_STOCKFISH)
    ap.add_argument("--self-play-games", type=int, default=8)
    ap.add_argument("--sparring-games", type=int, default=8)
    ap.add_argument("--spar-nodes", type=int, default=100)
    ap.add_argument("--probe-nodes", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-plies", type=int, default=140)
    ap.add_argument("--value-err-tol", type=float, default=0.20)
    ap.add_argument("--entropy-tol", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-candidates", type=int, default=0)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    player = ModelPlayer.from_checkpoint(str(ROOT / args.ckpt), device=args.device or None)
    rng = np.random.default_rng(args.seed)

    eng = chess.engine.SimpleEngine.popen_uci(str(ROOT / args.stockfish))
    try:
        eng.configure({"Threads": 1, "Hash": 32})
        seen = {}
        stats = {"positions": 0, "disagree": 0, "value_err": 0, "entropy": 0,
                 "candidates": 0, "games": 0, "plies": 0, "chars": {}}
        t0 = time.time()
        n_self = args.self_play_games
        n_spar = args.sparring_games

        for gi in range(n_self + n_spar):
            mode = "self" if gi < n_self else "spar"
            o = OPENINGS[gi % len(OPENINGS)]
            board = chess.Board()
            for u in o.split():
                board.push_uci(u)
            model_color = chess.WHITE if gi % 2 == 0 else chess.BLACK
            plies = len(board.move_stack)
            while not board.is_game_over(claim_draw=True) and plies < args.max_plies:
                model_turn = (mode == "self") or (board.turn == model_color)
                if model_turn:
                    codes, logits, value = player.move_logits(board)
                    z = logits - logits.max()
                    p = np.exp(z)
                    p /= p.sum()
                    top = int(np.argmax(p))
                    ent = float(-(p * np.log(p + 1e-12)).sum())
                    ent_norm = ent / max(math.log(len(p)), 1e-9)

                    probe = eng.analyse(board, chess.engine.Limit(nodes=args.probe_nodes), multipv=1)
                    if isinstance(probe, list):
                        probe = probe[0]
                    sf_best = probe["pv"][0]
                    sf_v = sf_expected_stm(probe)
                    disagree = int(S.code_to_move(int(codes[top])) != sf_best)
                    verr = abs(value - sf_v)

                    stats["positions"] += 1
                    stats["disagree"] += disagree
                    stats["value_err"] += int(verr > args.value_err_tol)
                    stats["entropy"] += int(ent_norm > args.entropy_tol)

                    chars = []
                    if disagree:
                        chars.append("policy_disagree")
                    if verr > args.value_err_tol:
                        chars.append("value_error")
                    if ent_norm > args.entropy_tol:
                        chars.append("high_entropy")
                    if chars:
                        key = " ".join(board.fen().split()[:4])
                        if key not in seen:
                            seen[key] = {
                                "fen": board.fen(),
                                "key": key,
                                "chars": chars,
                                "mode": mode,
                                "ply": plies,
                                "model_top1_p": float(p[top]),
                                "model_entropy_norm": ent_norm,
                                "model_value_stm": float(value),
                                "sf_best_uci": sf_best.uci(),
                                "sf_expected_stm": sf_v,
                                "value_err": float(verr),
                                "n_legal": int(len(codes)),
                            }
                            stats["candidates"] += 1
                            for c in chars:
                                stats["chars"][c] = stats["chars"].get(c, 0) + 1

                    if args.temperature <= 1e-6:
                        mv = S.code_to_move(int(codes[top]))
                    else:
                        mv = S.code_to_move(int(codes[int(rng.choice(len(codes), p=p))]))
                    if args.max_candidates and stats["candidates"] >= args.max_candidates:
                        break
                else:
                    mv = eng.play(board, chess.engine.Limit(nodes=args.spar_nodes)).move
                board.push(mv)
                plies += 1
            stats["games"] += 1
            stats["plies"] += plies
            print(f"[game {gi+1}/{n_self+n_spar} {mode}] opening={o!r} plies={plies} "
                  f"candidates={stats['candidates']} elapsed={time.time()-t0:.1f}s", flush=True)
            if args.max_candidates and stats["candidates"] >= args.max_candidates:
                break
    finally:
        eng.close()

    rows = list(seen.values())
    for r in rows:
        r["severity"] = round(r["value_err"] + r["model_entropy_norm"] + 0.5 * float("policy_disagree" in r["chars"]), 4)
    rows.sort(key=lambda r: -r["severity"])
    if args.max_candidates:
        rows = rows[: args.max_candidates]
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {
        "ckpt": args.ckpt,
        "config": vars(args),
        "stats": stats,
        "positions": stats["positions"],
        "disagree_frac": stats["disagree"] / max(stats["positions"], 1),
        "value_err_frac": stats["value_err"] / max(stats["positions"], 1),
        "entropy_frac": stats["entropy"] / max(stats["positions"], 1),
        "seconds": round(time.time() - t0, 1),
        "out": str(out),
    }
    sp = out.with_suffix(".summary.json")
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("positions", "disagree_frac", "value_err_frac",
                                              "entropy_frac", "seconds")}, indent=2))
    print(f"wrote {len(rows)} candidates -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
