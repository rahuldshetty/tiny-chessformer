"""Stage 4 step 2: Stockfish MultiPV relabel of mined FENs -> packed shard.

Reads a mined JSONL (from scripts/mine_positions.py), runs a deep Stockfish
MultiPV analysis on every FEN, and packs the results into the same memmap
format as scripts/build_packed_shard.py (states.bin / legal.bin / meta.json),
so scripts/train.py can consume it directly.

One UCI engine is created and closed inside each worker task (finally), per
project rules.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chess_data import schema as S  # noqa: E402
from arena.arena import DEFAULT_STOCKFISH  # noqa: E402


def relabel_chunk(task):
    fens, stockfish, depth, nodes, multipv, tau = task
    t0 = time.time()
    recs = bytearray()
    masks = []
    kept = 0
    depth_sum = 0
    illegal = 0
    eng = chess.engine.SimpleEngine.popen_uci(stockfish)
    try:
        eng.configure({"Threads": 1, "Hash": 64})
        for fen in fens:
            try:
                board = chess.Board(fen)
                if board.is_game_over(claim_draw=True):
                    continue
                mask = S.legal_mask(board)
                pieces, stm, castling, ep = S.parse_fen(fen)
            except Exception:
                continue
            # both limits set: Stockfish stops at whichever comes first (guards against
            # pathological tactical positions where MultiPV depth labels explode)
            limit = chess.engine.Limit(depth=depth, nodes=nodes) if nodes > 0 else chess.engine.Limit(depth=depth)
            try:
                infos = eng.analyse(board, limit, multipv=multipv)
            except Exception:
                continue
            if isinstance(infos, dict):
                infos = [infos]
            mv_codes, scores = [], []
            best_depth = 0
            for inf in infos:
                pv = inf.get("pv")
                sc = inf.get("score")
                if not pv or sc is None:
                    continue
                mv = pv[0]
                code = S.move_to_code(mv)
                maskbit = mask[(code % 4096) >> 6] >> np.uint64((code % 4096) & 63) & np.uint64(1)
                if not maskbit:
                    illegal += 1
                    continue
                white_pov = sc.white().score(mate_score=30000)
                if white_pov is None:
                    white_pov = 0
                mv_codes.append(code)
                scores.append(float(white_pov))
                best_depth = max(best_depth, int(inf.get("depth", 0)))
            if not mv_codes:
                continue
            codes = np.asarray(mv_codes, np.int64)
            sc_w = np.asarray(scores, np.float64)
            _, first = np.unique(codes, return_index=True)
            first.sort()
            codes, sc_w = codes[first], sc_w[first]
            sc_stm = sc_w if stm == 0 else -sc_w

            tgt_codes, tgt_w = S.pack_soft_targets(codes, sc_stm, k=S.N_TARGETS, tau=tau, clip=1000.0)
            best_stm = float(sc_stm.max())
            value_white = best_stm if stm == 0 else -best_stm
            is_mate = abs(value_white) >= S.MATE_BASE

            rec = np.zeros(1, S.STATE_DTYPE)[0]
            rec["pieces"] = pieces
            rec["stm"] = stm
            rec["castling"] = castling
            rec["ep"] = ep
            rec["halfmove"] = S.UNKNOWN  # proto shards store UNKNOWN; model hm_emb has 9 buckets (0-8)
            rec["rep"] = S.UNKNOWN
            rec["score"] = int(np.clip(round(value_white), -32000, 32000))
            rec["depth"] = min(best_depth, 255)
            rec["knodes"] = 0
            rec["n_targets"] = int((tgt_w > 0).sum())
            rec["flags"] = S.FLAG_VALUE_VALID | (S.FLAG_VALUE_MATE if is_mate else 0)
            rec["tgt_move"] = tgt_codes
            rec["tgt_weight"] = tgt_w
            recs += rec.tobytes()
            masks.append(mask)
            kept += 1
            depth_sum += best_depth
    finally:
        eng.close()
    mask_arr = np.stack(masks).astype("<u8", copy=False) if masks else np.zeros((0, S.LEGAL_U64), "<u8")
    return bytes(recs), mask_arr.tobytes(), {"kept": kept, "depth_sum": depth_sum,
                                              "illegal": illegal, "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mined", required=True, help="JSONL from scripts/mine_positions.py")
    ap.add_argument("--out", required=True, help="output packed dir, e.g. datasets/packed/mined_v1")
    ap.add_argument("--stockfish", default=DEFAULT_STOCKFISH)
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--nodes", type=int, default=0, help="hard node cap per position (0 = none)")
    ap.add_argument("--multipv", type=int, default=8)
    ap.add_argument("--tau", type=float, default=100.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--max-positions", type=int, default=0)
    args = ap.parse_args()

    mined = Path(args.mined)
    if not mined.is_absolute():
        mined = ROOT / mined
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    fens = []
    for line in mined.read_text(encoding="utf-8").splitlines():
        if line.strip():
            fens.append(json.loads(line)["fen"])
    if args.max_positions:
        fens = fens[: args.max_positions]
    print(f"relabeling {len(fens)} positions depth={args.depth} nodes={args.nodes} multipv={args.multipv}", flush=True)

    tasks = []
    for i in range(0, len(fens), args.chunk):
        tasks.append((fens[i:i + args.chunk], str(ROOT / args.stockfish), args.depth,
                      args.nodes, args.multipv, args.tau))

    t0 = time.time()
    n_total = 0
    depth_sum = 0
    with open(out / "states.bin", "wb") as fs, open(out / "legal.bin", "wb") as fl:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for k, (sb, mb, st) in enumerate(ex.map(relabel_chunk, tasks)):
                fs.write(sb)
                fl.write(mb)
                n_total += st["kept"]
                depth_sum += st["depth_sum"]
                print(f"[chunk {k+1}/{len(tasks)}] kept={st['kept']} depth_sum={st['depth_sum']} "
                      f"secs={st['seconds']} total={n_total}", flush=True)

    n_states = (out / "states.bin").stat().st_size // S.STATE_BYTES
    n_legal = (out / "legal.bin").stat().st_size // S.LEGAL_BYTES
    assert n_states == n_legal == n_total, (n_states, n_legal, n_total)
    with open(out / "ids.jsonl", "w", encoding="utf-8") as f:
        for fen in fens:
            f.write(json.dumps({"fen": fen}) + "\n")
    meta = {
        "schema": "MiniChessformer-GAB packed v1",
        "state_bytes": S.STATE_BYTES,
        "legal_bytes": S.LEGAL_BYTES,
        "records": n_total,
        "source": {"mined": str(mined), "stockfish": str(args.stockfish)},
        "config": {"depth": args.depth, "nodes": args.nodes, "multipv": args.multipv, "tau": args.tau},
        "stats": {"mean_depth": depth_sum / max(n_total, 1), "seconds": round(time.time() - t0, 1)},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
