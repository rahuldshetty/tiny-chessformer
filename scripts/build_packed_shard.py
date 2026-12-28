"""Pack Lichess/chess-position-evaluations parquet row groups into packed memmap arrays.

Output (in --out):
  states.bin   raw bytes, N * STATE_BYTES (112), structured STATE_DTYPE
  legal.bin    raw bytes, N * 512, uint64[64] per record (4096-bit from->to mask)
  meta.json    counts, config, stats

Per FEN (MultiPV group) we select the deepest analysis (preferring one with
>=2 candidate moves), build stm-POV soft policy targets via softmax(delta_cp/tau)
over legal candidates, and a white-POV value target from the best line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chess_data import schema as S  # noqa: E402


def pack_group(task):
    parquet_path, rg, min_depth, tau = task
    t0 = time.time()
    pf = pq.ParquetFile(parquet_path)
    tbl = pf.read_row_group(rg, columns=["fen", "line", "depth", "knodes", "cp", "mate"])
    fens = tbl["fen"].to_pylist()
    lines = tbl["line"].to_pylist()
    depths = tbl["depth"].to_pylist()
    knodes = tbl["knodes"].to_pylist()
    cps = tbl["cp"].to_pylist()
    mates = tbl["mate"].to_pylist()

    groups = defaultdict(list)
    for i, fen in enumerate(fens):
        groups[fen].append(i)

    recs = bytearray()
    masks = []
    stats = {"fens": len(groups), "kept": 0, "depth_sum": 0, "mate": 0, "ntgt_hist": defaultdict(int),
             "single_target": 0, "illegal_dropped": 0, "skipped_terminal": 0}

    for fen, idxs in groups.items():
        ana = {}
        for i in idxs:
            key = (int(depths[i]), int(knodes[i]))
            ana.setdefault(key, []).append(i)
        cands = sorted(ana.items(), key=lambda kv: kv[0], reverse=True)
        sel = None
        for key, rows in cands:
            if key[0] >= min_depth:
                uniq = {lines[i].split(" ", 1)[0] for i in rows}
                if len(uniq) >= 2:
                    sel = (key, rows)
                    break
        if sel is None:
            for key, rows in cands:
                if key[0] >= min_depth:
                    sel = (key, rows)
                    break
        if sel is None:
            continue
        (depth, kn), rows = sel
        try:
            pieces, stm, castling, ep = S.parse_fen(fen)
            board = S.board_from_fen(fen)
            if board.is_game_over():
                stats["skipped_terminal"] += 1
                continue
            mask = S.legal_mask(board)
        except Exception:
            continue

        mv_codes, scores = [], []
        for i in rows:
            uci = lines[i].split(" ", 1)[0]
            try:
                code = S.uci_to_code(uci)
            except Exception:
                continue
            from_sq, to_sq = (code % 4096) // 64, (code % 4096) % 64
            if not ((mask[from_sq * 64 + to_sq >> 6] >> np.uint64((from_sq * 64 + to_sq) & 63)) & np.uint64(1)):
                stats["illegal_dropped"] += 1
                continue
            sc_w, _ = S.expected_score_white_pov(cps[i], mates[i], stm)
            mv_codes.append(code)
            scores.append(sc_w)
        if not mv_codes:
            continue

        codes = np.asarray(mv_codes, np.int64)
        sc_w = np.asarray(scores, np.float64)
        # dedupe by move code keeping first (highest-ranked) occurrence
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
        rec["halfmove"] = S.UNKNOWN  # FEN in this dataset has no halfmove counters
        rec["rep"] = S.UNKNOWN
        rec["score"] = int(np.clip(round(value_white), -32000, 32000))
        rec["depth"] = min(depth, 255)
        rec["knodes"] = min(kn, 65535)
        rec["n_targets"] = int((tgt_w > 0).sum())
        rec["flags"] = S.FLAG_VALUE_VALID | (S.FLAG_VALUE_MATE if is_mate else 0)
        rec["tgt_move"] = tgt_codes
        rec["tgt_weight"] = tgt_w

        recs += rec.tobytes()
        masks.append(mask)
        stats["kept"] += 1
        stats["depth_sum"] += depth
        stats["mate"] += int(is_mate)
        stats["ntgt_hist"][int(rec["n_targets"])] += 1
        stats["single_target"] += int(rec["n_targets"] == 1)

    dt = time.time() - t0
    stats["ntgt_hist"] = dict(stats["ntgt_hist"])
    stats["seconds"] = round(dt, 1)
    if masks:
        mask_arr = np.stack(masks).astype("<u8", copy=False)
    else:
        mask_arr = np.zeros((0, S.LEGAL_U64), "<u8")
    return bytes(recs), mask_arr.tobytes(), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--row-groups", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-depth", type=int, default=8)
    ap.add_argument("--tau", type=float, default=100.0)
    ap.add_argument("--max-positions", type=int, default=0)
    args = ap.parse_args()

    rgs = []
    for tok in args.row_groups.split(","):
        tok = tok.strip()
        if "-" in tok:
            a, b = tok.split("-")
            rgs.extend(range(int(a), int(b) + 1))
        elif tok:
            rgs.append(int(tok))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tasks = [(args.parquet, rg, args.min_depth, args.tau) for rg in rgs]
    n_total = 0
    agg = {"fens": 0, "kept": 0, "depth_sum": 0, "mate": 0, "single_target": 0,
           "illegal_dropped": 0, "skipped_terminal": 0, "ntgt_hist": defaultdict(int), "per_rg": []}

    with open(out / "states.bin", "wb") as fs, open(out / "legal.bin", "wb") as fl:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for rg, (state_bytes, mask_bytes, st) in zip(rgs, ex.map(pack_group, tasks)):
                if args.max_positions and n_total + st["kept"] > args.max_positions:
                    keep = args.max_positions - n_total
                    state_bytes = state_bytes[: keep * S.STATE_BYTES]
                    mask_bytes = mask_bytes[: keep * S.LEGAL_BYTES]
                    st = dict(st)
                    st["kept"] = keep
                    st["truncated"] = True
                fs.write(state_bytes)
                fl.write(mask_bytes)
                n_total += st["kept"]
                for k in ("fens", "kept", "depth_sum", "mate", "single_target", "illegal_dropped", "skipped_terminal"):
                    agg[k] += st.get(k, 0)
                for k, v in st.get("ntgt_hist", {}).items():
                    agg["ntgt_hist"][int(k)] += v
                agg["per_rg"].append({"rg": rg, **{k: st.get(k) for k in ("kept", "seconds")}})
                print(f"[rg {rg}] kept={st['kept']} secs={st.get('seconds')} total={n_total}", flush=True)
                if args.max_positions and n_total >= args.max_positions:
                    break

    n_states = (out / "states.bin").stat().st_size // S.STATE_BYTES
    n_legal = (out / "legal.bin").stat().st_size // S.LEGAL_BYTES
    assert n_states == n_legal == n_total, (n_states, n_legal, n_total)

    meta = {
        "schema": "MiniChessformer-GAB packed v1",
        "state_bytes": S.STATE_BYTES,
        "legal_bytes": S.LEGAL_BYTES,
        "records": n_total,
        "source": {
            "hf_repo_id": "Lichess/chess-position-evaluations",
            "file": Path(args.parquet).name,
            "row_groups": rgs,
        },
        "config": {"min_depth": args.min_depth, "tau": args.tau, "max_positions": args.max_positions,
                   "targets_per_record": S.N_TARGETS},
        "stats": {
            "fens_seen": agg["fens"],
            "kept": agg["kept"],
            "single_target": agg["single_target"],
            "mate_value_frac": (agg["mate"] / max(agg["kept"], 1)),
            "mean_depth": agg["depth_sum"] / max(agg["kept"], 1),
            "illegal_dropped": agg["illegal_dropped"],
            "skipped_terminal": agg["skipped_terminal"],
            "ntgt_hist": dict(sorted(agg["ntgt_hist"].items())),
            "per_rg": agg["per_rg"],
            "seconds": round(time.time() - t0, 1),
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta["stats"].items() if k != "per_rg"}, indent=2))


if __name__ == "__main__":
    main()
