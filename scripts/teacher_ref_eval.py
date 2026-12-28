"""D0 — teacher reference evaluation for searchless_chess ONNX teachers (9M, 270M).

Scores every legal move of N held-out `proto_v1:validation` positions with the
searchless_chess ONNX models (cstr/searchless-chess-onnx, weights CC BY 4.0 DeepMind)
and compares against:
  * the dataset Stockfish MultiPV top line (proto_v1 target)
  * our student checkpoint's policy argmax (gab_stage3)
  * the dataset Stockfish score (value calibration)

Also runs 5 known-position sanity checks (mate-in-1, en passant, start) and a
halfmove-clock sensitivity check (FEN clock tokens are approximate for our packed rows).

Usage:
  python scripts/teacher_ref_eval.py --models 9M,270M --rows 512 --out results/distill/teacher_ref_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_data import schema as S  # noqa: E402
from chess_model.features import PackedShard  # noqa: E402
from chess_model.model import (  # noqa: E402
    MiniChessformerGAB,
    ModelConfig,
    legal_mask_full,
    move_logits_full,
)

ONNX_DIR = ROOT / "models" / "searchless-chess-onnx" / "files"
MODEL_FILES = {
    "9M": ONNX_DIR / "9M" / "model.onnx",
    "270M": ONNX_DIR / "270M" / "model_fp16.onnx",
}
# sanity positions from the exporter docstring (DeepMind searchless_chess)
SANITY = [
    ("start", chess.STARTING_FEN, None),
    ("italian", "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3", None),
    ("mate_in_1_Qxf7", "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"),
    ("back_rank_Rd8", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8"),
    ("en_passant", "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", None),
]

PT = [None, chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

CHARS = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "a", "b", "c", "d", "e", "f", "g", "h",
    "p", "n", "r", "k", "q", "P", "B", "N", "R", "Q", "K", "w", ".",
]
CI = {c: i for i, c in enumerate(CHARS)}
SPACE_CHARS = frozenset("12345678")
SEQ_LEN = 77


def tokenize_fen(fen: str) -> np.ndarray:
    """Reimplementation of searchless_chess src/tokenizer.py::tokenize (77 tokens)."""
    board_s, side, castling, en_passant, halfmoves_last, fullmoves = fen.split(" ")
    board = side + board_s.replace("/", "")
    idx: list[int] = []
    for ch in board:
        if ch in SPACE_CHARS:
            idx.extend(int(ch) * [CI["."]])
        else:
            idx.append(CI[ch])
    if castling == "-":
        idx.extend(4 * [CI["."]])
    else:
        idx.extend(CI[c] for c in castling)
        if len(castling) < 4:
            idx.extend((4 - len(castling)) * [CI["."]])
    if en_passant == "-":
        idx.extend(2 * [CI["."]])
    else:
        idx.extend(CI[c] for c in en_passant)
    halfmoves_last = (halfmoves_last + "..." )[:3]
    idx.extend(CI[x] for x in halfmoves_last)
    fullmoves = (fullmoves + "...")[:3]
    idx.extend(CI[x] for x in fullmoves)
    assert len(idx) == SEQ_LEN, len(idx)
    return np.asarray(idx, dtype=np.uint8)


def rec_to_board(rec, halfmove: int = 0, fullmove: int = 1) -> chess.Board:
    b = chess.Board(None)
    for sq, pc in enumerate(rec["pieces"]):
        pc = int(pc)
        if pc == 0:
            continue
        color = chess.WHITE if pc <= 6 else chess.BLACK
        b.set_piece_at(sq, chess.Piece(PT[((pc - 1) % 6) + 1], color))
    b.turn = chess.WHITE if int(rec["stm"]) == 0 else chess.BLACK
    cr = int(rec["castling"])
    r = 0
    r |= chess.BB_H1 if cr & 1 else 0
    r |= chess.BB_A1 if cr & 2 else 0
    r |= chess.BB_H8 if cr & 4 else 0
    r |= chess.BB_A8 if cr & 8 else 0
    b.castling_rights = r
    ep = int(rec["ep"])
    b.ep_square = None if ep == 255 else ep
    b.halfmove_clock = int(halfmove)
    b.fullmove_number = int(fullmove)
    return b


class Teacher:
    def __init__(self, name: str):
        import onnxruntime as ort

        self.name = name
        path = MODEL_FILES[name]
        so = ort.SessionOptions()
        so.intra_op_num_threads = 0
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.ort_providers = providers
        self.sess = ort.InferenceSession(str(path), so, providers=providers)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        self.bucket_values = np.asarray(
            json.loads((ONNX_DIR / "bucket_values.json").read_text()), dtype=np.float32
        )
        actions = json.loads((ONNX_DIR / "actions.json").read_text())
        self.uci_to_action = {u: i for i, u in enumerate(actions)}

    def score_moves(self, boards: list[chess.Board], batch: int = 256):
        """Return list (per board) of (moves, win_prob array) for all legal moves."""
        out = []
        pending_moves: list[list[chess.Move]] = []
        pending_rows: list[np.ndarray] = []
        pending_owner: list[int] = []
        for j, bd in enumerate(boards):
            moves = list(bd.legal_moves)
            if not moves:
                out.append(([], np.zeros(0, np.float32)))
                continue
            ft = tokenize_fen(bd.fen())
            valid_moves = []
            for mv in moves:
                aid = self.uci_to_action.get(mv.uci())
                if aid is None:
                    continue
                valid_moves.append(mv)
                row = np.zeros(79, dtype=np.int64)
                row[:SEQ_LEN] = ft
                row[SEQ_LEN] = aid
                pending_rows.append(row)
                pending_owner.append(j)
            pending_moves.append(valid_moves)
        win = np.zeros(len(pending_rows), dtype=np.float32)
        for s in range(0, len(pending_rows), batch):
            chunk = np.stack(pending_rows[s:s + batch]).astype(np.int64)
            lp = self.sess.run([self.out_name], {self.in_name: chunk})[0]
            win[s:s + batch] = np.exp(lp.astype(np.float32)).dot(self.bucket_values)

        per_row: dict[int, list] = {}
        for k, own in enumerate(pending_owner):
            per_row.setdefault(own, []).append(win[k])
        for j in range(len(boards)):
            if j in per_row:
                out.append((pending_moves[j], np.asarray(per_row[j], np.float32)))
        return out


def load_student(ckpt: Path):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_json(ck["config"])
    model = MiniChessformerGAB(cfg)
    model.load_state_dict(ck.get("ema") or ck["model"], strict=False)
    model.eval()
    return model


@torch.no_grad()
def student_top1(model, shard: PackedShard, idx: np.ndarray) -> np.ndarray:
    codes = []
    for s in range(0, len(idx), 256):
        b = shard.batch(idx[s:s + 256])
        out = model(piece=b["piece"], ep=b["ep"], stm=b["stm"], castling=b["castling"],
                    halfmove=b["halfmove"], rep=b["rep"], slots=b["slots"])
        plane, promo = out["plane"].float(), out["promo"].float()
        mask = legal_mask_full(b["legal"], b["piece"])
        logits = move_logits_full(plane, promo).masked_fill(~mask, -1e9)
        codes.extend(int(x) for x in logits.argmax(-1))
    return np.asarray(codes, dtype=np.int64)


def sf_win_prob(score_white: np.ndarray, stm: np.ndarray) -> np.ndarray:
    sc = np.where(stm == 0, score_white, -score_white).astype(np.float64)
    v = np.tanh(sc / 350.0)
    v = np.where(np.abs(sc) >= S.MATE_BASE, np.sign(sc), v)
    return 0.5 * (1.0 + v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="9M,270M")
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--data", default="datasets/packed/proto_v1")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--ckpt", default="checkpoints/gab_stage3/model.pt")
    ap.add_argument("--out", default="results/distill/teacher_ref_eval.json")
    ap.add_argument("--sensitivity-rows", type=int, default=64)
    args = ap.parse_args()

    shard = PackedShard(str(ROOT / args.data))
    idx = shard.split(args.split)[: args.rows]
    b = shard.batch(idx)
    stm = b["stm"].numpy()
    score_white = b["score"].numpy()
    sf_top1 = b["tgt_move"][:, 0].numpy()
    n_tgt = b["n_tgt"].numpy()
    tgt_all = b["tgt_move"].numpy()

    boards, keep = [], []
    for j, i in enumerate(idx):
        rec = shard.states[int(i)]
        hm_raw = int(rec["halfmove"])
        hm = 0 if hm_raw == S.UNKNOWN else min(hm_raw, 8) * 10
        bd = rec_to_board(rec, halfmove=hm, fullmove=1)
        try:
            if bd.is_valid() is False and not list(bd.legal_moves):
                continue
            _ = list(bd.legal_moves)
        except Exception:  # noqa: BLE001
            continue
        boards.append(bd)
        keep.append(j)
    keep = np.asarray(keep, dtype=np.int64)
    print(f"rows requested {len(idx)} usable {len(boards)}", flush=True)

    model = load_student(ROOT / args.ckpt)
    stu_top1 = student_top1(model, shard, idx)[keep]
    sf_top1_k = sf_top1[keep]
    stm_k = stm[keep]
    score_k = score_white[keep]
    n_tgt_k = n_tgt[keep]
    tgt_k = tgt_all[keep]
    sf_wp_best = sf_win_prob(score_k, stm_k)

    student_top1_vs_sf = float((stu_top1 == sf_top1_k).mean())
    # top-3 of student vs sf best (recompute quickly on the kept rows)
    print(f"student top1 vs SF best: {student_top1_vs_sf:.4f}", flush=True)

    res = {
        "protocol": (
            "held-out proto_v1 validation rows; searchless_chess ONNX teachers score every legal move "
            "(win prob = sum softmax(128 buckets)*bucket_values); FEN from packed state with "
            "halfmove=bucket*10, fullmove=1; SF best = dataset tgt_move[:,0]"
        ),
        "rows_requested": int(len(idx)),
        "rows_used": int(len(boards)),
        "student": {"ckpt": args.ckpt, "top1_vs_sf": student_top1_vs_sf},
        "models": {},
    }

    for name in args.models.split(","):
        name = name.strip()
        if not name:
            continue
        T = Teacher(name)
        t0 = time.time()
        scored = T.score_moves(boards)
        secs = time.time() - t0
        n_move_rows = int(sum(len(m) for m, _ in scored))

        top1_action = np.zeros(len(boards), dtype=np.int64)
        top1_wp = np.zeros(len(boards), dtype=np.float64)
        top1_wp_sfbest = np.zeros(len(boards), dtype=np.float64)
        in_sf_targets = np.zeros(len(boards), dtype=bool)
        ent = {f"{t:.2f}": np.zeros(len(boards)) for t in (0.02, 0.05, 0.10)}
        ok_rows = np.zeros(len(boards), dtype=bool)
        for j, (moves, wp) in enumerate(scored):
            if len(moves) == 0:
                continue
            ok_rows[j] = True
            k = int(np.argmax(wp))
            top1_action[j] = S.move_to_code(moves[k])
            top1_wp[j] = float(wp[k])
            sf_code = int(sf_top1_k[j])
            sf_idx = [q for q, mv in enumerate(moves) if S.move_to_code(mv) == sf_code]
            top1_wp_sfbest[j] = float(wp[sf_idx[0]]) if sf_idx else 0.0
            in_sf_targets[j] = bool((tgt_k[j, : int(n_tgt_k[j])] == top1_action[j]).any())
            for tt, arr in ent.items():
                x = (wp - wp.max()) / float(tt)
                p = np.exp(x); p /= p.sum()
                arr[j] = float(-(p * np.log(p + 1e-12)).sum())
        ok_rows &= top1_action > 0

        # sanity checks
        san = {}
        n_san_ok = 0
        for label, fen, expect_uci in SANITY:
            bd = chess.Board(fen)
            moves, wp = T.score_moves([bd])[0]
            best = moves[int(np.argmax(wp))].uci() if len(moves) else None
            san[label] = {"best": best, "expected": expect_uci}
            if expect_uci is not None:
                n_san_ok += int(best == expect_uci)

        # halfmove sensitivity: recompute top-1 on a subset with halfmove=0
        sub = min(args.sensitivity_rows, len(boards))
        alt_boards = []
        for j in range(sub):
            rec = shard.states[int(idx[keep[j]])]
            alt_boards.append(rec_to_board(rec, halfmove=0, fullmove=1))
        alt = T.score_moves(alt_boards)
        agree = float(np.mean([
            1.0 if (len(alt[j][0]) and len(scored[j][0]) and
                    alt[j][0][int(np.argmax(alt[j][1]))] == scored[j][0][int(np.argmax(scored[j][1]))])
            else 0.0 for j in range(sub)
        ]))

        m = {
            "top1_vs_sf": float((top1_action[ok_rows] == sf_top1_k[ok_rows]).mean()),
            "top1_in_sf_multipv_targets": float(in_sf_targets[ok_rows].mean()),
            "top1_vs_student": float((top1_action[ok_rows] == stu_top1[ok_rows]).mean()),
            "value_mae_bestmove_vs_sf": float(np.abs(top1_wp[ok_rows] - sf_wp_best[ok_rows]).mean()),
            "value_pearson_bestmove_vs_sf": float(
                np.corrcoef(top1_wp[ok_rows], sf_wp_best[ok_rows])[0, 1]
            ),
            "winprob_mean": float(top1_wp[ok_rows].mean()),
            "sf_winprob_mean": float(sf_wp_best[ok_rows].mean()),
            "soft_target_entropy_at_T": {
                tt: float(arr[ok_rows].mean()) for tt, arr in ent.items()
            },
            "halfmove_sensitivity_top1_agree": agree,
            "sanity": san,
            "sanity_expect_ok": f"{n_san_ok}/3",
            "ort_providers": T.ort_providers,
            "move_rows": n_move_rows,
            "seconds": round(secs, 1),
            "move_rows_per_s": round(n_move_rows / max(secs, 1e-6), 1),
        }
        res["models"][name] = m
        print(name, json.dumps({k: v for k, v in m.items() if k != "sanity"}), flush=True)
        print(name, "sanity", json.dumps(san), flush=True)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
