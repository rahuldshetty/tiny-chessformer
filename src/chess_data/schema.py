"""Packed record schema for chess training data (MiniChessformer-GAB).

Two parallel arrays indexed by record i:

  states : uint8[N, 112]   structured STATE_DTYPE (little endian)
  legal  : uint64[N, 64]   4096-bit legality bitset over (from*64 + to)

Conventions
-----------
* square index: a1=0 .. h8=63 (python-chess order)
* piece codes: 0 empty, 1..6 white P N B R Q K, 7..12 black P N B R Q K
* stm: 0 white, 1 black
* castling bits: 1=K, 2=Q, 4=k, 8=q
* ep: en-passant target square 0..63, 255 = none
* halfmove: bucket 0..7 (min(clock // 10, 7)), 255 = unknown
* rep: repetition bucket 0..3, 255 = unknown
* score: int16 WHITE-POV centipawns. |score| >= MATE_BASE means mate in
  (|score| - MATE_BASE) moves (sign says who delivers it).
* move code: promo*4096 + from*64 + to, promo in {0 none, 1 N, 2 B, 3 R, 4 Q}
* value target: score of the best line of the selected analysis.
"""
from __future__ import annotations

import numpy as np
import chess

N_TARGETS = 8
STATE_DTYPE = np.dtype(
    [
        ("pieces", np.uint8, (64,)),
        ("stm", np.uint8),
        ("castling", np.uint8),
        ("ep", np.uint8),
        ("halfmove", np.uint8),
        ("rep", np.uint8),
        ("score", "<i2"),
        ("depth", np.uint8),
        ("n_targets", np.uint8),
        ("flags", np.uint8),
        ("knodes", "<u2"),
        ("tgt_move", "<u2", (N_TARGETS,)),
        ("tgt_weight", np.uint8, (N_TARGETS,)),
        ("reserved", np.uint8, (12,)),
    ],
    align=False,
)
STATE_BYTES = STATE_DTYPE.itemsize  # 112
LEGAL_U64 = 64
LEGAL_BYTES = LEGAL_U64 * 8  # 512

MATE_BASE = 30000
UNKNOWN = 255
FLAG_VALUE_VALID = 1
FLAG_VALUE_MATE = 2

PROMO_CODE = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}
PROMO_CHAR = {0: "", 1: "n", 2: "b", 3: "r", 4: "q"}
_PROMO_FROM_CHAR = {"n": 1, "b": 2, "r": 3, "q": 4}

PIECE_CODES = {
    (chess.PAWN, chess.WHITE): 1,
    (chess.KNIGHT, chess.WHITE): 2,
    (chess.BISHOP, chess.WHITE): 3,
    (chess.ROOK, chess.WHITE): 4,
    (chess.QUEEN, chess.WHITE): 5,
    (chess.KING, chess.WHITE): 6,
    (chess.PAWN, chess.BLACK): 7,
    (chess.KNIGHT, chess.BLACK): 8,
    (chess.BISHOP, chess.BLACK): 9,
    (chess.ROOK, chess.BLACK): 10,
    (chess.QUEEN, chess.BLACK): 11,
    (chess.KING, chess.BLACK): 12,
}

_PROMO_PIECE = {1: chess.KNIGHT, 2: chess.BISHOP, 3: chess.ROOK, 4: chess.QUEEN}


def move_to_code(mv: chess.Move) -> int:
    return PROMO_CODE[mv.promotion] * 4096 + mv.from_square * 64 + mv.to_square


def code_to_move(code: int) -> chess.Move:
    promo = code // 4096
    rem = code % 4096
    return chess.Move(rem // 64, rem % 64, _PROMO_PIECE.get(promo))


def uci_to_code(uci: str) -> int:
    frm = (ord(uci[0]) - 97) + 8 * (int(uci[1]) - 1)
    to = (ord(uci[2]) - 97) + 8 * (int(uci[3]) - 1)
    promo = 0
    if len(uci) > 4:
        promo = _PROMO_FROM_CHAR[uci[4].lower()]
    return promo * 4096 + frm * 64 + to


def parse_fen(fen: str):
    """Return (pieces uint8[64], stm, castling, ep). Handles 4-field FENs."""
    parts = fen.split()
    board_s, side, castling_s = parts[0], parts[1], parts[2]
    ep_s = parts[3] if len(parts) > 3 else "-"
    pieces = np.zeros(64, np.uint8)
    rank, file = 7, 0
    for ch in board_s:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            white = ch.isupper()
            pc = {"P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6}[ch.upper()]
            pieces[rank * 8 + file] = pc + (0 if white else 6)
            file += 1
    stm = 0 if side == "w" else 1
    castling = 0
    if "K" in castling_s:
        castling |= 1
    if "Q" in castling_s:
        castling |= 2
    if "k" in castling_s:
        castling |= 4
    if "q" in castling_s:
        castling |= 8
    ep = 255 if ep_s == "-" else (ord(ep_s[0]) - 97) + 8 * (int(ep_s[1]) - 1)
    return pieces, stm, castling, ep


def legal_mask(board: chess.Board) -> np.ndarray:
    """4096-bit from->to legality bitset as uint64[64]."""
    mask = np.zeros(LEGAL_U64, np.uint64)
    for mv in board.legal_moves:
        idx = mv.from_square * 64 + mv.to_square
        mask[idx >> 6] |= np.uint64(1) << np.uint64(idx & 63)
    return mask


def board_from_fen(fen: str) -> chess.Board:
    parts = fen.split()
    if len(parts) == 4:
        fen = fen + " 0 1"
    return chess.Board(fen)


def pack_soft_targets(codes, scores, k=N_TARGETS, tau=100.0, clip=1000.0):
    """Soft policy targets: weights = softmax(clip(score)/tau), top-k, 0..255."""
    scores = np.asarray(scores, dtype=np.float64)
    codes = np.asarray(codes, dtype=np.int64)
    s = np.clip(scores, -clip, clip)
    w = np.exp((s - s.max()) / tau)
    w = w / w.sum()
    order = np.argsort(-w)[:k]
    out_codes = np.zeros(N_TARGETS, np.uint16)
    out_w = np.zeros(N_TARGETS, np.uint8)
    sel = w[order]
    sel = sel / sel.sum()
    q = np.rint(sel * 255).astype(np.int64)
    if len(q) > 0 and q.sum() != 255:
        q[0] += 255 - int(q.sum())
    out_codes[: len(order)] = codes[order].astype(np.uint16)
    out_w[: len(order)] = np.clip(q, 0, 255).astype(np.uint8)
    return out_codes, out_w


def expected_score_white_pov(cp, mate, stm: int = 0):
    """Convert (cp, mate) -> white-POV score int, is_mate flag.

    Lichess eval `cp`/`mate` are white-POV (verified empirically against
    material balance in scripts/build_packed_shard.py --probe).
    """
    if mate is not None and not (isinstance(mate, float) and np.isnan(mate)):
        m = int(mate)
        val = MATE_BASE + abs(m)
        return (val if m > 0 else -val), True
    if cp is None or (isinstance(cp, float) and np.isnan(cp)):
        return 0, False
    v = int(round(float(cp)))
    v = max(-MATE_BASE + 1, min(MATE_BASE - 1, v))
    return v, False


def decode_state(row) -> dict:
    """Decode one structured record into python/numpy values for training."""
    return {
        "pieces": row["pieces"],
        "stm": int(row["stm"]),
        "castling": int(row["castling"]),
        "ep": int(row["ep"]),
        "halfmove": int(row["halfmove"]),
        "rep": int(row["rep"]),
        "score": int(row["score"]),
        "depth": int(row["depth"]),
        "n_targets": int(row["n_targets"]),
        "flags": int(row["flags"]),
        "knodes": int(row["knodes"]),
        "tgt_move": row["tgt_move"],
        "tgt_weight": row["tgt_weight"],
    }
