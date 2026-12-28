"""Packed-shard batch loading + tensor encoding for MiniChessformer-GAB.

Reads datasets/packed/<name>/{states.bin,legal.bin,splits/<split>.jsonl}
(see src/chess_data/schema.py for the record layout) and produces the
tensors the model consumes plus targets for the losses.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from chess_data import schema as S

MOVE_SPACE = 5 * 4096          # promo(5) x from(64) x to(64)
MAX_SLOTS = 8192               # engam memory slots per hash head (power of two)
HALF_MOVE_UNKNOWN = 8          # bucket index used when the clock is unknown
REP_UNKNOWN = 4                # bucket index used when repetition is unknown


# ------------------------------------------------------------------ zobrist
def _raw_u64(rng: np.random.Generator, shape) -> np.ndarray:
    n = int(np.prod(shape))
    return rng.bit_generator.random_raw(n).astype(np.uint64).reshape(shape)


def _make_zobrist(seed: int = 0x5EEDC0DE):
    rng = np.random.default_rng(seed)
    piece = _raw_u64(rng, (2, 13, 64))
    piece[:, 0, :] = 0                      # empty squares contribute nothing
    stm = _raw_u64(rng, (2, 2))   # [hash head, stm]
    cas = _raw_u64(rng, (2, 16))
    return piece, stm, cas


_Z_PIECE, _Z_STM, _Z_CAS = _make_zobrist()
_SQ = np.arange(64, dtype=np.int64)[None, :]


def zobrist_slots(pieces: np.ndarray, stm: np.ndarray, castling: np.ndarray) -> np.ndarray:
    """Two independent hash-head slot indices (B, 2) from pieces/stm/castling."""
    pieces = pieces.astype(np.int64)
    out = np.zeros((pieces.shape[0], 2), dtype=np.int64)
    for h in range(2):
        keys = _Z_PIECE[h][pieces, _SQ]                     # (B, 64)
        hsh = np.bitwise_xor.reduce(keys, axis=1) ^ _Z_STM[h][stm] ^ _Z_CAS[h][castling]
        out[:, h] = (hsh & np.uint64(MAX_SLOTS - 1)).astype(np.int64)
    return out


# ------------------------------------------------------------------- shard
class PackedShard:
    def __init__(self, root: str):
        self.root = Path(root)
        self.states = np.memmap(self.root / "states.bin", dtype=S.STATE_DTYPE, mode="r")
        self.legal = np.memmap(self.root / "legal.bin", dtype=np.uint64, mode="r").reshape(-1, S.LEGAL_U64)
        assert len(self.states) == len(self.legal), "states/legal length mismatch"
        self.n = len(self.states)

    def split(self, name: str) -> np.ndarray:
        p = self.root / "splits" / f"{name}.jsonl"
        with open(p, "r", encoding="utf-8") as f:
            return np.fromiter((json.loads(line)["i"] for line in f if line.strip()), dtype=np.int64)

    def batch(self, indices: Sequence[int]) -> dict:
        idx = np.asarray(indices, dtype=np.int64)
        rec = self.states[idx]
        pieces = rec["pieces"].astype(np.int64)
        ep = rec["ep"].astype(np.int64)
        ep_flag = ((ep[:, None] == _SQ) & (ep[:, None] != S.UNKNOWN)).astype(np.float32)
        hm = np.where(rec["halfmove"] == S.UNKNOWN, HALF_MOVE_UNKNOWN, rec["halfmove"]).astype(np.int64)
        rep = np.where(rec["rep"] == S.UNKNOWN, REP_UNKNOWN, rec["rep"]).astype(np.int64)
        legal_u8 = np.ascontiguousarray(self.legal[idx]).view(np.uint8)          # (B, 512)
        legal = np.unpackbits(legal_u8, axis=1, bitorder="little").astype(bool)   # (B, 4096)
        stm = rec["stm"].astype(np.int64)
        cas = rec["castling"].astype(np.int64)
        slots = zobrist_slots(pieces.astype(np.uint8), stm, cas)
        return {
            "piece": torch.from_numpy(pieces),
            "ep": torch.from_numpy(ep_flag),
            "stm": torch.from_numpy(stm),
            "castling": torch.from_numpy(cas),
            "halfmove": torch.from_numpy(hm),
            "rep": torch.from_numpy(rep),
            "slots": torch.from_numpy(slots),
            "legal": torch.from_numpy(legal),
            "score": torch.from_numpy(rec["score"].astype(np.int64)),
            "flags": torch.from_numpy(rec["flags"].astype(np.int64)),
            "tgt_move": torch.from_numpy(rec["tgt_move"].astype(np.int64)),
            "tgt_w": torch.from_numpy(rec["tgt_weight"].astype(np.float32)),
            "n_tgt": torch.from_numpy(rec["n_targets"].astype(np.int64)),
        }


def move(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
