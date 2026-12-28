"""Sanity-check a packed shard and reserve the held-out validation split.

Writes:
  datasets/packed/proto_v1/ids.jsonl          one {"i": record_index} per record
  datasets/packed/proto_v1/splits/            train.jsonl / validation.jsonl / split_manifest.json
  datasets/packed/proto_v1/splits/README.md   mapping of split files to memmap arrays + shas
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chess_data import schema as S  # noqa: E402
from auto_distil_kit import splits  # noqa: E402

PACK = Path("datasets/packed/proto_v1")
SEED = 1234
VAL_FRACTION = 0.01
MAX_VAL = 30000

PT = [None, chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def rec_to_board(rec) -> chess.Board:
    b = chess.Board(None)
    for sq, pc in enumerate(rec["pieces"]):
        pc = int(pc)
        if pc == 0:
            continue
        color = chess.WHITE if pc <= 6 else chess.BLACK
        pt = PT[((pc - 1) % 6) + 1]
        b.set_piece_at(sq, chess.Piece(pt, color))
    b.turn = chess.WHITE if int(rec["stm"]) == 0 else chess.BLACK
    cr = int(rec["castling"])
    rights = 0
    if cr & 1:
        rights |= chess.BB_H1
    if cr & 2:
        rights |= chess.BB_A1
    if cr & 4:
        rights |= chess.BB_H8
    if cr & 8:
        rights |= chess.BB_A8
    b.castling_rights = rights
    ep = int(rec["ep"])
    b.ep_square = None if ep == 255 else ep
    b.halfmove_clock = 0
    b.fullmove_number = 1
    return b


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    states = np.memmap(PACK / "states.bin", dtype=S.STATE_DTYPE, mode="r")
    legal = np.memmap(PACK / "legal.bin", dtype="<u8", mode="r").reshape(-1, S.LEGAL_U64)
    n = len(states)
    assert len(legal) == n
    print("records", n, "states MB", round(n * S.STATE_BYTES / 1e6, 1), "legal MB", round(n * S.LEGAL_BYTES / 1e6, 1))

    # ---- record sanity ----
    rng = np.random.default_rng(0)
    idx = rng.choice(n, size=2000, replace=False)
    bad_mask = bad_tgt = bad_wsum = 0
    for i in idx:
        rec = states[i]
        b = rec_to_board(rec)
        lm = set(b.legal_moves)
        # stored mask
        m = np.zeros(S.LEGAL_U64, np.uint64)
        for mv in lm:
            k = mv.from_square * 64 + mv.to_square
            m[k >> 6] |= np.uint64(1) << np.uint64(k & 63)
        if not np.array_equal(m, np.asarray(legal[i])):
            bad_mask += 1
        nt = int(rec["n_targets"])
        w = rec["tgt_weight"][:nt].astype(np.int64)
        if nt and int(w.sum()) != 255:
            bad_wsum += 1
        for c in rec["tgt_move"][:nt]:
            try:
                mv = S.code_to_move(int(c))
            except Exception:
                bad_tgt += 1
                continue
            if mv not in lm:
                bad_tgt += 1
    print(f"sanity on 2000 records: mask_mismatch={bad_mask} illegal_targets={bad_tgt} weight_sum_mismatch={bad_wsum}")
    assert bad_mask == 0 and bad_tgt == 0 and bad_wsum == 0

    for i in idx[:3]:
        rec = states[i]
        b = rec_to_board(rec)
        nt = int(rec["n_targets"])
        tgt = [(b.san(S.code_to_move(int(c))), int(w)) for c, w in zip(rec["tgt_move"][:nt], rec["tgt_weight"][:nt])]
        print("sample", i, "fen", b.fen(), "score", int(rec["score"]), "depth", int(rec["depth"]), "n_tgt", nt, tgt[:4])

    # ---- ids.jsonl + split ----
    ids_path = PACK / "ids.jsonl"
    if not ids_path.exists():
        with open(ids_path, "w", encoding="utf-8", newline="\n") as f:
            for i in range(n):
                f.write('{"i": %d}\n' % i)
    print("ids.jsonl bytes", ids_path.stat().st_size)

    print(inspect.getsource(splits.choose_validation_count))
    res = splits.create_split(
        ids_path,
        PACK / "splits",
        seed=SEED,
        validation_fraction=VAL_FRACTION,
        validation_samples=None,
        max_validation_samples=MAX_VAL,
    )
    print("split:", res.train_records, "train /", res.validation_records, "validation, seed", res.seed)

    val_idx = np.array([json.loads(l)["i"] for l in open(res.validation_path, encoding="utf-8")], np.int64)
    print("val idx: n", len(val_idx), "min", val_idx.min(), "max", val_idx.max(), "unique", len(np.unique(val_idx)))
    # val set distribution check
    vdepth = states["depth"][val_idx].astype(np.float32)
    vnt = states["n_targets"][val_idx]
    vscore = states["score"][val_idx]
    print("val stats: mean_depth %.1f  mate_frac %.3f  single_target_frac %.3f  mean|score| %.0f" % (
        vdepth.mean(), (np.abs(vscore) >= S.MATE_BASE).mean(), (vnt == 1).mean(), np.abs(vscore).mean()))
    print("all stats: mean_depth %.1f  mate_frac %.3f  single_target_frac %.3f  mean|score| %.0f" % (
        states["depth"].astype(np.float32).mean(), (np.abs(states["score"]) >= S.MATE_BASE).mean(),
        (states["n_targets"] == 1).mean(), np.abs(states["score"]).mean()))

    shas = {"states.bin": sha256(PACK / "states.bin"), "legal.bin": sha256(PACK / "legal.bin")}
    (PACK / "splits" / "README.md").write_text(
        "# proto_v1 splits\n\n"
        f"records: {n}\ntrain: {res.train_records}\nvalidation: {res.validation_records}\nseed: {res.seed}\n\n"
        "`train.jsonl` / `validation.jsonl` contain one `{\"i\": idx}` line per record; `i` indexes rows of\n"
        "`../states.bin` (STATE_DTYPE, 112 B) and `../legal.bin` (64 x uint64, 512 B).\n\n"
        f"- states.bin sha256: `{shas['states.bin']}`\n- legal.bin  sha256: `{shas['legal.bin']}`\n\n"
        "Only `train.jsonl` indices may be used for optimization; `validation.jsonl` is evaluation-only.\n",
        encoding="utf-8",
    )
    (PACK / "splits" / "shas.json").write_text(json.dumps(shas, indent=2), encoding="utf-8")
    print(json.dumps(shas, indent=2))


if __name__ == "__main__":
    main()
