"""Diagnostic: does MCTS improve move choice and value on held-out rows?

For N rows of a held-out split compares:
  * policy argmax top-1 (dataset best move)
  * MCTS top-1 at sims=32 / sims=200 (batched), and how often MCTS agrees with argmax
  * value head calibration: predicted scalar value vs the dataset's target value
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_data import schema as S  # noqa: E402
from chess_model.features import PackedShard  # noqa: E402
from chess_model.inference import ModelPlayer  # noqa: E402
from chess_model.model import HLGaussTarget  # noqa: E402

PT = [None, chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def rec_to_board(rec) -> chess.Board:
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
    b.halfmove_clock = 0
    b.fullmove_number = 1
    return b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/gab_stage3/model.pt")
    ap.add_argument("--data", default="datasets/packed/proto_v1")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--out", default="results/arena/mcts_diag.json")
    args = ap.parse_args()

    shard = PackedShard(str(ROOT / args.data))
    idx = shard.split(args.split)[: args.rows]
    player = ModelPlayer.from_checkpoint(str(ROOT / args.ckpt))
    hlg = HLGaussTarget(bins=player.cfg.value_bins, device="cpu")

    b = shard.batch(idx)
    boards = [rec_to_board(shard.states[i]) for i in idx]
    best_codes = b["tgt_move"][:, 0].numpy()
    _, _, vals = player.evaluate_boards(boards)          # predicted scalar value

    # policy argmax
    argmax_ok, argmax_uci = 0, []
    for j, bd in enumerate(boards):
        _, logits, _ = player.move_logits(bd)
        cs = np.array([S.move_to_code(mv) for mv in bd.legal_moves])
        mv = int(cs[int(np.argmax(logits))])
        argmax_uci.append(mv)
        argmax_ok += int(mv == int(best_codes[j]))

    # target value (value_from_score returns the scalar target v in [-1, 1])
    vt_scalar = hlg.value_from_score(b["score"], b["stm"], b["flags"]).numpy()
    vm = (b["flags"] & 1).numpy().astype(bool)

    out = {"ckpt": args.ckpt, "rows": int(len(idx)),
           "policy_top1": argmax_ok / len(idx),
           "value_mae_all": float(np.abs(vals - vt_scalar).mean()),
           "value_mae_masked": float(np.abs(vals - vt_scalar)[vm].mean()) if vm.any() else None,
           "value_sign_agree_masked": float((np.sign(vals) == np.sign(vt_scalar))[vm].mean()) if vm.any() else None,
           "value_pred_mean": float(vals.mean()), "value_tgt_mean": float(vt_scalar.mean())}

    for sims, batch in ((32, 32), (200, 64)):
        ok, agree, ms = 0, 0, []
        for j, bd in enumerate(boards):
            mv = S.move_to_code(player.select_move_mcts(bd, sims=sims, batch=batch))
            ok += int(mv == int(best_codes[j]))
            agree += int(mv == argmax_uci[j])
            ms.append(mv)
        out[f"mcts{sims}_top1"] = ok / len(idx)
        out[f"mcts{sims}_agree_argmax"] = agree / len(idx)
        print(f"sims={sims}: top1={ok/len(idx):.3f} agree_argmax={agree/len(idx):.3f}", flush=True)

    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
