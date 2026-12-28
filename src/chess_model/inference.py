"""Single-position inference wrapper for the arena (policy-greedy/sample + PUCT MCTS)."""
from __future__ import annotations

import math

import chess
import numpy as np
import torch
import torch.nn.functional as F

from chess_data import schema as S
from .features import HALF_MOVE_UNKNOWN, REP_UNKNOWN, zobrist_slots
from .model import MiniChessformerGAB, ModelConfig


def encode_board(board: chess.Board) -> dict:
    pieces = np.zeros(64, dtype=np.uint8)
    for sq, pc in board.piece_map().items():
        pieces[sq] = S.PIECE_CODES[(pc.piece_type, pc.color)]
    stm = 0 if board.turn == chess.WHITE else 1
    cas = 0
    if board.has_kingside_castling_rights(chess.WHITE):
        cas |= 1
    if board.has_queenside_castling_rights(chess.WHITE):
        cas |= 2
    if board.has_kingside_castling_rights(chess.BLACK):
        cas |= 4
    if board.has_queenside_castling_rights(chess.BLACK):
        cas |= 8
    ep = board.ep_square if board.ep_square is not None else S.UNKNOWN
    ep_flag = np.zeros(64, dtype=np.float32)
    if ep != S.UNKNOWN:
        ep_flag[ep] = 1.0
    hm = min(board.halfmove_clock // 10, 7)
    rep = 0
    slots = zobrist_slots(pieces[None, :], np.array([stm]), np.array([cas]))[0]
    return {
        "piece": torch.from_numpy(pieces.astype(np.int64))[None],
        "ep": torch.from_numpy(ep_flag)[None],
        "stm": torch.tensor([stm]),
        "castling": torch.tensor([cas]),
        "halfmove": torch.tensor([hm]),
        "rep": torch.tensor([rep]),
        "slots": torch.from_numpy(slots)[None],
    }


class _Node:
    __slots__ = ("moves", "P", "N", "W", "children", "expanded", "V")

    def __init__(self):
        self.expanded = False
        self.V = 0.0


class ModelPlayer:
    def __init__(self, model: MiniChessformerGAB, cfg: ModelConfig, device: str = "cuda"):
        self.model = model.eval().to(device)
        self.cfg = cfg
        self.device = device
        edges = torch.linspace(-1.0, 1.0, cfg.value_bins + 1)
        self._centers = (0.5 * (edges[:-1] + edges[1:])).to(device)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device: str | None = None) -> "ModelPlayer":
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ModelConfig.from_json(ck["config"])
        model = MiniChessformerGAB(cfg)
        state = ck.get("ema") or ck["model"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad = [k for k in missing if not k.startswith("wdl_out.")]
        if bad:
            raise RuntimeError(f"checkpoint {ckpt_path} missing weights: {bad[:8]}")
        return cls(model, cfg, device)

    @torch.no_grad()
    def evaluate(self, board: chess.Board):
        b = encode_board(board)
        b = {k: v.to(self.device) for k, v in b.items()}
        with torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16, enabled=self.device != "cpu"):
            out = self.model(**b)
        plane = out["plane"][0].float().cpu().numpy()
        promo = out["promo"][0].float().cpu().numpy()
        if out.get("wdl_logits") is not None:
            q = torch.softmax(out["wdl_logits"][0].float(), -1)
            value = float(q[2] - q[0])
        else:
            probs = torch.softmax(out["value_logits"][0].float(), -1)
            value = float((probs * self._centers).sum())
        return plane, promo, value

    def move_logits(self, board: chess.Board):
        plane, promo, value = self.evaluate(board)
        codes, logits = [], []
        for mv in board.legal_moves:
            c = S.move_to_code(mv)
            pr, rem = divmod(c, 4096)
            frm, to = divmod(rem, 64)
            lg = float(plane[frm, to]) + (float(promo[frm, pr - 1]) if pr else 0.0)
            codes.append(c)
            logits.append(lg)
        return np.asarray(codes), np.asarray(logits), value

    def select_move(self, board: chess.Board, temperature: float = 0.0, rng=None) -> chess.Move:
        codes, logits, _ = self.move_logits(board)
        if temperature <= 1e-6:
            return S.code_to_move(int(codes[int(np.argmax(logits))]))
        z = (logits - logits.max()) / temperature
        p = np.exp(z)
        p /= p.sum()
        rng = rng or np.random.default_rng()
        return S.code_to_move(int(codes[int(rng.choice(len(codes), p=p))]))

    # ------------------------------------------------------------------ batched MCTS
    def _legal_probs(self, board: chess.Board, plane, promo):
        codes, logits = [], []
        for mv in board.legal_moves:
            c = S.move_to_code(mv)
            pr, rem = divmod(c, 4096)
            frm, to = divmod(rem, 64)
            lg = float(plane[frm, to]) + (float(promo[frm, pr - 1]) if pr else 0.0)
            codes.append(c)
            logits.append(lg)
        codes = np.asarray(codes)
        logits = np.asarray(logits)
        z = logits - logits.max()
        p = np.exp(z)
        p /= p.sum()
        return codes, p

    def _expand_node(self, node: _Node, board: chess.Board, plane, promo, value: float):
        codes, p = self._legal_probs(board, plane, promo)
        node.moves = [S.code_to_move(int(c)) for c in codes]
        node.P = p
        node.N = np.zeros(len(codes), dtype=np.float32)
        node.W = np.zeros(len(codes), dtype=np.float32)
        node.children = [_Node() for _ in codes]
        node.V = float(value)
        node.expanded = True
        return float(value)

    @torch.no_grad()
    def evaluate_boards(self, boards):
        """One forward pass for a list of boards -> (plane[B,64,64], promo[B,64,4], value[B])."""
        feats = [encode_board(b) for b in boards]
        keys = list(feats[0].keys())
        batch = {k: torch.cat([f[k] for f in feats], 0).to(self.device) for k in keys}
        with torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16,
                            enabled=self.device != "cpu"):
            out = self.model(**batch)
        plane = out["plane"].float().cpu().numpy()
        promo = out["promo"].float().cpu().numpy()
        if out.get("wdl_logits") is not None:
            q = torch.softmax(out["wdl_logits"].float(), -1).cpu().numpy().astype(np.float64)
            return plane, promo, q[:, 2] - q[:, 0]
        probs = torch.softmax(out["value_logits"].float(), -1).cpu().numpy().astype(np.float64)
        centers = self._centers.float().cpu().numpy().astype(np.float64)
        return plane, promo, probs @ centers

    def select_move_mcts(self, board: chess.Board, sims: int = 64, batch: int = 8,
                         c_puct: float = 1.5, discount: float = 1.0, fpu: bool = True) -> chess.Move:
        """Leaf-parallel PUCT: `batch` leaves per network call, virtual loss, FPU from node value."""
        root = _Node()
        plane, promo, vals = self.evaluate_boards([board])
        self._expand_node(root, board, plane[0], promo[0], float(vals[0]))

        k_max = max(1, int(batch))
        remaining = int(sims)
        while remaining > 0:
            k = min(k_max, remaining)
            remaining -= k
            leaves = []
            for _ in range(k):
                node, b, path = root, board.copy(stack=False), []
                while node.expanded and not b.is_game_over(claim_draw=True):
                    total = float(node.N.sum())
                    q = np.where(node.N > 0, node.W / np.maximum(node.N, 1),
                                 (node.V if fpu else 0.0))
                    u = c_puct * node.P * math.sqrt(total + 1e-8) / (1.0 + node.N)
                    idx = int(np.argmax(q + u))
                    node.N[idx] += 1.0
                    node.W[idx] -= 1.0  # virtual loss
                    b.push(node.moves[idx])
                    path.append((node, idx))
                    node = node.children[idx]
                if b.is_game_over(claim_draw=True):
                    oc = b.outcome(claim_draw=True)
                    val = 0.0 if (oc is None or oc.winner is None) else (
                        1.0 if oc.winner == b.turn else -1.0)
                    leaves.append([path, node, b, val])
                else:
                    leaves.append([path, node, b, None])
            pend = [i for i, lf in enumerate(leaves) if lf[3] is None]
            if pend:
                plane, promo, vals = self.evaluate_boards([leaves[i][2] for i in pend])
                for j, i in enumerate(pend):
                    path, node, b, _ = leaves[i]
                    leaves[i][3] = self._expand_node(node, b, plane[j], promo[j], float(vals[j]))
            for path, node, b, val in leaves:
                for parent, idx in path:  # undo virtual loss
                    parent.N[idx] -= 1.0
                    parent.W[idx] += 1.0
                v = float(val)
                for parent, idx in reversed(path):
                    v = -v * discount
                    parent.N[idx] += 1.0
                    parent.W[idx] += v
        q = np.where(root.N > 0, root.W / np.maximum(root.N, 1), -9.0)
        best = int(np.lexsort((-q, -root.N))[0]) if root.N.sum() > 0 else int(np.argmax(root.P))
        return root.moves[best]

    def select_move_mcts_sequential(self, board: chess.Board, sims: int = 64,
                                    c_puct: float = 1.5) -> chess.Move:
        """Reference sequential PUCT (batch=1 path), kept for A/B comparison."""
        return self.select_move_mcts(board, sims=sims, batch=1, c_puct=c_puct, fpu=False)


# defensive: keep constants importable for callers patching halfmove/rep buckets
_ = (HALF_MOVE_UNKNOWN, REP_UNKNOWN)
