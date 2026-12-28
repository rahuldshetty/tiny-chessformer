"""Export the current best MiniChessformer-GAB checkpoint (gab_stage3) to ONNX
for the in-browser Game Demo canvas, and emit the JS feature metadata
(Zobrist tables, value-bin centers, parity test cases).

Outputs (default):
  exports/browser/chess_model.onnx        (fp32)
  exports/browser/chess_model_int8.onnx   (dynamic int8, if it validates)
  exports/browser/meta.json               (config, zobrist, centers, test cases)
  results/browser/export_report.json      (parity + latency report)

Usage:
  python scripts/export_browser_model.py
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_data import schema as S  # noqa: E402
from chess_model.features import PackedShard, _Z_CAS, _Z_PIECE, _Z_STM  # noqa: E402
from chess_model.inference import encode_board  # noqa: E402
from chess_model.model import MiniChessformerGAB, ModelConfig  # noqa: E402

CKPT = ROOT / "checkpoints" / "gab_stage3" / "model.pt"
OUT_DIR = ROOT / "exports" / "browser"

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


def _rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


class ExportWrapper(nn.Module):
    """Clean, functional re-implementation of the eval trunk (no jitter branch)."""

    def __init__(self, m: MiniChessformerGAB):
        super().__init__()
        self.m = m
        self.cfg = m.cfg
        self.register_buffer(
            "norm_table", F.normalize(m.memory.table.detach().float(), dim=-1), persistent=False
        )
        edges = torch.linspace(-1.0, 1.0, m.cfg.value_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("centers", centers, persistent=False)

    def _gab_encode(self, h):
        g = self.m.gab
        z = F.gelu(g.down(h)).flatten(1)
        z = g.ln(g.mix(z))
        return F.gelu(z)

    def _gab_bias(self, z, layer):
        g = self.m.gab
        cfg = self.cfg
        c = (z @ g.coeff[layer]).view(-1, cfg.n_heads, cfg.gab_rank)
        b = torch.matmul(c, g.bank)  # (B, h, 4096) == einsum("bhr,rk->bhk")
        return b.view(-1, cfg.n_heads, cfg.n_sq, cfg.n_sq)

    def _block(self, h, i, bias):
        cfg = self.cfg
        blk = self.m.blocks[i]
        B, T, D = h.shape
        H, dh = cfg.n_heads, cfg.d // cfg.n_heads
        hn = _rms(h, blk.norm1.weight)
        qkv = F.linear(hn, blk.attn.qkv.weight)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, H, dh).transpose(1, 2)
        k = k.view(B, T, H, dh).transpose(1, 2)
        v = v.view(B, T, H, dh).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-1, -2)) * (dh ** -0.5)
        pad = T - cfg.n_sq
        att = att + F.pad(bias, (0, pad, 0, pad)) if pad > 0 else att + bias
        att = torch.softmax(att, dim=-1)
        out = torch.matmul(att, v).transpose(1, 2).reshape(B, T, D)
        h = h + F.linear(out, blk.attn.o.weight)
        hn = _rms(h, blk.norm2.weight)
        a, b = F.linear(hn, blk.mlp.w12.weight).chunk(2, dim=-1)
        h = h + F.linear(F.silu(a) * b, blk.mlp.w3.weight)
        return h

    def forward(self, piece, ep, stm, castling, halfmove, rep, slots):
        m, cfg = self.m, self.cfg
        x = m.piece_emb(piece) + m.square_emb.unsqueeze(0) + m.ep_emb(ep.long())
        cond = torch.stack(
            [m.stm_emb(stm), m.cas_emb(castling), m.hm_emb(halfmove), m.rep_emb(rep)], dim=1
        )
        h = torch.cat([x, cond], dim=1)  # (B, 68, d)
        z = self._gab_encode(h)
        for i in m.order:
            if i in cfg.mem_layers:
                n0 = F.embedding(slots[:, 0], self.norm_table[0])
                n1 = F.embedding(slots[:, 1], self.norm_table[1])
                mem = torch.stack([n0, n1], dim=1)  # (B, 2, 96)
                g = torch.sigmoid(F.linear(h.mean(dim=1), m.memory.gate[str(i)].weight,
                                           m.memory.gate[str(i)].bias))
                pj = m.memory.proj[str(i)]
                h = h + g.unsqueeze(1) * F.linear(mem.flatten(1), pj.weight, pj.bias).unsqueeze(1)
            warm = h
            bias = self._gab_bias(z, i) if m.gab is not None else m.abs_bias[i].unsqueeze(0)
            h = self._block(warm, i, bias)
        h = _rms(h, m.norm_f.weight)
        xsq = h[:, : cfg.n_sq]
        q = F.linear(xsq, m.pq.weight)
        k = F.linear(xsq, m.pk.weight)
        plane = torch.matmul(q, k.transpose(1, 2)) * (cfg.policy_dim ** -0.5)
        promo = F.linear(xsq, m.promo.weight)
        pooled = h.mean(dim=1)
        zv = F.gelu(F.linear(_rms(pooled, m.value_norm.weight), m.value_hidden.weight,
                             m.value_hidden.bias))
        vlogits = F.linear(zv, m.value_out.weight, m.value_out.bias)
        value = torch.matmul(torch.softmax(vlogits, dim=-1), self.centers)
        return plane, promo, value, vlogits


def make_batch(boards):
    feats = [encode_board(b) for b in boards]
    return {k: torch.cat([f[k] for f in feats], 0) for k in feats[0]}


def to_np(feed):
    return {k: v.numpy() for k, v in feed.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--skip-quant", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results" / "browser"
    res_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_json(ck["config"])
    model = MiniChessformerGAB(cfg)
    state = ck.get("ema") or ck["model"]
    model.load_state_dict(state, strict=True)
    model.eval()
    wrapper = ExportWrapper(model).eval()

    # ---------------------------------------------------------- validation rows
    shard = PackedShard(str(ROOT / "datasets" / "packed" / "proto_v1"))
    val_idx = shard.split("validation")[: args.rows]
    boards = [rec_to_board(shard.states[int(i)]) for i in val_idx]
    batch = make_batch(boards)
    with torch.no_grad():
        pt_out = wrapper(**batch)
    print(f"rows={len(boards)} plane={tuple(pt_out[0].shape)}")

    # ---------------------------------------------------------------- export
    onnx_path = out_dir / "chess_model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            tuple(batch.values()),
            str(onnx_path),
            input_names=["piece", "ep", "stm", "castling", "halfmove", "rep", "slots"],
            output_names=["plane", "promo", "value", "value_logits"],
            dynamic_axes={k: {0: "batch"} for k in
                          ["piece", "ep", "stm", "castling", "halfmove", "rep", "slots",
                           "plane", "promo", "value", "value_logits"]},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    print("exported", onnx_path, f"{onnx_path.stat().st_size/1e6:.1f} MB")

    import onnxruntime as ort

    def make_sess(path, threads):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def run_sess(sess, feed):
        names = [i.name for i in sess.get_inputs()]
        return sess.run(None, {n: feed[n] for n in names})

    fp32 = make_sess(onnx_path, 0)
    onnx_out = run_sess(fp32, to_np(batch))

    def summarize(o):
        pl_pt, pr_pt, v_pt = pt_out[0].numpy(), pt_out[1].numpy(), pt_out[2].numpy()
        pl_o, pr_o, v_o = o[0], o[1], o[2]
        return {
            "plane_max_abs": float(np.abs(pl_pt - pl_o).max()),
            "plane_mean_abs": float(np.abs(pl_pt - pl_o).mean()),
            "promo_max_abs": float(np.abs(pr_pt - pr_o).max()),
            "value_max_abs": float(np.abs(v_pt - v_o).max()),
            "value_mean_abs": float(np.abs(v_pt - v_o).mean()),
        }

    report = {"ckpt": str(Path(args.ckpt).relative_to(ROOT)), "rows": len(boards),
              "onnx_mb": round(onnx_path.stat().st_size / 1e6, 2), "fp32": summarize(onnx_out)}

    # -------------------------------------------------------- latency probes
    one = make_batch([boards[0]])
    eight = make_batch(boards[:8])
    feed1, feed8 = to_np(one), to_np(eight)

    def bench(sess, feed, n=8):
        for _ in range(2):
            run_sess(sess, feed)
        t0 = time.perf_counter()
        for _ in range(n):
            run_sess(sess, feed)
        return (time.perf_counter() - t0) / n

    s1 = make_sess(onnx_path, 1)
    latency = {
        "fp32_b1_threads1_ms": round(bench(s1, feed1) * 1000, 1),
        "fp32_b8_threads1_ms": round(bench(s1, feed8, 4) * 1000, 1),
        "fp32_b1_threads0_ms": round(bench(fp32, feed1) * 1000, 1),
    }
    print("latency", latency)
    report["latency"] = latency

    # ------------------------------------------------------ dynamic int8 option
    final_path, final_kind = onnx_path, "fp32"
    if not args.skip_quant:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            q_path = out_dir / "chess_model_int8.onnx"
            quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QUInt8)
            qs = make_sess(q_path, 1)
            q_out = run_sess(qs, to_np(batch))
            qsum = summarize(q_out)
            # top-1 agreement over policy plane on the validation rows
            pl_pt = pt_out[0].numpy().reshape(len(boards), -1)
            pl_q = q_out[0].reshape(len(boards), -1)
            agree = float((pl_pt.argmax(1) == pl_q.argmax(1)).mean())
            qlat = {"int8_b1_threads1_ms": round(bench(qs, feed1) * 1000, 1),
                    "int8_b8_threads1_ms": round(bench(qs, feed8, 4) * 1000, 1)}
            report["int8"] = {**qsum, "top1_agree_plane": agree,
                              "onnx_mb": round(q_path.stat().st_size / 1e6, 2), **qlat}
            print("int8", report["int8"])
            if (qsum["value_mean_abs"] < 0.01 and qsum["plane_mean_abs"] < 0.05
                    and agree > 0.97 and qlat["int8_b1_threads1_ms"] < latency["fp32_b1_threads1_ms"]):
                final_path, final_kind = q_path, "int8"
        except Exception as e:  # quantization is optional
            report["int8_error"] = repr(e)
            print("int8 quantization skipped:", e)
    report["final"] = {"file": final_path.name, "kind": final_kind,
                       "mb": round(final_path.stat().st_size / 1e6, 2)}

    # ------------------------------------------------- browser parity test rows
    test_rows = []
    sess_final = make_sess(final_path, 0)
    # pick 6 diverse rows spread over the validation slice
    picks = [0, len(boards) // 5, 2 * len(boards) // 5, 3 * len(boards) // 5,
             4 * len(boards) // 5, len(boards) - 1]
    sub_boards = [boards[i] for i in picks]
    sub_feed = make_batch(sub_boards)
    sub_out = run_sess(sess_final, to_np(sub_feed))
    for j, b in enumerate(sub_boards):
        plane, promo, value = sub_out[0][j], sub_out[1][j], float(sub_out[2][j])
        moves = list(b.legal_moves)
        logits = []
        for mv in moves:
            c = S.move_to_code(mv)
            pr, rem = divmod(c, 4096)
            frm, to = divmod(rem, 64)
            logits.append(float(plane[frm, to]) + (float(promo[frm, pr - 1]) if pr else 0.0))
        best = moves[int(np.argmax(logits))]
        test_rows.append({
            "fen": b.fen(),
            "best_uci": best.uci(),
            "best_san": b.san(best),
            "value": value,
            "n_legal": len(moves),
            "top_logit": float(max(logits)),
        })
    # start position too
    b0 = chess.Board()
    f0 = make_batch([b0])
    o0 = run_sess(sess_final, to_np(f0))
    moves0 = list(b0.legal_moves)
    plane0, promo0 = o0[0][0], o0[1][0]
    lg0 = []
    for mv in moves0:
        c = S.move_to_code(mv)
        pr, rem = divmod(c, 4096)
        frm, to = divmod(rem, 64)
        lg0.append(float(plane0[frm, to]) + (float(promo0[frm, pr - 1]) if pr else 0.0))
    test_rows.insert(0, {"fen": b0.fen(), "best_uci": moves0[int(np.argmax(lg0))].uci(),
                         "best_san": b0.san(moves0[int(np.argmax(lg0))]),
                         "value": float(o0[2][0]), "n_legal": len(moves0),
                         "top_logit": float(max(lg0))})

    def hex_list(arr):
        return [str(int(x)) for x in np.asarray(arr).reshape(-1)]

    meta = {
        "model": "MiniChessformer-GAB (gab_stage3, EMA weights)",
        "checkpoint": "checkpoints/gab_stage3/model.pt",
        "onnx": final_path.name,
        "kind": final_kind,
        "config": cfg.to_json(),
        "zobrist": {
            "piece": np.stack([_Z_PIECE[0].reshape(-1), _Z_PIECE[1].reshape(-1)]).astype(str).tolist(),
            "stm": _Z_STM.astype(str).tolist(),
            "cas": _Z_CAS.astype(str).tolist(),
        },
        "zobrist_shape": {"piece": [2, 13, 64], "stm": [2, 2], "cas": [2, 16]},
        "value_centers": [float(x) for x in
                          (0.5 * ((np.linspace(-1, 1, cfg.value_bins + 1))[:-1]
                                  + (np.linspace(-1, 1, cfg.value_bins + 1))[1:]))],
        "parity_cases": test_rows,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (res_dir / "export_report.json").write_text(
        json.dumps({**report, "parity_cases": test_rows}, indent=2), encoding="utf-8"
    )
    print("final model:", final_path.name, final_kind)
    for r in test_rows[:3]:
        print(r)
    print("report ->", res_dir / "export_report.json")


if __name__ == "__main__":
    main()
