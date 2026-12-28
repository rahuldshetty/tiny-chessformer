"""Stage 2 eval suite: move agreement + value calibration on the held-out validation split.

Usage:
  python scripts/eval_suite.py --ckpt checkpoints/gab_smoke/model.pt --out results/stage2/eval_gab_smoke.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_model.features import PackedShard, move  # noqa: E402
from chess_model.model import (  # noqa: E402
    HLGaussTarget,
    MiniChessformerGAB,
    ModelConfig,
    legal_mask_full,
    move_logits_full,
)

NEG_INF = -1e9


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default="datasets/packed/proto_v1")
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--out", required=True)
    return p


@torch.no_grad()
def run(args) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (not args.no_bf16) and device == "cuda"

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig.from_json(ck["config"])
    model = MiniChessformerGAB(cfg).to(device)
    sd = ck.get("ema") or ck["model"]
    model.load_state_dict(sd, strict=False)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    shard = PackedShard(str(ROOT / args.data))
    idx = shard.split("validation")
    if len(idx) > args.limit:
        idx = idx[: args.limit]

    hlg = HLGaussTarget(bins=cfg.value_bins, device=device)

    policy_ce_sum = 0.0
    top1_sum = 0
    top3_sum = 0
    n = 0
    exp_all, tgt_all = [], []
    legal_ok = 0
    bins = 10
    edges = np.linspace(-1.0, 1.0, bins + 1)
    cal_pred = np.zeros(bins)
    cal_true = np.zeros(bins)
    cal_cnt = np.zeros(bins)

    t0 = time.time()
    src = "hlgauss"
    for start in range(0, len(idx), args.batch):
        b = move(shard.batch(idx[start:start + args.batch]), device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(**{k: b[k] for k in ("piece", "ep", "stm", "castling", "halfmove", "rep", "slots")})
        plane, promo, vlogits = out["plane"].float(), out["promo"].float(), out["value_logits"].float()
        mask = legal_mask_full(b["legal"], b["piece"])
        logits = move_logits_full(plane, promo).float().masked_fill(~mask, NEG_INF)

        # policy CE + top-k agreement against dataset best move (Stockfish MultiPV top line)
        logp = F.log_softmax(logits, dim=-1)
        nt = b["n_tgt"]
        ar = torch.arange(b["tgt_move"].shape[1], device=device)[None, :]
        valid = (ar < nt[:, None]).float()
        nll = -logp.gather(-1, b["tgt_move"]).squeeze(-1) if b["tgt_move"].ndim == 2 else None
        if b["tgt_move"].ndim == 2:
            nll = -(logp.gather(-1, b["tgt_move"]) * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        else:
            nll = -logp.gather(-1, b["tgt_move"].unsqueeze(-1)).squeeze(-1)
        policy_ce_sum += float(nll.sum())
        best = b["tgt_move"][:, 0]
        top3 = torch.topk(logits, 3, dim=-1).indices
        top1_sum += int((top3[:, 0] == best).sum())
        top3_sum += int((top3 == best[:, None]).any(-1).sum())
        legal_ok += int(mask.gather(-1, best[:, None]).squeeze(-1).sum())

        # value
        v_tgt = hlg.value_from_score(b["score"], b["stm"], b["flags"])
        vmask = ((b["flags"] & 1) > 0)
        if out.get("wdl_logits") is not None:
            qw = torch.softmax(out["wdl_logits"].float(), dim=-1)
            exp = qw[..., 2] - qw[..., 0]
            src = "wdl"
        else:
            q = torch.softmax(vlogits, dim=-1)
            exp = (q * hlg.centers[None, :]).sum(-1)
            src = "hlgauss"
        exp_all.append(exp[vmask].cpu().numpy())
        tgt_all.append(v_tgt[vmask].cpu().numpy())
        bs = b["piece"].shape[0]
        n += bs

    exp = np.concatenate(exp_all) if exp_all else np.zeros(0)
    tgt = np.concatenate(tgt_all) if tgt_all else np.zeros(0)
    if len(exp):
        bi = np.clip(np.digitize(exp, edges[1:-1]), 0, bins - 1)
        for k in range(bins):
            m = bi == k
            cal_cnt[k] = m.sum()
            if m.any():
                cal_pred[k] = exp[m].mean()
                cal_true[k] = tgt[m].mean()

    res = {
        "checkpoint": args.ckpt,
        "params": n_params,
        "n_eval": int(n),
        "split": "validation (held out, never trained on)",
        "protocol": "policy-greedy argmax over legal move space (5x4096) vs Stockfish MultiPV top line in proto_v1; value = 128-bin HL-Gauss expectation vs tanh(score/350) target",
        "policy_ce": policy_ce_sum / max(n, 1),
        "top1_move_agreement_vs_sf": top1_sum / max(n, 1),
        "top3_move_agreement_vs_sf": top3_sum / max(n, 1),
        "legal_target_rate": legal_ok / max(n, 1),
        "value": {
            "n_value_rows": int(len(exp)),
            "mse": float(((exp - tgt) ** 2).mean()) if len(exp) else None,
            "mae": float(np.abs(exp - tgt).mean()) if len(exp) else None,
            "pearson_r": float(np.corrcoef(exp, tgt)[0, 1]) if len(exp) > 2 else None,
            "sign_agreement": float((np.sign(exp) == np.sign(tgt)).mean()) if len(exp) else None,
            "calibration": [
                {
                    "bin": k,
                    "count": int(cal_cnt[k]),
                    "pred_mean": float(cal_pred[k]),
                    "target_mean": float(cal_true[k]),
                }
                for k in range(bins)
            ],
        },
        "seconds": round(time.time() - t0, 1),
    }
    return res


def main() -> int:
    args = build_parser().parse_args()
    res = run(args)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "value"}, indent=2))
    print(json.dumps({k: v for k, v in res["value"].items() if k != "calibration"}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
