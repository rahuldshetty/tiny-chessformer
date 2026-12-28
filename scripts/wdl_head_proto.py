"""Phase 1 prototype: refit a 3-class WDL value head on frozen gab_stage3 features.

Train rows come from proto_v2:train (cached), eval rows from proto_v1:validation (cached,
frozen guard). Compares the shipped HL-Gauss head's expected value against the WDL head's
expected value (p_win - p_loss) on the same rows: soft WDL CE, expected-score MSE, sign
agreement, draw calibration.

Example:
  python scripts/wdl_head_proto.py --train results/phase1/train_feats.npz ^
      --val results/phase1/val_feats.npz --out results/phase1/wdl_head_proto.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from auto_distil_kit.progress import TrainingReporter  # noqa: E402

from chess_model.model import HLGaussTarget, RMSNorm, WDLTarget  # noqa: E402


class WDLHead(nn.Module):
    """Same shape as the shipped value head (norm -> 256 -> GELU) with a 3-way output."""

    def __init__(self, d: int = 256, hidden: int = 256):
        super().__init__()
        self.norm = RMSNorm(d)
        self.hidden = nn.Linear(d, hidden)
        self.out = nn.Linear(hidden, 3)

    def forward(self, x):
        return self.out(F.gelu(self.hidden(self.norm(x))))


def load_feats(path: str, device: str) -> dict:
    z = np.load(path)
    return {
        "pooled": torch.from_numpy(z["pooled"]).to(device).float(),
        "exp_old": torch.from_numpy(z["exp_old"]).to(device).float(),
        "score": torch.from_numpy(z["score"]).to(device).long(),
        "stm": torch.from_numpy(z["stm"]).to(device).long(),
        "flags": torch.from_numpy(z["flags"]).to(device).long(),
    }


def build_targets(f: dict, hlg: HLGaussTarget, wdl: WDLTarget) -> dict:
    probs = wdl.probs(f["score"], f["stm"], f["flags"])
    v = hlg.value_from_score(f["score"], f["stm"], f["flags"])
    w = (f["flags"] & 1).float()
    return {**f, "probs": probs, "v": v, "w": w}


@torch.no_grad()
def metrics_from_exp(exp: torch.Tensor, t: dict, wdl: WDLTarget, scale: float = 350.0) -> dict:
    """Score an expected-value vector by turning it into a WDL distribution."""
    w = t["w"]
    e = exp.clamp(-0.999, 0.999)
    s_hat = torch.atanh(e) * scale
    # rebuild a WDL distribution from the scalar using the same draw model
    d = (wdl.draw0 * torch.exp(-(s_hat / wdl.sigma_d) ** 2)).clamp(0, 1)
    lim = (1 - d).clamp_min(0)
    e2 = e.clamp(-lim, lim)
    p = torch.stack([(1 - d - e2) / 2, d, (1 - d + e2) / 2], -1).clamp_min(0)
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-9)
    ce = -(t["probs"] * torch.log(p.clamp_min(1e-9))).sum(-1)
    ce_m = (ce * w).sum() / w.sum().clamp_min(1.0)
    mse = (((e - t["v"]) ** 2) * w).sum() / w.sum().clamp_min(1.0)
    sign = ((((e > 0) == (t["v"] > 0)).float() * w).sum() / w.sum().clamp_min(1.0)).item()
    mae_draw = (torch.abs(d - t["probs"][:, 1]) * w).sum() / w.sum().clamp_min(1.0)
    return {"wdl_ce": float(ce_m), "exp_mse": float(mse), "sign_acc": sign, "draw_mae": float(mae_draw)}


@torch.no_grad()
def eval_head(head: WDLHead, t: dict, wdl: WDLTarget) -> dict:
    logits = head(t["pooled"])
    probs = torch.softmax(logits, -1)
    exp = probs[:, 2] - probs[:, 0]
    w = t["w"]
    ce = -(t["probs"] * F.log_softmax(logits, -1)).sum(-1)
    ce_m = (ce * w).sum() / w.sum().clamp_min(1.0)
    mse = (((exp - t["v"]) ** 2) * w).sum() / w.sum().clamp_min(1.0)
    sign = (((exp > 0) == (t["v"] > 0)).float() * w).sum() / w.sum().clamp_min(1.0)
    hard = t["probs"].argmax(-1)
    acc = ((logits.argmax(-1) == hard).float() * w).sum() / w.sum().clamp_min(1.0)
    draw_mae = (torch.abs(probs[:, 1] - t["probs"][:, 1]) * w).sum() / w.sum().clamp_min(1.0)
    # calibration by |target value| bucket: mean predicted vs mean target expected score
    buckets = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 0.85), (0.85, 1.01)]
    cal = []
    for lo, hi in buckets:
        m = (t["v"].abs() >= lo) & (t["v"].abs() < hi) & (w > 0)
        if m.any():
            cal.append({"lo": lo, "hi": hi, "n": int(m.sum()),
                        "pred_exp": float(exp[m].mean()), "tgt_exp": float(t["v"][m].mean()),
                        "pred_draw": float(probs[m, 1].mean()), "tgt_draw": float(t["probs"][m, 1].mean())})
    return {
        "wdl_ce": float(ce_m), "exp_mse": float(mse), "sign_acc": float(sign),
        "wdl_hard_acc": float(acc), "draw_mae": float(draw_mae), "calibration": cal,
        # also report the raw softmax CE so it is comparable to the scalar-mapped baseline
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="results/phase1/train_feats.npz")
    p.add_argument("--val", default="results/phase1/val_feats.npz")
    p.add_argument("--ckpt", default="checkpoints/gab_stage3/model.pt", help="warm-start value head weights")
    p.add_argument("--out", default="results/phase1/wdl_head_proto.json")
    p.add_argument("--head-out", default="results/phase1/wdl_head_proto.pt")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--fresh", action="store_true", help="do not warm-start from the shipped value head")
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = build_targets(load_feats(str(ROOT / args.train), device), HLGaussTarget(), WDLTarget())
    va = build_targets(load_feats(str(ROOT / args.val), device), HLGaussTarget(), WDLTarget())
    wdl = WDLTarget()
    print(f"[data] train={tr['pooled'].shape[0]} val={va['pooled'].shape[0]} masked_frac_val="
          f"{float((va['w'] == 0).float().mean()):.4f}", flush=True)

    baseline = metrics_from_exp(va["exp_old"], va, wdl)
    # sanity: shipped expected value against the scalar target
    print(f"[baseline] shipped HL-Gauss head: {json.dumps(baseline)}", flush=True)

    head = WDLHead(tr["pooled"].shape[1], args.hidden).to(device)
    if not args.fresh:
        ck = torch.load(str(ROOT / args.ckpt), map_location="cpu", weights_only=False)
        sd = ck.get("ema") or ck["model"]
        with torch.no_grad():
            head.norm.weight.copy_(sd["value_norm.weight"].float())
            head.hidden.weight.copy_(sd["value_hidden.weight"].float())
            head.hidden.bias.copy_(sd["value_hidden.bias"].float())
            # WDL output init: log class priors of the target distribution
            priors = tr["probs"][tr["w"] > 0].mean(0).clamp_min(1e-4)
            head.out.weight.zero_()
            head.out.bias.copy_(priors.log())
        print(f"[init] warm-started norm+hidden from {args.ckpt}, priors={priors.tolist()}", flush=True)

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    n = tr["pooled"].shape[0]
    steps_total = max(1, n // args.batch) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_total)
    reporter = TrainingReporter(phase="train", title="WDL head prototype", epochs=args.epochs, steps=steps_total)

    best = None
    best_state = None
    wait = 0
    step = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n, device=device)
        for start in range(0, n - args.batch + 1, args.batch):
            idx = perm[start:start + args.batch]
            logits = head(tr["pooled"][idx])
            ce_row = -(tr["probs"][idx] * F.log_softmax(logits, -1)).sum(-1)
            w = tr["w"][idx]
            loss = (ce_row * w).sum() / w.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 25 == 0:
                reporter.update(step=step, epoch=epoch, metrics={"loss": float(loss), "lr": sched.get_last_lr()[0]})
        vm = eval_head(head, va, wdl)
        reporter.record_epoch({"val_wdl_ce": vm["wdl_ce"], "val_exp_mse": vm["exp_mse"], "val_sign_acc": vm["sign_acc"]},
                              epoch=epoch, message="val")
        print(f"[epoch {epoch}] train_ce={float(loss):.4f} val_wdl_ce={vm['wdl_ce']:.4f} "
              f"val_exp_mse={vm['exp_mse']:.5f} sign={vm['sign_acc']:.4f} {time.time()-t0:.0f}s", flush=True)
        if best is None or vm["wdl_ce"] < best["wdl_ce"]:
            best = vm
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                print(f"[stop] early stop at epoch {epoch}", flush=True)
                break

    gate = bool(best["wdl_ce"] < baseline["wdl_ce"] and best["exp_mse"] <= baseline["exp_mse"] * 1.02)
    result = {
        "ckpt": args.ckpt, "n_train": int(n), "n_val": int(va["pooled"].shape[0]),
        "warm_start": (not args.fresh), "hidden": args.hidden, "lr": args.lr, "epochs_run": epoch,
        "best_epoch_val": best, "baseline_shipped_head": baseline,
        "gate_pass": gate,
        "gate_rule": "wdl_ce new < wdl_ce shipped-mapped AND exp_mse new <= 1.02 * shipped",
        "seconds": round(time.time() - t0, 1),
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    torch.save({"state_dict": best_state, "hidden": args.hidden, "d": int(tr["pooled"].shape[1])},
               str(ROOT / args.head_out))
    print(f"[done] best={json.dumps({k: v for k, v in best.items() if k != 'calibration'})}", flush=True)
    print(f"[gate] pass={gate} ({result['gate_rule']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
