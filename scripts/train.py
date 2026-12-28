"""Train MiniChessformer-GAB on packed proto shards.

Examples
  overfit gate:  python scripts/train.py --overfit 64 --epochs 400 --batch 64 --eval-every 50 --lr 3e-3 --out checkpoints/overfit64
  proto run:     python scripts/train.py --epochs 1 --batch 256 --lr 3e-4 --compile --minutes 55 --out checkpoints/gab_proto
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from auto_distil_kit.progress import EarlyStopping, TrainingReporter  # noqa: E402

from chess_model.features import PackedShard, move  # noqa: E402
from chess_model.model import (  # noqa: E402
    HLGaussTarget, MiniChessformerGAB, ModelConfig, WDLTarget, total_loss,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datasets/packed/proto_v1")
    p.add_argument("--out", default="checkpoints/gab_proto")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--eval-batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-limit", type=int, default=4096)
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--overfit", type=int, default=0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lam-jitter", type=float, default=0.1)
    p.add_argument("--lam-unif", type=float, default=0.01)
    p.add_argument("--lam-value", type=float, default=1.0)
    p.add_argument("--cfg", default="{}", help="JSON overrides for ModelConfig")
    p.add_argument("--bias-mode", default="", choices=["", "gab", "abs"], help="override cfg.bias_mode (abs = control)")
    p.add_argument("--val-data", default="", help="separate packed shard for the validation split")
    p.add_argument("--init-from", default="", help="warm-start weights from a checkpoint (model.pt); requires matching ModelConfig")
    p.add_argument("--wdl", action="store_true", help="Phase 1: enable the 3-class WDL value head and train it instead of HL-Gauss")
    p.add_argument("--es-metric", default="policy_ce", choices=["policy_ce", "total"],
                   help="validation metric used for early stopping / best-checkpoint selection")
    p.add_argument("--wdl-init", default="", help="optional prototype WDL head (.pt from wdl_head_proto.py) to initialise value_norm/value_hidden/wdl_out")
    return p


def param_groups(model: torch.nn.Module, wd: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name and "table" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def evaluate(model, shard: PackedShard, hlg, idx: np.ndarray, batch_size: int, device: str, use_bf16: bool,
             wdl: WDLTarget | None = None):
    model.eval()
    agg = {"policy_ce": 0.0, "value_ce": 0.0, "top1": 0.0, "value_mse": 0.0}
    n = 0
    for start in range(0, len(idx), batch_size):
        b = move(shard.batch(idx[start:start + batch_size]), device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(**{k: b[k] for k in ("piece", "ep", "stm", "castling", "halfmove", "rep", "slots")})
        _, m = total_loss(model, out, b, hlg, lam_value=1.0, lam_jitter=0.0, lam_unif=0.0, wdl=wdl)
        bs = b["piece"].shape[0]
        for k in list(agg):
            agg[k] += float(m.get(k, 0.0)) * bs
        for k in ("value_sign", "wdl_hard_acc"):
            if k in m and k not in agg:
                agg[k] = float(m[k]) * bs
            elif k in agg:
                agg[k] += float(m[k]) * bs
        n += bs
    model.train()
    return {k: v / max(n, 1) for k, v in agg.items()}


def main() -> int:
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (not args.no_bf16) and device == "cuda"

    cfg = ModelConfig()
    for k, v in json.loads(args.cfg).items():
        setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
    if args.bias_mode:
        cfg.bias_mode = args.bias_mode
    if args.wdl:
        cfg.wdl_head = True
    model = MiniChessformerGAB(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if args.init_from:
        ck_src = Path(args.init_from) if Path(args.init_from).is_absolute() else ROOT / args.init_from
        payload = torch.load(ck_src, map_location=device, weights_only=False)
        sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith("wdl_out.")]
        if bad:
            raise RuntimeError(f"init-from {ck_src} missing weights: {bad[:8]}")
        print(f"[init-from] loaded {ck_src} step={payload.get('step') if isinstance(payload, dict) else '?'} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    if args.wdl_init:
        hp = Path(args.wdl_init) if Path(args.wdl_init).is_absolute() else ROOT / args.wdl_init
        hsd = torch.load(hp, map_location=device, weights_only=False)["state_dict"]
        with torch.no_grad():
            model.value_norm.weight.copy_(hsd["norm.weight"].to(device))
            model.value_hidden.weight.copy_(hsd["hidden.weight"].to(device))
            model.value_hidden.bias.copy_(hsd["hidden.bias"].to(device))
            model.wdl_out.weight.copy_(hsd["out.weight"].to(device))
            model.wdl_out.bias.copy_(hsd["out.bias"].to(device))
        print(f"[wdl-init] head initialised from {hp}", flush=True)

    shard = PackedShard(str(ROOT / args.data) if not Path(args.data).is_absolute() else args.data)
    val_shard = PackedShard(str(ROOT / args.val_data) if not Path(args.val_data).is_absolute() else args.val_data) if args.val_data else shard
    train_idx = shard.split("train")
    val_idx = val_shard.split("validation")
    if args.overfit > 0:
        train_idx = train_idx[: args.overfit]
        val_idx = train_idx
    if len(val_idx) > args.eval_limit:
        val_idx = val_idx[: args.eval_limit]

    hlg = HLGaussTarget(bins=cfg.value_bins, device=device)
    wdl = WDLTarget() if cfg.wdl_head else None
    opt = torch.optim.AdamW(param_groups(model, args.wd), lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    fwd_model = torch.compile(model) if args.compile else model

    steps_per_epoch = max(1, len(train_idx) // args.batch)
    total_steps = steps_per_epoch * args.epochs if args.max_steps == 0 else args.max_steps
    warmup = min(args.warmup, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ema = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    def ema_update():
        d = args.ema
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
                else:
                    ema[k].copy_(v)

    out_dir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model.pt"
    metrics_path = out_dir / "metrics.json"

    reporter = TrainingReporter(phase="train", title=f"MiniChessformer-GAB ({n_params/1e6:.2f}M)", epochs=args.epochs, steps=total_steps)
    es = EarlyStopping(metric=args.es_metric, patience=args.patience, mode="min", max_minutes=args.minutes)

    def es_score(v: dict) -> float:
        if args.es_metric == "total":
            return float(v["policy_ce"]) + float(v.get("value_ce", 0.0))
        return float(v["policy_ce"])

    step = 0
    best = {"policy_ce": float("inf"), "value_ce": 0.0}
    history = []
    t_start = time.time()
    rng = np.random.default_rng(args.seed)
    print(f"[init] params={n_params/1e6:.3f}M device={device} bf16={use_bf16} steps/epoch={steps_per_epoch} total_steps={total_steps}", flush=True)

    for epoch in range(args.epochs):
        perm = rng.permutation(train_idx)
        for bi in range(steps_per_epoch):
            batch_idx = perm[bi * args.batch:(bi + 1) * args.batch]
            if len(batch_idx) < 2:
                continue
            b = move(shard.batch(batch_idx), device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
                out = fwd_model(**{k: b[k] for k in ("piece", "ep", "stm", "castling", "halfmove", "rep", "slots")})
                loss, m = total_loss(model, out, b, hlg, lam_value=args.lam_value, lam_jitter=args.lam_jitter, lam_unif=args.lam_unif)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            step += 1
            if step % 4 == 0:
                ema_update()

            if step % 25 == 0 or step == 1:
                lr = sched.get_last_lr()[0]
                reporter.update(
                    step=step, epoch=epoch + 1,
                    metrics={"loss": float(loss), **{k: float(v) for k, v in m.items()},
                             "lr": lr, "pos_per_s": step * args.batch / max(time.time() - t_start, 1e-6)},
                )
                print(f"[step {step}] loss={float(loss):.4f} pce={float(m['policy_ce']):.4f} vce={float(m['value_ce']):.4f} "
                      f"top1={float(m['top1']):.3f} lr={lr:.2e} {step*args.batch/(time.time()-t_start):.0f} pos/s", flush=True)

            if step % args.eval_every == 0 or step == total_steps:
                t0 = time.time()
                vm = evaluate(fwd_model if not args.compile else model, val_shard, hlg, val_idx, args.eval_batch, device, use_bf16, wdl=wdl)
                vm["step"] = step
                vm["seconds"] = round(time.time() - t0, 1)
                history.append(vm)
                print(f"[eval step {step}] " + json.dumps(vm), flush=True)
                reporter.record_epoch({**vm, "phase": "val"}, epoch=epoch + 1)
                if es_score(vm) < es_score(best):
                    best = dict(vm)
                    ckpt = {"config": cfg.to_json(), "model": model.state_dict(), "ema": ema,
                            "step": step, "metrics": vm, "args": vars(args)}
                    torch.save(ckpt, ckpt_path)
                    metrics = {"best": best, "history": history, "params": n_params,
                               "n_train": len(train_idx), "n_val": len(val_idx)}
                    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                    print(f"[save] {ckpt_path} (val policy_ce={vm['policy_ce']:.4f})", flush=True)
                stop = es.update(es_score(vm), epoch=epoch + 1)
                if stop:
                    print(f"[stop] early stopping / max minutes reached at step {step}", flush=True)
                    return 0
            if args.max_steps and step >= args.max_steps:
                print(f"[stop] max-steps reached at step {step}", flush=True)
                if not best:
                    best = {"policy_ce": None}
                return 0
    print(f"[done] steps={step} best={json.dumps(best)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
