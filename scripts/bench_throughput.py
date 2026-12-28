"""Stage 0e throughput benchmark: bf16/fp32 x compile on/off for MiniChessformer-GAB."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_model.features import PackedShard, move  # noqa: E402
from chess_model.model import HLGaussTarget, MiniChessformerGAB, ModelConfig, total_loss  # noqa: E402

KEYS = ("piece", "ep", "stm", "castling", "halfmove", "rep", "slots")


def bench(device, batch, bf16, compile_flag, warmup=6, iters=20):
    cfg = ModelConfig()
    model = MiniChessformerGAB(cfg).to(device)
    fwd = torch.compile(model) if compile_flag else model
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    hlg = HLGaussTarget(bins=cfg.value_bins, device=device)
    shard = PackedShard(str(ROOT / "datasets/packed/proto_v1"))
    idx = shard.split("train")[: batch * (warmup + iters)]
    batches = [move(shard.batch(idx[i * batch:(i + 1) * batch]), device) for i in range(warmup + iters)]
    torch.cuda.synchronize()
    times = []
    for i, b in enumerate(batches):
        t0 = time.perf_counter()
        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
            out = fwd(**{k: b[k] for k in KEYS})
            loss, _ = total_loss(model, out, b, hlg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    med = sorted(times)[len(times) // 2]
    return {"bf16": bf16, "compile": compile_flag, "batch": batch,
            "ms_per_step": round(med * 1000, 1), "pos_per_s": round(batch / med),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


def main():
    device = "cuda"
    print("device", torch.cuda.get_device_name(0), flush=True)
    rows = []
    for compile_flag in (False, True):
        for bf16 in (False, True):
            try:
                r = bench(device, 256, bf16, compile_flag)
            except Exception as e:  # e.g. missing triton for inductor
                print("FAILED compile=%s bf16=%s: %s: %s" % (compile_flag, bf16, type(e).__name__, str(e)[:200]), flush=True)
                continue
            rows.append(r)
            print(json.dumps(r), flush=True)
    # batch scaling with the best config
    best = max(rows, key=lambda r: r["pos_per_s"])
    for bs in (512, 1024):
        r = bench(device, bs, best["bf16"], best["compile"], warmup=4, iters=12)
        rows.append(r)
        print(json.dumps(r), flush=True)
    out = ROOT / "results/bench/throughput.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
