"""Phase 1: graft the prototype WDL head onto an untouched base checkpoint.

The prototype head (results/phase1/wdl_head_proto.pt) was fit on 400k proto_v2 train rows
with the base trunk frozen; this script attaches those weights to the base checkpoint
without touching any trunk tensor, giving a pure value-head refit.

Usage:
  python scripts/graft_wdl_head.py --base checkpoints/gab_stage3/model.pt \
      --head results/phase1/wdl_head_proto.pt --out checkpoints/gab_wdl_grafted
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_model.model import ModelConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base_path = ROOT / args.base if not Path(args.base).is_absolute() else Path(args.base)
    head_path = ROOT / args.head if not Path(args.head).is_absolute() else Path(args.head)
    out_dir = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(base_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_json(ck["config"])
    cfg.wdl_head = True
    hsd = torch.load(head_path, map_location="cpu", weights_only=False)["state_dict"]

    mapping = {
        "value_norm.weight": hsd["norm.weight"],
        "value_hidden.weight": hsd["hidden.weight"],
        "value_hidden.bias": hsd["hidden.bias"],
        "wdl_out.weight": hsd["out.weight"],
        "wdl_out.bias": hsd["out.bias"],
    }

    new = dict(ck)
    new["config"] = cfg.to_json()
    for key in ("model", "ema"):
        sd = ck.get(key)
        if not sd:
            continue
        sd = {k: v.clone() for k, v in sd.items() if not k.startswith("wdl_out.")}
        for name, tensor in mapping.items():
            sd[name] = tensor.to(sd[next(iter(sd))].dtype).clone()
        new[key] = sd
    new["step"] = ck.get("step", 0)
    new["metrics"] = {"grafted_from": args.head, "base": args.base, "base_step": ck.get("step")}
    new["args"] = {**ck.get("args", {}), "wdl": True, "grafted": True}

    torch.save(new, out_dir / "model.pt")
    meta = {
        "base": args.base,
        "head": args.head,
        "out": str(out_dir / "model.pt"),
        "wdl_head": True,
        "grafted_keys": sorted(mapping),
    }
    (out_dir / "graft.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
