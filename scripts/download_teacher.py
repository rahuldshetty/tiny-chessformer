"""Download searchless_chess ONNX teacher files into models/searchless-chess-onnx/files/.

The dedicated download_hf_model tool failed on nested repo paths (missing parent dir),
so this script fetches the same public files with huggingface_hub (or urllib fallback).
Repo cstr/searchless-chess-onnx, weights CC BY 4.0 (DeepMind), code Apache-2.0.
"""
import sys
import time
from pathlib import Path

REPO = "cstr/searchless-chess-onnx"
FILES = [
    "9M/model.onnx",
    "actions.json",
    "bucket_values.json",
    "README.md",
    "270M/model_fp16.onnx",
]
DEST = Path("models/searchless-chess-onnx/files")


def human(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        have_hub = True
    except Exception as exc:  # noqa: BLE001
        print(f"huggingface_hub unavailable: {exc}", flush=True)
        have_hub = False

    for rel in FILES:
        target = DEST / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size > 0:
            print(f"[skip] {rel} already present ({human(target.stat().st_size)})", flush=True)
            continue
        t0 = time.time()
        if have_hub:
            path = hf_hub_download(
                repo_id=REPO,
                filename=rel,
                repo_type="model",
                local_dir=str(DEST.parent),
            )
            src = Path(path)
            if src.resolve() != target.resolve():
                target.write_bytes(src.read_bytes())
        else:
            import urllib.request

            url = f"https://huggingface.co/{REPO}/resolve/main/{rel}"
            with urllib.request.urlopen(url) as r, open(target, "wb") as f:
                total = 0
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
                    total += len(chunk)
                    if total % (64 << 20) < (1 << 22):
                        print(f"  {rel}: {human(total)}", flush=True)
        dt = time.time() - t0
        print(f"[ok] {rel} -> {target} ({human(target.stat().st_size)} in {dt:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
