"""CLI wrapper: python scripts/run_arena.py --a "sf:nodes=10000" --b "rand:seed=0" --units 8"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arena.arena import main  # noqa: E402

if __name__ == "__main__":
    main()
