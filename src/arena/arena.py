"""Arena: play paired colour-swapped games between two chess engines and
report W-D-L with Elo + bootstrap 95% CI.

Engine specs (CLI `--a` / `--b`):
    sf:nodes=10000               Stockfish fixed nodes (threads=1 default)
    sf:depth=5,skill=3           Stockfish depth / skill limited
    rand:seed=0                  uniform random legal moves
    policy:ckpt=<path>,T=0.0     our model, greedy (T=0) or sampled (T>0)
    mcts:ckpt=<path>,sims=100,batch=8   our model + batched PUCT MCTS

Policy/MCTS engines lazily import `chess_model.inference.ModelPlayer`
(see src/chess_model/inference.py).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chess
import chess.engine

DEFAULT_STOCKFISH = "tools/stockfish/stockfish/stockfish-windows-x86-64-universal.exe"

DEFAULT_OPENINGS = [
    "e2e4 e7e5", "e2e4 c7c5", "e2e4 e7e6", "e2e4 c7c6", "e2e4 d7d5",
    "d2d4 d7d5", "d2d4 g8f6", "d2d4 g7g6", "c2c4 e7e5", "c2c4 c7c5",
    "g1f3 d7d5", "g1f3 g8f6", "d2d4 e7e6", "e2e4 g8f6",
]


# ---------------------------------------------------------------- engines

class Engine:
    name = "engine"

    def on_game_start(self, key: int) -> None:
        pass

    def select_move(self, board: chess.Board) -> chess.Move:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class StockfishEngine(Engine):
    def __init__(self, path: str, nodes: Optional[int] = None, depth: Optional[int] = None,
                 skill: Optional[int] = None, threads: int = 1, hash_mb: int = 16,
                 movetime: Optional[float] = None):
        self.path = str(path)
        self.nodes = nodes
        self.depth = depth
        self.movetime = movetime
        self._engine = chess.engine.SimpleEngine.popen_uci(self.path)
        try:
            opts = {"Threads": threads, "Hash": hash_mb}
            if skill is not None:
                opts["Skill Level"] = skill
            self._engine.configure(opts)
        except Exception:
            self.close()
            raise
        parts = []
        if nodes is not None:
            parts.append(f"nodes={nodes}")
        if depth is not None:
            parts.append(f"depth={depth}")
        if skill is not None:
            parts.append(f"skill={skill}")
        if movetime is not None:
            parts.append(f"movetime={movetime}")
        self.name = "sf:" + ",".join(parts)

    def select_move(self, board: chess.Board) -> chess.Move:
        limit = chess.engine.Limit(nodes=self.nodes, depth=self.depth, time=self.movetime)
        res = self._engine.play(board, limit)
        if res.move is None:
            raise RuntimeError("stockfish returned no move")
        return res.move

    def close(self) -> None:
        try:
            self._engine.close()
        finally:
            self._engine.quit()


class RandomEngine(Engine):
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.rng = random.Random(seed)
        self.name = f"rand:{seed}"

    def on_game_start(self, key: int) -> None:
        self.rng = random.Random(f"{self.seed}:{key}")

    def select_move(self, board: chess.Board) -> chess.Move:
        moves = list(board.legal_moves)
        return moves[self.rng.randrange(len(moves))]


class PolicyEngine(Engine):
    def __init__(self, ckpt: str, temperature: float = 0.0, device: Optional[str] = None):
        from chess_model.inference import ModelPlayer  # lazy import
        self.player = ModelPlayer.from_checkpoint(ckpt, device=device)
        self.temperature = float(temperature)
        self.name = f"policy:{Path(ckpt).name}:T={temperature}"

    def select_move(self, board: chess.Board) -> chess.Move:
        return self.player.select_move(board, temperature=self.temperature)


class MCTSEngine(Engine):
    def __init__(self, ckpt: str, sims: int = 100, batch: int = 8, device: Optional[str] = None):
        from chess_model.inference import ModelPlayer  # lazy import
        self.player = ModelPlayer.from_checkpoint(ckpt, device=device)
        self.sims = int(sims)
        self.batch = int(batch)
        self.name = f"mcts:{Path(ckpt).name}:sims={sims}"

    def select_move(self, board: chess.Board) -> chess.Move:
        return self.player.select_move_mcts(board, sims=self.sims, batch=self.batch)


def _parse_kv(rest: str) -> dict:
    kv = {}
    if rest:
        for item in rest.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k.strip()] = v.strip()
    return kv


def build_engine(spec: str, *, stockfish_path: str = DEFAULT_STOCKFISH, seed: int = 0) -> Engine:
    name, _, rest = spec.partition(":")
    kv = _parse_kv(rest)
    if name in ("sf", "stockfish"):
        return StockfishEngine(
            stockfish_path,
            nodes=int(kv["nodes"]) if "nodes" in kv else None,
            depth=int(kv["depth"]) if "depth" in kv else None,
            skill=int(kv["skill"]) if "skill" in kv else None,
            threads=int(kv.get("threads", 1)),
            hash_mb=int(kv.get("hash", 16)),
            movetime=float(kv["movetime"]) if "movetime" in kv else None,
        )
    if name in ("rand", "random"):
        return RandomEngine(seed=int(kv.get("seed", seed)))
    if name == "policy":
        return PolicyEngine(ckpt=kv["ckpt"], temperature=float(kv.get("T", 0.0)),
                            device=kv.get("device"))
    if name == "mcts":
        return MCTSEngine(ckpt=kv["ckpt"], sims=int(kv.get("sims", 100)),
                          batch=int(kv.get("batch", 8)), device=kv.get("device"))
    raise ValueError(f"unknown engine spec: {spec!r}")


# ---------------------------------------------------------------- games

@dataclass
class Unit:
    unit_id: int
    opening_id: int
    opening: str


def play_game(white: Engine, black: Engine, unit: Unit, a_white: bool, max_plies: int) -> dict:
    board = chess.Board()
    start_plies = 0
    for u in unit.opening.split():
        board.push_uci(u)
        start_plies += 1
    t0 = time.perf_counter()
    error = None
    reason = None
    try:
        while True:
            if board.is_game_over(claim_draw=True):
                reason = "game_over"
                break
            if len(board.move_stack) - start_plies >= max_plies:
                reason = "max_plies"
                break
            eng = white if board.turn == chess.WHITE else black
            mv = eng.select_move(board)
            if mv not in board.legal_moves:
                error = f"illegal move {mv.uci()} by {'A' if (eng is white) == a_white else 'B'}"
                break
            board.push(mv)
    except Exception as exc:  # keep arena going, record as error
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - t0

    if error is not None:
        # offending side forfeits; fall back to 0.5-0.5 if unattributable
        result = "0-1" if "'A'" in error and "by A" in error else ("1-0" if "by B" in error else "1/2-1/2")
        reason = "error:" + error[:200]
    elif reason == "max_plies":
        result = "1/2-1/2"
    else:
        out = board.outcome(claim_draw=True)
        result = out.result() if out is not None else "1/2-1/2"
        reason = "game_over"

    if result == "1-0":
        score_a = 1.0 if a_white else 0.0
    elif result == "0-1":
        score_a = 0.0 if a_white else 1.0
    else:
        score_a = 0.5

    return {
        "unit_id": unit.unit_id,
        "opening_id": unit.opening_id,
        "opening": unit.opening,
        "a_white": bool(a_white),
        "result": result,
        "score_a": score_a,
        "plies": len(board.move_stack),
        "reason": reason,
        "error": error,
        "seconds": round(elapsed, 3),
        "moves": [m.uci() for m in board.move_stack],
        "final_fen": board.fen(),
    }


def play_unit(a: Engine, b: Engine, unit: Unit, max_plies: int, seed: int) -> list[dict]:
    games = []
    for g in range(2):
        a_white = (g == 0)
        key = int(seed) * 1000003 + unit.unit_id * 2 + g
        a.on_game_start(key)
        b.on_game_start(key + 7919)
        white, black = (a, b) if a_white else (b, a)
        games.append(play_game(white, black, unit, a_white, max_plies))
    return games


def _play_chunk(payload: dict) -> list[dict]:
    """Worker entry point: builds both engines once, closes them in finally."""
    a = b = None
    out = []
    try:
        cfg = payload["cfg"]
        a = build_engine(payload["a_spec"], stockfish_path=cfg["stockfish_path"], seed=cfg["seed"])
        b = build_engine(payload["b_spec"], stockfish_path=cfg["stockfish_path"], seed=cfg["seed"] + 1)
        for u in payload["units"]:
            unit = Unit(**u)
            out.extend(play_unit(a, b, unit, cfg["max_plies"], cfg["seed"]))
    finally:
        for eng in (a, b):
            if eng is not None:
                try:
                    eng.close()
                except Exception:
                    pass
    return out


# ---------------------------------------------------------------- stats

def elo_from_score(s: float, n: int) -> tuple[float, bool]:
    """Logistic Elo difference from score rate, clipped to 1/(2n+2)..1-1/(2n+2)."""
    eps = 1.0 / (2 * max(n, 1) + 2)
    clipped = s < eps or s > 1 - eps
    sc = min(max(s, eps), 1 - eps)
    return 400.0 * math.log10(sc / (1.0 - sc)), clipped


def summarize(games: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    n = len(games)
    if n == 0:
        return {"games": 0}
    w = sum(1 for g in games if g["score_a"] == 1.0)
    d = sum(1 for g in games if g["score_a"] == 0.5)
    l = sum(1 for g in games if g["score_a"] == 0.0)
    s = (w + 0.5 * d) / n
    elo, clipped = elo_from_score(s, n)

    by_unit: dict[int, list[float]] = {}
    for g in games:
        by_unit.setdefault(g["unit_id"], []).append(g["score_a"])
    units = sorted(by_unit)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        tot = 0.0
        cnt = 0
        for _i in range(len(units)):
            vals = by_unit[units[rng.randrange(len(units))]]
            tot += sum(vals)
            cnt += len(vals)
        boots.append(elo_from_score(tot / cnt, cnt)[0])
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1]

    white_games = [g for g in games if g["a_white"]]
    black_games = [g for g in games if not g["a_white"]]
    def _rate(gs):
        return sum(g["score_a"] for g in gs) / len(gs) if gs else None

    return {
        "games": n,
        "units": len(units),
        "wins_a": w, "draws": d, "losses_a": l,
        "score_a": round(s, 4),
        "elo": round(elo, 1),
        "elo_ci95": [round(lo, 1), round(hi, 1)],
        "elo_clipped": bool(clipped),
        "score_a_as_white": _rate(white_games),
        "score_a_as_black": _rate(black_games),
        "mean_plies": round(sum(g["plies"] for g in games) / n, 1),
        "reasons": _count(g["reason"].split(":")[0] for g in games),
        "errors": sum(1 for g in games if g["error"]),
        "seconds": round(sum(g["seconds"] for g in games), 2),
    }


def _count(it) -> dict:
    out: dict = {}
    for k in it:
        out[k] = out.get(k, 0) + 1
    return out


# ---------------------------------------------------------------- cli

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Play an engine match and report W-D-L + Elo")
    ap.add_argument("--a", required=True, help="engine spec for A (see module docstring)")
    ap.add_argument("--b", required=True, help="engine spec for B")
    ap.add_argument("--units", type=int, default=len(DEFAULT_OPENINGS),
                    help="number of opening pairs (2 games each)")
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stockfish", default=DEFAULT_STOCKFISH)
    ap.add_argument("--out-dir", default="results/arena")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

    units = [Unit(unit_id=i, opening_id=i % len(DEFAULT_OPENINGS),
                  opening=DEFAULT_OPENINGS[i % len(DEFAULT_OPENINGS)])
             for i in range(args.units)]
    cfg = {"stockfish_path": args.stockfish, "seed": args.seed, "max_plies": args.max_plies}
    payloads = []
    n_chunks = max(1, min(args.workers, len(units)))
    for c in range(n_chunks):
        chunk = units[c::n_chunks]
        payloads.append({"a_spec": args.a, "b_spec": args.b, "cfg": cfg,
                         "units": [vars(u) for u in chunk]})

    t0 = time.perf_counter()
    games: list[dict] = []
    if n_chunks == 1:
        games = _play_chunk(payloads[0])
    else:
        with ProcessPoolExecutor(max_workers=n_chunks) as ex:
            for res in ex.map(_play_chunk, payloads):
                games.extend(res)
    wall = time.perf_counter() - t0
    games.sort(key=lambda g: (g["unit_id"], g["a_white"]))

    summary = summarize(games, seed=args.seed)
    summary.update({"a": args.a, "b": args.b, "max_plies": args.max_plies,
                    "seed": args.seed, "wall_seconds": round(wall, 2),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")})

    out_dir = Path(args.out_dir) / args.tag if args.tag else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "games.jsonl", "w", encoding="utf-8") as f:
        for g in games:
            f.write(json.dumps(g) + "\n")
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"wrote {out_dir/'games.jsonl'} and {out_dir/'summary.json'}")


if __name__ == "__main__":
    main()
