# Tiny chess model — consolidated roadmap (v2)

Status: design frozen for Stage 0–1. Supersedes the recommendation section of
`context/research/tiny-chess-architecture-notes.md` (kept for the paper survey).

Goal: a <10M-parameter move-prediction model that beats a **fixed-node Stockfish** baseline
and the published 9M searchless_chess reference on puzzle accuracy / move agreement /
fixed-node game score, evaluated on a held-out validation split never used for training.

Decision: **one model, all basics on, no one-factor-at-a-time prototyping.**
We build the full candidate ("MiniChessformer-GAB" + memory + sphere regularizers), validate the
pipeline on a small slice, then scale and fine-tune. Ablations come *after* a working baseline
exists, run at equal budget.

---

## 1. Architecture — `MiniChessformer-GAB` (candidate, ~9.2M params)

### 1.1 Input representation (per position)

| token group | count | content |
|---|---|---|
| square tokens | 64 | piece code (13 = 6 white + 6 black + empty) → `piece_emb`, + learned `square_emb` (64), + per-square en-passant flag bit |
| conditioning tokens | 4 | (a) side to move (2), (b) castling rights (4 bits → 16-combo embedding), (c) halfmove clock bucket (8 buckets), (d) repetition/irreversible-move bucket |
| **total** | **68** | d = 256 |

Castling rights, side to move, halfmove, repetition are **first-class tokens**, not folded into the
board — this is the user's explicit requirement and is cheap.

### 1.2 Backbone

- `n_layers = 8`, `d = 256`, `n_heads = 8` (d_head 32), pre-RMSNorm, SwiGLU MLP `d_ff = 768` (×3 matrices).
- `F.scaled_dot_product_attention`, no attention dropout (short sequences, 68 tokens).
- **GAB (Geometric Attention Bias)** — shared, low-rank generator:
  - per-token `Linear(256 → 32)` → GELU → flatten 68×32 = 2176 → `Linear(2176 → 128)` → LayerNorm → GELU → `z`
  - per layer: `Linear(128 → H·R=128)` (R = 16) coefficients
  - shared template bank `T: (R=16, 4096)`; bias for head h = Σ_r a_{h,r} T_r → `64×64` added to the
    attention logits of every block; the *same* bank is shared across layers.
  - cost ≈ 0.48M params total (Chessformer's shared-final-projection trick).
- **Looped depth**: layers 3–6 can be applied twice (`n_loops=2`, weight-tied). Off in the first run,
  cheap toggle.
- **MoD (Mixture-of-Depths)**: per-block top-k routing over the 64 square tokens. Off by default;
  ablation only.

### 1.3 Engram-style hash memory (≤2M params)

- Key: Zobrist hash of the position (pieces + side + castling) → 2 independent hash heads.
- Table: `8192 slots × 96` per head → 1.57M params; retrieval by **cosine** (unit-norm slots).
- Insertion: gated add before attention in blocks 3 and 6 (`gate = Linear(256 → 1)` per layer).
- **Sphere-encoder ingredient**: uniformity (pairwise repulsion / vMF-style prior) on slot usage —
  anti-collapse prior for an opening-book-like table (dead slots are the known failure mode).
- Ablation gate: if it does not beat the no-memory control at equal total params, drop it.

### 1.4 Heads

- **Policy** — source→destination attention, 64×64:
  `q = Linear(256→128)`, `k = Linear(256→128)`, `logits[i,j] = (q_i·k_j)/sqrt(128)`,
  plus per-source-square promotion logits `Linear(256→4)`; flat index = 1858 moves.
  Legal mask applied at eval/training (from the packed bitset); softmax over legal moves only.
- **Value** — mean-pool over the 68 tokens → RMSNorm → `Linear(256→256)` → GELU →
  `Linear(256→128)` → **128-bin HL-Gauss distributional value** (training); scalar expectation at eval.

### 1.5 Sphere-encoder ingredients (from Sphere Encoder, arXiv 2602.15030 / 2610.02208)

| # | ingredient | where | cost |
|---|---|---|---|
| S1 | **jitter-consistency**: normalize pooled latent to unit sphere, add σ·e, require policy/value agreement between clean & jittered | training loss, both branches | 1 extra forward branch |
| S2 | **uniformity on the sphere** for memory slots | memory (§1.3) | 1 loss term |
| S3 | **iterate-to-refine**: re-normalize latent to the sphere and re-decode the policy 2–4× at inference (0-node refinement) | eval / inference | optional, at eval only |
| S4 | **radius = advantage, direction = identity** (vMF-style cosine policy keys + radius value readout) | ablation | optional head rewrite |

S1/S2 are ON in the first prototype (they are cheap loss terms); S3 is measured at eval; S4 is an
ablation, not in the first run.

### 1.6 Parameter budget

| module | approx params |
|---|---|
| 8 blocks (attn 262k + SwiGLU 590k + norms) | 6.82M |
| GAB generator + templates | 0.48M |
| token embeddings | 0.03M |
| policy head | 0.07M |
| value head | 0.10M |
| Engram memory | 1.57M |
| **total** | **≈ 9.1M** |

(Exact count printed by `scripts/param_count.py` in Stage 0; hard cap 10M including the table.)

### 1.7 Losses

```
L = CE_policy(soft MultiPV target, legal-masked)
  + λ_v · HL-Gauss CE(128 bins, target = σ(cp/κ), mate → ±1)
  + λ_j · consistency(clean, jittered latent)         # S1
  + λ_u · uniformity(memory slots)                    # S2
```

Optimizer: AdamW, cosine schedule + warmup, bf16 autocast (no GradScaler),
`torch.compile(mode="max-autotune")`, EMA of weights, grad clip 1.0.

---

## 2. Data

### 2.1 Base corpora

| corpus | role | notes |
|---|---|---|
| **`Lichess/chess-position-evaluations`** (CC0) | primary pretraining | 20 parquet ≈ 2.2 GB each (~44 GB total); columns `fen, line, depth, knodes, cp, mate`; **several rows per FEN = MultiPV** → group by FEN into a soft policy target (softmax of cp with temperature) + value; FEN has no halfmove/fullmove counters (set to 0, no-rep bucket); depth up to 46, `knodes` available for filtering (e.g. keep depth ≥ 12, drop captious) |
| **ChessBench / searchless_chess** (DeepMind) | apples-to-apples reference | 10M-position state/move/value datasets with multi-move targets; needed to reproduce the paper's 88.9% puzzle accuracy on the *same* puzzle split (verify HF repo id + schema in Stage 0) |
| **Lichess puzzle set** (ChessBench puzzles + Lichess 10k) | eval only | never trained on |
| **self-play corpus** (generated, §4) | on-policy signal | positions + our own MCTS visit distribution + game outcome |
| **Stockfish sparring corpus** (generated, §4) | failure mining | positions where the model lost material / chose a bad move, relabeled with high-depth MultiPV |
| opening book (Lichess elite games, 8–16 ply) | arena diversity | paired games, colours swapped |

### 2.2 Packed memmap format (one shard = N records, 288 bytes each)

```
uint8[68]     piece codes  (0..12)                 68 B
uint8[4]      stm, castling4, halfmove_bucket, rep  4 B
int16         cp  (or int8 mate in aux)             2 B
uint8         k (≤8)                                1 B
uint8[k]      target move indices                  ≤8 B
uint8[k]      target weights (0..255)              ≤8 B
uint8[233]    legal-move bitset (1858 bits)      233 B
```
→ ~316 B/position → **30M positions ≈ 9.5 GB**. Packing is done offline, parallel, with
python-chess once (the parsing bottleneck is paid once, not per epoch).
`auto_distil_kit.splits` reserves a held-out **validation split** (e.g. 200k positions) before any
training; a separate 5k puzzle slice is eval-only. The split manifest is recorded and registered.

---

## 3. Arena — match runner (`src/arena/arena.py`)

Common engine interface: `select_move(fen, *, nodes=None, time_ms=None, sims=None) -> uci_move`.

Adapters:
- `StockfishEngine(nodes | skill | depth, threads=1, hash=16)` over UCI (python-chess).
- `RandomEngine(seed)` — sanity floor.
- `PolicyEngine(ckpt, mode="greedy" | "sample" | "top3")` — no search.
- `MCTSEngine(ckpt, sims, batch_size)` — policy+value tree search over the model.
- `MaterialEngine` — optional dumb heuristic proxy.

Match protocol:
- **Opening book**: fixed list of positions (from an elite-games file) played from both colours →
  paired games cancel opening bias.
- **Fair comparison**: node-parity mode (`--nodes 10000` both sides) and wall-clock mode.
- Game loop with draw rules (50-move, repetition, insufficient material, max plies 200).
- Parallelism: `ProcessPoolExecutor`, one engine pair per worker, **created and closed inside each
  worker's `finally`** (per AGENTS.md; never rely on atexit for thread-owning objects).
- Outputs: `results/arena/<run>.jsonl` (one row per game: opening id, colours, result, ply count,
  per-move times) → summary JSON: **W-D-L**, score %, **Elo + 95% CI** (logistic MLE / bayeselo-style),
  plus per-side node/time stats. Registered as a `result` component with a table preview.
- CLI:
  `python src/arena/arena.py --white sf:nodes=10000 --black ckpt:path --games 100 --book openings/epd`.

Baseline ladder (fixed before any training, so the bar cannot move):
1. Random 2. Stockfish Skill 0 / Skill ≤ 5 (if "default" means skill) 3. **Stockfish fixed nodes 10k** 4. Stockfish nodes 50k 5. searchless_chess 9M published numbers.

---

## 4. Training process (self-play + failure mining + engine sparring)

Loop after the first working model:

1. **Hard-position mining** (per N steps on the val/pool set, cheap): score every position with
   model top-1 vs Stockfish best move, value error, policy entropy. Take the worst / highest-entropy
   slice (e.g. 5–10%) as "fails".
2. **Self-play games**: candidate vs candidate (greedy, small temperature), plus **DAgger**: with
   probability 0.2 play the model's own move (as opposed to the Stockfish best move) so the corpus
   follows the model's state distribution. Record every position + outcome + MCTS visit counts.
3. **Stockfish sparring**: model vs Stockfish at fixed nodes, keep the games; relabel every model
   mistake with depth 18 MultiPV 8 → "corrections".
4. **Search distillation**: MCTS visit distribution from the shallow search → soft policy target,
   value from search outcome → value target (AlphaZero-style, small iteration count).
5. Add to the training mixture (e.g. 70% base / 30% mined+failures), weight hard positions, fine-tune
   from the best checkpoint at low LR. Repeat while eval improves.
6. Log: one row per iteration (data mix, val policy/value, puzzle acc, arena Elo).

Guardrails: mined data never enters the held-out validation split; keep the fixed val split frozen
across iterations so comparisons are honest.

---

## 5. Stages and gates

| stage | what | gate to pass |
|---|---|---|
| **0a** | reserve splits; pack ~1M positions from 1 parquet shard; register dataset | split manifest saved, ~1M memmap usable |
| **0b** | arena + baselines; Stockfish fixed-node ladder; random floor | `random vs random` ≈ 50/50; `sf:10k` baseline reproduces |
| **0c** | model + losses + param count; **overfit 64 positions** | loss → ~0; ≤10M params; ~5 min |
| **0d** | throughput benchmark (bf16 vs fp16, compile on/off) | positions/s measured on the 3080 Ti Laptop |
| **1** | **~1 h smoke**: candidate (all basics) vs control (Chessformer-style absolute-bias baseline) | candidate beats control on val policy CE / puzzle acc; pipeline sound |
| **2** | suite eval on val: top-1/top-3 move agreement, puzzle acc, value calibration, arena W/D/L vs baselines | numbers recorded; compare to searchless_chess 9M anchor |
| **3** | scale: 30M+ positions, longer schedule, mid-run eval + early stop, register checkpoint | improves on Stage 2 |
| **4** | mining loop (§4) + fine-tune; repeat 2–3 iterations | each iteration must improve val/puzzle/arena |
| **5** | ablations at equal budget: GAB off, memory off, S1/S2 off, loop on, MoD on | identify which components pay |
| **6** | batched MCTS + ONNX export; strength vs fixed-node Stockfish; Elo curve vs sims | beat the fixed baseline on the arena |

---

## 6. Evaluation (frozen before training)

- **Policy**: top-1 / top-3 move agreement vs Stockfish best move on 200k held-out positions.
- **Puzzles**: Lichess puzzle accuracy (both our validation slice and the ChessBench puzzle set).
- **Value**: HL-Gauss CE, plus calibration (ECE) and MAE in cp.
- **Strength**: arena W-D-L, Elo + 95% CI, at node parity and at `sf:10k (10k nodes)`.
- **Efficiency**: positions/s, µs per forward, model size, ONNX size.
- **Sanity**: legal-move rate (should be 100% with masking, >99.9% without).

## 7. Frozen protocol (decided by user, 2026-12)

| question | decision |
|---|---|
| "default Stockfish" baseline | **fixed nodes = 10,000** (`go nodes 10000`), every game, both colours |
| test-time search in headline metric | **report both** — policy-only row (legal-masked argmax) and policy + batched MCTS row (node count swept 0/100/400/800/1600) |
| primary metric governing success | **arena Elo** vs Stockfish fixed 10k nodes (W/D/L, Elo + 95% CI); puzzles / move agreement are supporting metrics |
| parameter cap | **soft 10M trainable** (memory table counts) — target stays ~9.1M; may exceed 10M when a component is justified, but every addition needs an ablation and a recorded reason |
| Chess960 / out-of-book | not required for v1 (standard chess only) |
| wall-clock budget | still open — assume ≤1 h for the Stage 1 smoke, ask before any run >4 h |

Consequences: the arena is the acceptance gate, so `src/arena` is built early (Stage 0c) and the
`sf_nodes_10000` adapter is the reference opponent everywhere. Because search is reported both ways,
the model must ship a small batched MCTS (Stage 6) and the policy-only path is a separate, always-on
row.
