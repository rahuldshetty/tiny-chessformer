# Datasets

No data is committed to this repository. Everything below can be rebuilt from public sources.

## Source

| Dataset | Use |
| --- | --- |
| [Lichess/chess-position-evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations) | Primary training data: positions with Stockfish analyses (MultiPV lines, depth, cp/mate) |
| [Lichess/chess-puzzles](https://huggingface.co/datasets/Lichess/chess-puzzles) | Reference puzzle set (used by the published searchless_chess eval; not used for training) |
| [google-deepmind/searchless_chess](https://huggingface.co/google-deepmind/searchless_chess) | Published 9M / 270M teacher models used only for reference evaluation (`scripts/teacher_ref_eval.py`) |

Both Lichess datasets are CC0.

## How the shards are built

```bash
# 1. download a slice of the parquet files (or use `huggingface-cli download`)
python scripts/build_packed_shard.py --parquet <parquet files / dir> --out datasets/packed/proto_v1 \
    --min-depth 12 --tau 100

# 2. reserve deterministic held-out rows (written to <out>/splits/*.jsonl)
python scripts/make_split_v2.py --data datasets/packed/proto_v1 --val-fraction 0.01 --max-val 120000 --seed 1234

# 3. optional: larger corpus + hard-position mining (DAgger)
python scripts/mix_shards.py --out datasets/packed/mix_stage4_iter1     --src datasets/packed/mined_v1:3000 --src datasets/packed/proto_v2:297000
python scripts/mine_positions.py --ckpt checkpoints/gab_stage3/model.pt --out results/stage4/mine_iter1.jsonl
python scripts/relabel_positions.py --mined results/stage4/mine_iter1.jsonl --out datasets/packed/mined_v1 --depth 14 --multipv 6
```

Packed layout (see `src/chess_data/schema.py`):

- `states.bin` - `uint8[N, 112]` structured records: 64 piece codes, side to move,
  castling bits, en-passant square, halfmove bucket, repetition bucket, white-POV
  score, depth, top-8 target moves + weights.
- `legal.bin` - `uint64[N, 64]` 4096-bit from->to legality bitset.
- `splits/validation.jsonl` - reserved held-out row indices (never trained on).

Targets: soft policy over the MultiPV candidates via `softmax(clip(score)/tau)` and a
value target `tanh(score/350)` bucketed into 128 HL-Gauss bins.
