# Tiny Chessformer

A 9.17M-parameter transformer that plays chess from a single board position (no search):
68 tokens, low-rank GAB attention bias, Engram hash memory, 64x64 from->to policy head,
128-bin HL-Gauss value head. Trained on Lichess Stockfish evaluations from scratch on a
single laptop GPU.

- **Project page:** https://rahuldshetty.github.io/tiny-chessformer/
- **Play in the browser:** https://rahuldshetty.github.io/tiny-chessformer/demo/
- **Model weights:** https://huggingface.co/rahuldshetty/tiny-chessformer
- **Roadmap / experiment log:** [docs/roadmap.md](docs/roadmap.md)

## Repository layout

```
docs/            project page (index.html) + browser demo (docs/demo/)  <- GitHub Pages root
src/chess_model/ model, features, inference wrapper (ModelPlayer, PUCT MCTS)
src/chess_data/  packed record schema (112-byte state, 4096-bit legality bitset)
src/arena/       arena harness (paired colour-swapped games vs UCI engines)
scripts/         data packing, training, evaluation, arena, weight-space experiments
datasets/        README only: dataset sources + how the shards were built (no data)
```

## Quick start

```bash
pip install -r requirements.txt

# held-out evaluation (policy top-1/3, CE, value MSE) on the reserved 4096 validation rows
python scripts/eval_suite.py --ckpt checkpoints/gab_stage3/model.pt --data datasets/packed/proto_v1 --out results/eval_stage3.json

# arena ladder vs Stockfish at fixed node budgets (--row policy|mcts)
python scripts/sf_ladder.py --row policy --nodes 1,10,50 --units 12
# single arena match (any two players, e.g. model vs UCI engine)
python scripts/run_arena.py --help
```

For inference only, the Hugging Face repo is the easiest path (AutoModel + `best_move`).

## Training pipeline

1. **Pack data** - `scripts/build_packed_shard.py` turns
   `Lichess/chess-position-evaluations` parquet row groups into packed memmaps
   (`states.bin` + `legal.bin`). No dataset is committed to this repo.
2. **Split** - `scripts/make_split.py` / `make_split_v2.py` reserve deterministic
   held-out validation rows (`splits/validation.jsonl`); training only reads train rows.
3. **Train** - `scripts/train.py` trains Stage 1-3 (policy CE + HL-Gauss value CE +
   jitter-consistency + slot uniformity). Checkpoint: `checkpoints/gab_stage3/model.pt`
   (9,169,954 params, 2h on proto_v2).
4. **Evaluate** - `scripts/eval_suite.py` reports top-1/top-3 move agreement, policy
   cross-entropy and value MSE on the frozen held-out rows.
5. **Arena** - `scripts/run_arena.py` / `scripts/sf_ladder.py` play paired openings
   against Stockfish at fixed node budgets, policy-only and with MCTS (`--sims`).

## Script reference

| Script | Purpose |
| --- | --- |
| `build_packed_shard.py` | Parquet evaluations -> packed `states.bin` / `legal.bin` |
| `make_split.py`, `make_split_v2.py` | Deterministic train / validation splits |
| `mix_shards.py` | Mix packed shards by row share (replay mixes) |
| `train.py` | Supervised training (Stage 1-3, WDL head, fine-tune) |
| `eval_suite.py` | Held-out eval suite (policy top-1/3, CE, value MSE) |
| `run_arena.py`, `sf_ladder.py` | Arena vs UCI engines at fixed nodes, optional MCTS |
| `mine_positions.py`, `relabel_positions.py` | Hard-position mining and deep relabel (DAgger) |
| `teacher_ref_eval.py`, `download_teacher.py` | Reference eval of published searchless_chess teachers |
| `bench_throughput.py`, `bench_mcts.py`, `diag_mcts_top1.py` | Speed and MCTS diagnostics |
| `cache_value_features.py`, `wdl_head_proto.py`, `graft_wdl_head.py` | Value-head refit experiments (negative result) |
| `wsp_proto.py`, `wsp_foam.py`, `wsp_es.py`, `wsp_es_eval.py` | Weight-space experiments (ridge refit, FOAM, ES) |
| `export_browser_model.py` | Export the ONNX model + meta.json used by `docs/demo/` |

Each script has its own `--help`; paths default to the repository layout
(`datasets/packed/...`, `checkpoints/...`, `results/...`).

## Dataset

Not included. See [datasets/README.md](datasets/README.md) for the source datasets and
the exact commands that build the packed shards from them.

## Links

- GitHub: https://github.com/rahuldshetty/tiny-chessformer
- Project page: https://rahuldshetty.github.io/tiny-chessformer/
- Demo: https://rahuldshetty.github.io/tiny-chessformer/demo/
- Hugging Face: https://huggingface.co/rahuldshetty/tiny-chessformer
