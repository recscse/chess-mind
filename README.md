# Chess Mind

Open-source experimental chess engine for studying compact learned position evaluation and opponent-aware search. The first milestone is a playable non-neural baseline; learned strength and novelty are not claimed.

![Architecture](docs/architecture.svg)

## Features
- Exact legal moves and automatic draws via python-chess.
- 18×8×8 NumPy tensor plus game history.
- White-relative alpha-beta minimax with material and mate-distance scores.
- Terminal play as either color, UCI input, search statistics and principal variation in the API.
- Regression tests and GitHub Actions CI.

## Install and play
Python 3.10+.
```bash
python -m venv .venv
source .venv/bin/activate # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install -e '.[test]'
python -m pytest -v
python -m chess_mind --color white --depth 2
python -m chess_mind --color black --depth 2
```
Run the small, hand-authored learning smoke benchmark (not a playing-strength test):
```bash
python -m chess_mind.benchmark --epochs 10 --depth 1
python -m chess_mind.benchmark --epochs 10 --depth 1 --adversarial
```
Enter e2e4, g1f3, a7a8q or quit. Use small depths until performance is measured.

## Design
See [architecture and research plan](docs/architecture.md). The experimental NumPy future ranker and its smoke benchmark are implemented; no trained strength is established. Classical search scores are centipawns or mate-distance scores, not probabilities. FEN alone does not retain repetition history.

## Status
v0.2 stabilization in progress. Classical and experimental neural checkpoints can be loaded for local play. CI is the acceptance gate; playing strength is not established.

## License
MIT. Dependencies have separate licenses.

## Interactive live board

Run `python -m chess_mind.web`, then open http://127.0.0.1:8765. Play as either color against the classical engine, drag or click pieces, undo, ask for a hint, step back through the game and copy its PGN. Transformer checkpoints also show win/draw/loss odds and the moves the model considered. Local only; no hosted multiplayer. A neural checkpoint can be selected at startup. Depth 1–3 is intentionally bounded.

## UCI adapter (experimental)

Launch `python -m chess_mind.uci` from a compatible chess GUI using the Python executable and module arguments, or via a shell launcher. Standard handshake, position history and fixed-depth searches 1–64 are accepted (use small depths for this prototype). Iterative deepening, movetime, basic clock allocation, infinite search and interruptible stop are implemented. Tournament-grade time management remains uncalibrated. UCI scores are side-to-move relative. Run `python -m pytest tests/test_uci.py tests/test_web.py -v` to exercise UCI and web integration. Bare `go` and `go infinite` start indefinite analysis; `stop` returns the last completed legal move or a deterministic legal fallback.

## Verified research status and roadmap

The original [Notion design](https://app.notion.com/p/441f64d7cc62815fbd4ac081b5ad8d3a) is the architectural reference. Exact rules and opponent-aware search are implemented. Experimental dense and CNN value models, data generation, tactical tests, local web play and UCI are implemented. The web interface supports a checkpoint via `python -m chess_mind.web --checkpoint path/to/model.npz`. Models are research checkpoints, not promoted engines.

V3 workflow 51783656110: CNN 4/4 tactical positions vs dense 2/4; test MSE .01153 vs .01007; 20 paired games, 16 completed, CNN score .625 among completed. This is a small diagnostic, not evidence of general strength. V2 and V3 do not establish superiority. A later verified transformer CPU workflow (51891622450) passed the complete suite on Python 3.10 and 3.12 (73 tests each). Subsequent commits require their own CI verification; this does not establish chess strength.

Next acceptance gates:
1. Fix UCI interruption and verify raw protocol and both Python versions.
2. Verify playable web UI with classical and saved CNN checkpoints.
3. Compare material, positional, dense and CNN evaluators using disjoint position families and identical budgets.
4. Expand tactical held-out tests and multiple seeds. Record completed, unfinished and draw outcomes separately.
5. Promote a model only after independent tactical and game benchmarks. Add the original transformer and learned future aggregation only as controlled comparisons.

The current CNN is a small two-convolution scalar value prototype, not the full residual W/D/L network in the design. Search remains explicit; the future ranker is experimental. No novelty, Elo or production strength claim is made.

## Optional PyTorch Transformer V1 (experimental)

> **Label correction (2026-12-28):** `transformer_data` previously read Lichess scores as side-to-move relative. They are White-relative, so black-to-move WDL targets, and best-move targets with several PVs, were inverted. The TM-001 checkpoint `121506af...` and every TM-002 to TM-009 result derived from it are invalid until TM-001 is retrained. Check `queen_odds_sanity.passed` in the evaluation report before using a checkpoint.

The optional policy/WDL Transformer is separate from the existing NumPy controls. It uses 64 square tokens plus one global metadata token, Pre-LN attention blocks, candidate-conditioned legal move scoring (including all underpromotions), and a White-relative WDL head. Illegal candidates are masked to negative infinity before softmax. Missing clock/history information from evaluation-only FENs is explicitly marked unavailable; full repetition history is not encoded.

Install and run CPU tests:

```bash
python -m pip install -e '.[test,transformer]'
python -m pytest tests/test_transformer_model.py tests/test_transformer_data.py tests/test_transformer_train_eval.py -v
python -m pytest -v
```

Prepare the official Lichess Stockfish evaluation dump (large download; disk requirements depend on the current dump):

```bash
curl -L https://database.lichess.org/lichess_db_eval.jsonl.zst -o lichess_db_eval.jsonl.zst
python -m chess_mind.transformer_data --source lichess_db_eval.jsonl.zst --output data/transformer --limit 100000
```

The source SHA-256 is computed over the entire input file, even when limiting accepted positions. The normalized dataset hash, split counts, teacher depth/PV count and WDL conversion are recorded. The limit counts unique accepted positions; malformed or unsupported records are counted as rejected. This path requires real Lichess JSONL or JSONL.zst and does not silently substitute material search. A local Stockfish labeling generator is not included in V1. Engine-derived WDL uses the versioned python-chess sf16.1 conversion at assumed ply 30; it is a teacher estimate, not an observed outcome. Soft policy labels use deepest available PVs and a fixed 100-centipawn temperature; they are not winning probabilities.

Train on a CUDA GPU (Colab/Kaggle T4 is a target, not verified here):

```bash
python -m chess_mind.transformer_train --data data/transformer --checkpoint transformer.pt --report run.json --preset tiny --epochs 10 --batch-size 32 --device cuda --seed 42
```

Optional deepest-PV soft policy supervision: add `--soft-policy-weight 0.5`. Training uses AdamW, warmup/cosine scheduling, gradient clipping, and CUDA bf16/fp16 where available. Checkpoints use `torch.load(..., weights_only=True)`; retain only trusted checkpoints. The report records validation metrics, throughput and measured parameter count. The constant-prior baseline is computed from training WDL targets only.

Held-out raw policy/WDL evaluation:

```bash
python -m chess_mind.transformer_eval --data data/transformer --checkpoint transformer.pt --output heldout.json
# Optional teacher-relative ACPL (same fixed node cap per analysis):
python -m chess_mind.transformer_eval --data data/transformer --checkpoint transformer.pt --output heldout_acpl.json --stockfish /path/to/stockfish --stockfish-nodes 10000
```

Prepare a separate held-out Lichess puzzle CSV (do not use a puzzle subset previously used for model selection):

```bash
curl -L https://database.lichess.org/lichess_db_puzzle.csv.zst -o lichess_db_puzzle.csv.zst
python -c "import zstandard; i=open('lichess_db_puzzle.csv.zst','rb'); o=open('lichess_db_puzzle.csv','wb'); zstandard.ZstdDecompressor().copy_stream(i,o); i.close(); o.close()"
python -m chess_mind.transformer_puzzles --checkpoint transformer.pt --csv lichess_db_puzzle.csv --output puzzles.json
```

Puzzle scoring requires exact agreement with the supplied solution line and is not a proof that alternative moves fail. Terminal setup positions and terminal solution steps are excluded from the non-terminal accuracy metric. Puzzles with no remaining non-terminal decision are reported separately. No raw-policy terminal shortcut is used.

For a paired arena, supply an independent text file of valid starting FENs (one per line; no opening book is used during play):

```bash
python -m chess_mind.transformer_arena --checkpoint transformer.pt --openings heldout_openings.fen --material-depth 1 --max-plies 200 --output material_arena.json
python -m chess_mind.transformer_arena --checkpoint transformer.pt --openings heldout_openings.fen --stockfish /path/to/stockfish --stockfish-nodes 10000 --max-plies 200 --output stockfish_arena.json
```

Arena uses paired colors and `claim_draw=True`, reports unfinished separately, and estimates relative Elo uncertainty by paired bootstrap. The raw Transformer is 0-ply; Stockfish and material caps are explicitly different computational budgets. Do not compare those scores as equal-compute architecture results.

Play a trained checkpoint:

```bash
python -m chess_mind.web --checkpoint transformer.pt
python -m chess_mind.uci --checkpoint transformer.pt
# Explicit WDL-value search (depth controlled by GUI or web UI):
python -m chess_mind.web --checkpoint transformer.pt --transformer-mode search
python -m chess_mind.uci --checkpoint transformer.pt --transformer-mode search
# Strongest play: look-ahead that finishes captures and also counts pieces (not pure Transformer)
python -m chess_mind.web --checkpoint transformer.pt --transformer-mode hybrid
# Network only, looking ahead along the moves it suggests itself
python -m chess_mind.web --checkpoint transformer.pt --transformer-mode think
```

Raw mode is 0-ply. Search mode uses the existing alpha-beta engine with a monotonic White-relative WDL utility scaled by 10,000 as an internal proxy; it is not calibrated centipawns. UCI emits WDL and proxy information as info strings rather than claiming a centipawn conversion. Add `--transformer-depth 1` or higher to arena commands for explicit search-backed evaluation; default 0 is raw. Existing classical and NumPy checkpoint paths remain available. The current CI workflow tests tensor shapes, legal masking, test-only overfitting, checkpoint round-trip, data contracts and existing controls; real-data training, GPU throughput, puzzle and arena results are separate experiments. No strength, novelty, calibrated outcome probability or paper-ready claim is established by smoke tests.
