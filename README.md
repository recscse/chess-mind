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

Run `python -m chess_mind.web`, then open http://127.0.0.1:8765. Play as either color against the classical engine, flip the board, toggle 2D/perspective, and inspect live search statistics, legal moves and history. Local only; no hosted multiplayer. A neural checkpoint can be selected at startup. Depth 1–3 is intentionally bounded.

## UCI adapter (experimental)

Launch `python -m chess_mind.uci` from a compatible chess GUI using the Python executable and module arguments, or via a shell launcher. Standard handshake, position history and fixed-depth searches 1–64 are accepted (use small depths for this prototype). Iterative deepening, movetime, basic clock allocation, infinite search and interruptible stop are implemented. Tournament-grade time management remains uncalibrated. UCI scores are side-to-move relative. Run `python -m pytest tests/test_uci.py tests/test_web.py -v` to exercise UCI and web integration. Bare `go` and `go infinite` start indefinite analysis; `stop` returns the last completed legal move or a deterministic legal fallback.

## Verified research status and roadmap

The original [Notion design](https://app.notion.com/p/441f64d7cc62815fbd4ac081b5ad8d3a) is the architectural reference. Exact rules and opponent-aware search are implemented. Experimental dense and CNN value models, data generation, tactical tests, local web play and UCI are implemented. The web interface supports a checkpoint via `python -m chess_mind.web --checkpoint path/to/model.npz`. Models are research checkpoints, not promoted engines.

V3 workflow 51783656110: CNN 4/4 tactical positions vs dense 2/4; test MSE .01153 vs .01007; 20 paired games, 16 completed, CNN score .625 among completed. This is a small diagnostic, not evidence of general strength. V2 and V3 do not establish superiority. The latest full CI run 51783656107 had 55 passing Python 3.10 tests and one failing UCI interruption test; Python 3.12 was cancelled. Do not describe the repository as fully green.

Next acceptance gates:
1. Fix UCI interruption and verify raw protocol and both Python versions.
2. Verify playable web UI with classical and saved CNN checkpoints.
3. Compare material, positional, dense and CNN evaluators using disjoint position families and identical budgets.
4. Expand tactical held-out tests and multiple seeds. Record completed, unfinished and draw outcomes separately.
5. Promote a model only after independent tactical and game benchmarks. Add the original transformer and learned future aggregation only as controlled comparisons.

The current CNN is a small two-convolution scalar value prototype, not the full residual W/D/L network in the design. Search remains explicit; the future ranker is experimental. No novelty, Elo or production strength claim is made.
