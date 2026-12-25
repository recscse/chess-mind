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
Prototype. Runtime verification depends on CI or a network-enabled Python environment. No measured strength or trained model yet.

## License
MIT. Dependencies have separate licenses.

## Interactive live board

Run `python -m chess_mind.web`, then open http://127.0.0.1:8765. Play as either color against the classical engine, flip the board, toggle 2D/perspective, and inspect live search statistics, legal moves and history. Local only; no hosted multiplayer or neural checkpoint selector. Depth 1–3 is intentionally bounded.

## UCI adapter (experimental)

Launch `python -m chess_mind.uci` from a compatible chess GUI using the Python executable and module arguments, or via a shell launcher. Standard handshake, position history and fixed-depth searches 1–3 are supported. Iterative deepening, movetime, basic clock allocation, infinite search and interruptible stop are implemented. Tournament-grade time management remains uncalibrated. UCI scores are side-to-move relative. Run `python -m pytest tests/test_uci.py -v` to exercise the adapter through python-chess's UCI client.
