# Dataset v1

Generate random legal games (not expert games) and optionally annotate each pre-move position with the existing material alpha-beta search.

```sh
python -m chess_mind.dataset data.jsonl --seed 42 --games 100 --max-plies 80 --label-depth 2
python -m chess_mind.dataset replay.jsonl --seed 42 --games 100 --max-plies 80 --label-depth 2
```

One JSON object per game, one line per object. schema=1, game_id, split, initial_fen, moves_uci, positions, final_fen, termination, result. Positions contain ply, FEN (including literal en-passant target), UCI prefix, clocks and optional label. Labels are white-relative centipawn-like material estimates or exact terminal scores in the engine's mate convention; not calibrated probabilities. Nodes and principal variation are recorded; timing is deliberately excluded for byte reproducibility. A max-plies cutoff is censored, not a draw (null result). Terminal root games contain no pre-move positions.

Splits are stable SHA-256 assignments of seed and game ID (default 80/10/10 intervals); finite small samples may leave a split empty. Split before flattening positions. Game-level split avoids within-game leakage but does not guarantee distinct openings/position families across games. Do not claim independent position-level evaluation from this dataset alone. Use separate curated tactical and opening-family holdouts for strength evaluation. Changing seed or split percentages changes assignment; record command/config with artifacts. Same version, dependencies, config and FEN produce identical output.

Custom initial FEN has no prior move stack: history begins at that FEN; do not use it to reconstruct earlier repetition. Standard-start games retain the full generated prefix, including repetition. Automatic draw policy uses claim_draw=False. Random legal play provides broad baseline coverage but poor strategic quality; stronger self-play, search-guided exploration, endgames and deduplication are separate future sources. Do not train or report strength from random games alone.
