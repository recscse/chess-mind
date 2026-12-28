# Chess Mind: working rules

Extend this repository; do not rebuild it. Explain results to the owner in plain language, bad news included.

## Goal

A small Transformer that learns from limited training, imagines its own moves and the opponent's replies, and picks moves that lead toward winning, from any position and with either colour.

**The network must do the chess thinking.** The owner does not want hand-written evaluation (such as piece counting) or an outside engine choosing moves. Use those only for training labels, for checking, and as controls to beat. Run the UI in `think` mode (the network looks ahead along its own suggested moves) or `raw` (first instinct) unless the owner asks for another mode, and always say which mode is running.

Research question: do learned representations of candidate moves, opponent replies and future consequences beat (a) the direct Transformer policy and (b) classical search, in decision quality or compute? Do not assume yes.

## Verified state (2026-12-28)

- **Results for TM-001 to TM-009 from before commit `5d800cc` are invalid.** Black-to-move labels had the wrong sign. This includes "direct policy is strongest" and the checkpoint starting `121506af`.
- Corrected TM-001 (tiny, run 52326388589): predicts outcomes better than piece counting (cross-entropy 0.676 vs 0.809), top-1 26.6%. It lost 7 and drew 1 of 8 games against Stockfish at 1,000 nodes.
- Side-relative TM-001 (branch run 52330523706): better policy (top-1 28.7%), slightly worse value (cross-entropy 0.702), no significant look-ahead difference (`hybrid` regret 107 vs 97, difference CI -13 to 35). Not promoted.
- `think` mode (side-relative TM-001, 150 labelled positions): mean capped regret 221 raw, 175 with 100 imagined positions, 135 with 400 (difference from raw -86, CI -135 to -40). The network plays better by thinking with its own policy and value. It still undervalues lost pieces.
- The value head hardly notices material: it fails the queen-odds sanity test and gives pieces away.
- Two-ply look-ahead, 150 labelled positions, mean capped regret (lower is better):

  | Leaf score | Regret | Errors of 300+ |
  |---|---:|---:|
  | Network only (`search`) | 210 | 42 |
  | Network after captures settle | 165 | 33 |
  | 50% network, 50% piece count, settled (`hybrid`) | 97 | 13 |
  | Piece count only, settled (control) | 102 | 12 |

  `hybrid` plays better, but **the network has not been shown to add anything over the piece-count control**. Never report `hybrid` as pure Transformer strength. The next model must beat the control.

## Contracts that must not break

- python-chess is the rules authority. Checkmate, stalemate and draws are exact, never predicted.
- WDL output is White-relative: `[White wins, draw, Black wins]`. Lichess `cp`/`mate` are White-relative too. python-chess `PovScore` is side-to-move unless converted. Name the perspective of every new value.
- Call `model.wdl(x, md)`, not `model.value(...)`, so side-relative checkpoints work.
- Training positions have no clocks or history. Use the `encode_state(board)` defaults everywhere: training, evaluation, look-ahead, UCI and web.
- Look-ahead treats a repeated position and the fifty-move rule as draws.
- Splits are by position hash. Split roots before generating descendants.
- PyTorch stays optional. The classical and NumPy engines, UCI and web must keep working.

## Research rules

- One hypothesis per experiment. Compare on identical positions, with bootstrap confidence intervals.
- Tune on train/validation data. Use the test set only for the final check.
- Always include a piece-count control and the parent checkpoint.
- Check labels against fresh Stockfish before training (`transformer_value_check labels`).
- Report regret (mean, median, capped), top-k, git SHA, dataset and checkpoint hashes, seed, and teacher version and nodes.
- Lower training loss is not strength. No Elo claims from a few games. Never invent results; keep negative ones.
- Say which is true: implemented, tested, workflow passed, experiment completed, model improved, or promoted.
- Never overwrite the best checkpoint or promote a model automatically.
- Scale data or model size only after evidence at the current size.

Actual presets: tiny 64 wide, 4 layers, 224,852 parameters; small 192, 6, 2,872,948; base 384, 8, 14,990,308.

## Next steps

1. TM-011 (`docs/tm011.md`): make the network itself play better, then beat the piece-count control.
2. Only then rerun TM-002 to TM-009 on the new parent.
3. Start TM-010 only if a TM-009 reply head beats its parent. Otherwise record the negative result.

## Commands

```
python -m pytest -q
python -m chess_mind.web --checkpoint MODEL.pt --transformer-mode think    # http://127.0.0.1:8765
python -m chess_mind.transformer_arena --checkpoint MODEL.pt --openings OPENINGS.txt --output out.json --transformer-depth 2
```

`OPENINGS.txt` has one FEN per line; `tm001-full.yml` generates one. Set `PYTHONPATH=src` if the package is not installed. Use the pinned python-chess version.

## Compute and git

- Free compute only: GitHub Actions now, Kaggle for larger models. Ask before anything that could cost money.
- Never commit secrets, datasets or checkpoints (`artifacts/` is ignored).
- Push as the `recscse` account. Say plainly when work is on a branch and not on `main`.
- Watch workflows to the end and read their artifacts before calling an experiment complete.
- Finish each cycle with: state, checks run, results, decision, limitations, next step.

Background: [operating guide](https://app.notion.com/p/428f64d7cc6281a59903f9316a78ce02), [design](https://app.notion.com/p/441f64d7cc62815fbd4ac081b5ad8d3a). Where they disagree with this file, this file is newer.
