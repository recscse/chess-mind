# Chess Mind architecture v0.2

![Architecture](architecture.svg)

## Research objective
Build a small opponent-aware chess system and measure whether learned evaluation improves search under matched budgets. No novelty or strength claims. No opening book or scripted wins.

## Data contract
Game.encode returns float32 (18,8,8) and metadata. Rows rank 1–8, columns a–h. Channels 0–5 White P/N/B/R/Q/K; 6–11 Black; 12 turn; 13–16 castling WK/WQ/BK/BQ; 17 en passant square. Metadata: FEN, clocks, move history. Preserve board stack for repetition; arbitrary FEN cannot reconstruct it.

## Search
White maximizes, Black minimizes. P=100, N=320, B=330, R=500, Q=900 centipawns. Mate ±100000 adjusted by ply. Automatic draws zero; claimable draws not automatically exercised. Full move stack copied and each simulated move restored. Finite-depth estimates are not forced-mate proofs.

## Candidate models
- CNN: 18 input planes, residual convolution blocks, W/D/L value head.
- Transformer: 64 square tokens plus global state, small embedding and attention blocks.
- Experimental successor aggregation: compare legal futures under alternating max/min; learned aggregation remains a hypothesis, not a replacement for legal rules.

## Training and evaluation
Generate legal positions through self-play and search. Label with deeper search initially; exact tablebase positions when available. Split by game, use held-out tactical cases, compare material alpha-beta, random player, neural value plus search and experimental variants under equal budgets. Record nodes, time, outcomes, calibration, hardware and versions.

## Roadmap
1. Verify rules and terminal interface.
2. Tactical fixtures and baseline benchmarks.
3. Reproducible self-play/search labels.
4. Train value model and evaluate held-out positions.
5. Integrate evaluator, compare games as both colors.
6. Investigate learned future aggregation separately.

## Limitations
No trained model, measured strength, iterative deepening, quiescence, transposition table or time control. Full history required for repetition. Runtime verification pending CI.

## Notion design
[Chess Mind full design and visual reference](https://app.notion.com/p/441f64d7cc62815fbd4ac081b5ad8d3a).
