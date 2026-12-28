# TM-009: learned opponent reply head

## Hypothesis
The frozen TM-001 board encoder contains useful features for predicting an opponent's legal response. A dedicated policy head, initialized from the parent policy and supervised on Stockfish reply scores, may improve held-out response ranking.

## Architecture
Current board -> frozen Transformer encoder -> legal action features -> dedicated reply policy head -> masked reply distribution.

The head is initialized from TM-001 policy. Only the new head is optimized. The original policy and value head remain unchanged.

## Data
For each sampled root position, enumerate every legal candidate action. For each nonterminal child, ask Stockfish to score every legal reply from the opponent's side-to-move perspective at an equal fixed-node budget. Root train and validation sets are disjoint; generated child hashes must also be disjoint. No test roots are used for training or selection.

## Objective
Soft cross entropy against clipped teacher scores, temperature 100 cp, cap 1000 cp. Legal actions only.

## Selection
Compare against the unmodified parent policy on identical held-out reply positions. Select a candidate only when mean capped regret is strictly lower. Report top-1, top-3 and capped regret. This is a response prediction pilot, not a playing-strength or root-move improvement claim.

## Limits
30 train roots and 10 validation roots are a CPU pilot, not a production-scale dataset. Parent encoder is frozen. No learned future state or root-action aggregation is included. If the head fails to improve, inspect data scale and encoder capacity before integrating it into search.
