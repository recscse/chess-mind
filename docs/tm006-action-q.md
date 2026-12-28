# TM-006 — Explicit action-value Transformer

Status: implementation and pilot workflow committed. No measured result is claimed here.

![TM-006 architecture](diagrams/tm006-action-q-architecture.svg)

## Research question

Can direct scalar action-value supervision improve all-legal move selection over the unchanged TM-001 policy parent on identical Stockfish-labelled positions?

TM-005 fine-tuned policy logits and failed to improve the 50-position pilot: parent top-1 28%, candidate 26%; parent top-3 52%, candidate 50%; capped mean regret 216.06 vs 224.18 cp. This motivates testing an explicit Q head, not claiming that action values are superior.

## Architecture

- Shared existing board Transformer: 64 square tokens plus metadata-conditioned CLS.
- For each legal action, concatenate source-square embedding, destination-square embedding, CLS embedding and promotion embedding.
- New MLP scalar head followed by tanh produces side-to-move Q(s,a) in [-1,1].
- Padding is masked to zero; inference ranks only legal actions.
- Parent weights initialize the shared encoder and existing heads; only the new action-Q head is missing from the parent state dict.
- Existing policy and White-relative WDL heads are retained structurally but are not directly supervised by this pilot.

## Objective

Teacher scores are side-to-move Stockfish centipawn estimates. Clip symmetrically to ±1000 cp and normalize by 1000. Optimize smooth L1 regression plus 0.25 times pairwise softplus ranking loss for pairs separated by more than 10 cp. Regression weight is 1.0. These are pilot hyperparameters, not tuned conclusions.

Q is an approximate bounded utility, not a calibrated win probability, forced-mate proof or game outcome. Clipping deliberately discards distinctions beyond ±1000 cp; tactical mate tests remain necessary.

## Experiment contract

Reuse the exact verified TM-005 train/validation/test label artifact (18026135817), preserving identical 300/100/50 positions and fixed-node teacher labels. Parent is the verified TM-001 checkpoint SHA-256 121506afecb10b208cf06de87152130b17e33a2ba20cb448e824b1166f19808b. Reject overlapping position IDs. Train only train labels, select checkpoint by validation normalized mean absolute error, evaluate test once against unchanged parent.

Metrics: tie-aware top-1 and top-3, mean raw teacher regret, normalized clipped MAE for Q, checkpoint and label hashes. Parent normalized MAE is not reported because policy logits are not scalar Q predictions. Raw regret remains vulnerable to mate outliers; do not interpret it alone.

## Run

Manual workflow: Actions → TM-006 action Q pilot → select feature/tm004-action-evaluation → Run workflow. Defaults: 10 epochs, seed 42, CPU, batch 32, learning rate 0.0003.

Local command:

```bash
python -m chess_mind.transformer_action_q --train-path artifacts/labels/train.jsonl --val-path artifacts/labels/validation.jsonl --initial artifacts/parent/tm001.pt --best-path artifacts/q/best.pt --report artifacts/q/train-report.json --epochs 10 --seed 42 --device cpu
```

Outputs: best.pt, train-report.json, comparison.json. Checkpoint selection is independent of test results.

## Acceptance and limitations

- Tests for masking, bounds, gradients, parent initialization, checkpoint roundtrip and invalid inputs.
- No promotion based on this small pilot. Require broader held-out positions, repeated seeds, tactical suite and equal-budget arena.
- Position-hash split isolation does not guarantee game-family isolation.
- Fixed-node Stockfish estimates are noisy and subject to engine/search settings.
- Existing policy/WDL heads may drift indirectly as the shared encoder changes.
- No learned opponent-response distribution in this version. That is a separate hypothesis and requires explicit reply supervision.
- Trusted checkpoint artifacts only.
