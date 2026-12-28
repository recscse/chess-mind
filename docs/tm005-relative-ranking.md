# TM-005 — Relative move ranking

Status: implementation and pilot workflow; results are not assumed. This is an experiment, not a strength claim.

![TM-005 architecture](diagrams/tm005-ranking-architecture.svg)

## Research question

Can fine-tuning the existing policy Transformer on complete legal-move teacher rankings reduce held-out Stockfish move regret versus its unchanged parent? The parent is the TM-001 policy checkpoint. TM-003 action-WDL remains a separate baseline and is not silently replaced.

## Architecture and data flow

1. Exact python-chess state enumerates every legal action, including promotions.
2. Stockfish independently searches each root action at equal node budget, one thread, fixed hash setting.
3. Scores are side-to-move centipawns, with mate encoded at ±100000. These are teacher estimates, not exact game outcomes.
4. Existing Transformer policy logits score every legal action. The existing White-relative WDL head is retained through frozen-parent distillation.
5. Pairwise loss compares moves separated by more than 10 cp after clipping; listwise loss matches a soft distribution over all legal moves.
6. Select checkpoint by validation mean raw teacher regret; compare on independent labels and retain per-position evidence.

## Objectives

For teacher score y and policy logit z, clip y to [-1000,1000] for the training objective. Pairwise loss is softplus(-(z_i-z_j)) for y_i-y_j > 10 cp. Listwise target is softmax(y/100). Both are averaged. WDL distillation uses KL divergence against the frozen parent. Training weights are configurable; defaults are 1 each.

Clipping is a pragmatic pilot decision. It collapses extreme mate scores for training, so tactical mate evaluation must remain separate. Raw regret is reported separately; capped regret clips both scores symmetrically.

## Commands

Install: `python -m pip install -e '.[test,transformer]'`

Generate labels separately for train, validation and test:

```bash
python -m chess_mind.transformer_ranking generate --source data/prepared/train.jsonl --output artifacts/ranking/train.jsonl --engine /usr/games/stockfish --nodes 1000 --limit 300
python -m chess_mind.transformer_ranking generate --source data/prepared/validation.jsonl --output artifacts/ranking/validation.jsonl --engine /usr/games/stockfish --nodes 1000 --limit 100
python -m chess_mind.transformer_ranking generate --source data/prepared/test.jsonl --output artifacts/ranking/test.jsonl --engine /usr/games/stockfish --nodes 1000 --limit 50
python -m chess_mind.transformer_ranking fit --train-path artifacts/ranking/train.jsonl --val-path artifacts/ranking/validation.jsonl --initial artifacts/parent/tm001.pt --best-path artifacts/ranking/best.pt --report artifacts/ranking/train-report.json --epochs 10 --batch-size 32 --device cpu
python -m chess_mind.transformer_ranking_eval --labels-path artifacts/ranking/test.jsonl --parent-path artifacts/parent/tm001.pt --candidate-path artifacts/ranking/best.pt --output artifacts/ranking/comparison.json
```

Use fresh output paths. The generator refuses overwrites and writes labels atomically after complete generation. The trainer refuses existing checkpoint/report paths. The pilot uses 300/100/50 positions, not the planned 10k/1k/1k scale. The larger scale requires runtime measurement and a separate run.

## Label contract

Each JSONL row contains schema, canonical position hash, FEN, all legal UCI moves and integer scores, node budget, score POV and mate convention. Loader rejects duplicate positions, missing or illegal moves, invalid scores, incompatible metadata and terminal positions. Generator records source and label SHA-256 plus engine identity in its returned manifest. Workflow persists this manifest separately.

The prepared source must have disjoint position IDs across train, validation and test. Exact position hashes prevent exact duplicates, but do not guarantee game-family independence when the source lacks game IDs. This is a known limitation of the pilot.

## Evaluation

- Top-1 and top-3 accept any tied teacher optimum.
- Raw regret = best teacher score minus selected teacher score.
- Median raw regret is robust to some outliers but still reflects the mate convention.
- Capped mean regret uses symmetric clipping to ±1000 cp.
- Per-position results, selected moves, legal move counts and checkpoint hashes are retained.
- No playing-strength claim from a 50-position pilot.
- The paired comparison checks the candidate's exact parent checkpoint and rejects byte-identical training/validation label files as test input. Workflow additionally verifies disjoint position IDs.
- Search-node parity applies to teacher labels, not neural inference compute. Arena strength requires separate equal-budget testing.

## Acceptance and promotion

1. Unit tests pass.
2. All legal moves labelled, no duplicate or split overlap.
3. Candidate checkpoint and report generated with hashes.
4. Independent paired test against unchanged parent.
5. Promote only after broader test, tactical suite, repeated seeds and arena evidence. Do not promote solely on training loss.
6. TM-006 learned opponent head is future work, not implemented here.

## Known limitations

- Fixed-node independent root searches are noisy and can have transposition-table/order effects; engine version and settings must be recorded.
- Source positions may not preserve complete repetition history.
- Teacher labels are not ground truth or observed outcomes.
- The parent WDL distillation is not new WDL supervision.
- The initial pilot does not establish novelty, Elo or real-world playing strength.
- Checkpoint loading is limited to trusted artifacts from this repository.
- This experiment keeps the existing policy architecture rather than introducing a new action-value head; the ranking objective acts directly on policy logits.
