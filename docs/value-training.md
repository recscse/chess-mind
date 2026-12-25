# Value network baseline v1

The first persistent model is a NumPy tanh MLP, not the proposed CNN/transformer. It isolates training, checkpointing and evaluator integration without adding dependencies. Input: existing 18x8x8 board tensor plus log halfmove/fullmove clocks and two repetition flags. Flags are partial history summaries, not a complete repetition-state encoding.

Generate labeled data and train:

```sh
python -m chess_mind.dataset data.jsonl --seed 42 --games 200 --max-plies 30 --label-depth 2
python -m chess_mind.value data.jsonl model.npz --seed 0 --hidden 32 --epochs 30 --lr .01
```

Requires nonempty labeled training and validation splits. Small datasets may fail explicitly. Checkpoint contains arrays and JSON metadata, feature version, architecture, hyperparameters, selected epoch, split sizes and MSE metrics. Loading rejects incompatible feature versions, shapes and nonfinite weights. Use allow_pickle=False. Best validation epoch is saved; test is reported once after selection. Zero predictor MSE is included as a baseline. Full-batch deterministic gradient descent; memory scales with dataset size. Labels are material-search estimates normalized with tanh(cp/400), exact terminal mate signs, not WDL probabilities. Neural output is white-relative and converted to heuristic cp for search; terminal outcomes still override it.

Use ValueNet.load and compare() to compare classical and neural search at equal depth. Alpha-beta node counts can differ because evaluation changes pruning; report nodes and time separately, never claim equal compute or strength. For honest strength tests use a separately generated, frozen opening-family/tactical holdout, not the test positions repeatedly used for iteration. Dataset game IDs alone do not prevent similar openings across splits. No trained artifact or benchmark result is committed by this change. Do not interpret lower MSE as playing strength. Future work: CNN, stronger teacher, batched streaming, full history representation and controlled node-budget search.
