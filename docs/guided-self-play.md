# Guided self-play v1

Generate: python -m chess_mind.guided guided.jsonl --games 60 --max-plies 24 --policy-depth 2 --label-depth 2 --exploration-plies 4 --seed 42

After seeded random opening plies, score every legal move using material alpha-beta from its child at policy_depth-1. Choose the best score for the side to move; sample seeded ties within top-k. Labels independently search the root at label_depth. Both players use the same fixed classical policy, not a trained neural model. This is search-guided self-play, not reinforcement learning. Schema v1 is replay-compatible with the existing trainer. Terminal outcomes are automatic; cutoffs are null. Stable game-level splits do not guarantee opening-family isolation. Same seed across random and guided generators is not a matched position set after divergence. Compare dataset hashes, label distributions, tactical accuracy and external common-position performance before drawing conclusions. Opening exploration is uniform random, not a curated opening repertoire. Teacher remains shallow material search. For stronger labels increase depth separately and measure cost.

Each game includes generator version, seed and policy/teacher parameters for provenance. The top-k parameter caps only equally best moves; it does not sample inferior moves. All games share the same policy and no neural checkpoint is used.
