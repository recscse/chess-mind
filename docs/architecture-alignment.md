# Architecture alignment register

Source: [Notion design v0.1/v0.2](https://app.notion.com/p/441f64d7cc62815fbd4ac081b5ad8d3a). This register tracks implementation evidence, not stale Notion progress checkboxes. Scope: standard chess; no scripted play.

| Contract | Source | Evidence / acceptance gate | Status |
|---|---|---|---|
| Exact legal transitions, 18 planes, separate clocks/history | environment.py, tests/test_core.py | Initial 20 moves, special moves, terminal/draw policy and restoration; expand independent edge cases | Partial |
| White-relative minimax, terminal precedence, PV | search.py, tests/test_core.py | Mate distance, both colors, unchanged board; tactical suite and full games required | Partial |
| Strong classical baseline | search.py | Material alpha-beta exists; quiescence, iterative deepening, TT and time control absent | Open |
| Learned evaluator | future.py | Dense NumPy scalar evaluator, not CNN/transformer/WDL; no checkpoint or held-out strength evidence | Experimental |
| Opponent-aware future comparison | future.py | Hard min/max over replies; not learned aggregation | Experimental |
| Reproducible training data | benchmark.py | Two hand-authored train and two eval smoke positions; not representative | Open |
| Controlled evaluation | benchmark.py | CI smoke only; equal-budget games, calibration, neural eval counts and latency pending | Open |
| Terminal UI | __main__.py | Existing CLI; full-game acceptance as both colors pending | Partial |

## Decisions and boundaries
- Preserve exact environment and classical baseline as independent controls.
- Keep future.py as experiment; do not call it final architecture or claim strength/novelty.
- Neural input excludes clocks/history although environment retains them. Add explicit history-sensitive features before claiming complete neural state.
- Search uses automatic outcomes (claim_draw=False); claimable draws are not automatically taken. Tests distinguish threefold/fivefold and fifty/seventy-five move rules.
- Search labels are estimates, not ground truth; mate distance uses white-relative ±100000 minus/plus ply.
- Passing CI means regression checks passed, not that the acceptance gate is complete.

## Next gates
1. Expand tactical and rule fixtures; verify CI before data generation.
2. Generate seeded legal games with initial FEN and UCI history, split by game/family; record label depth, nodes and provenance.
3. Add checkpoint persistence and reproducible training settings.
4. Inject learned evaluator into alpha-beta without overriding terminal outcomes.
5. Compare material, direct neural, neural search and opponent backup at disclosed budgets; run games as both colors and profile.
6. Compare tiny CNN and transformer after baseline/data gates; investigate learned aggregation separately.

Update this register with commit, test and experiment evidence when gates change. No progress percentage or strength claim without measurements.
