# Chess Mind Transformer V1 implementation plan

Goal: add an optional, reproducible PyTorch policy/WDL chess pipeline without changing NumPy controls.

Source spec: user-approved Transformer V1 request and Notion architecture https://app.notion.com/p/441f64d7cc62815fbd4ac081b5ad8d3a

## Global constraints
- Existing environment.py, search.py, value.py, cnn.py, future.py and existing tests are controls; do not overwrite.
- PyTorch optional; real Lichess/Stockfish labels only for training claims.
- White-relative WDL; exact legal moves from python-chess.
- No hidden material fallback, no opening book, no strength or novelty claim without evidence.
- Raw policy evaluation distinct from search-backed evaluation.
- Dataset provenance, deterministic deduplication and zero cross-split canonical position overlap.
- Missing FEN clocks/history explicitly represented; no fabricated metadata.
- CI smoke and GPU real-data experiments distinguished.

## Tasks and gates
1. Data contracts and tests: canonical FEN, deterministic split, Lichess JSONL/.zst, legal candidates, versioned WDL conversion, provenance.
2. Model and tests: square/global tokens, pre-LN attention, candidate policy, WDL, legal masking, checkpoint.
3. Training and tests: minibatch AdamW, warmup/cosine, AMP, clipping, metrics, validation selection, JSON report.
4. Evaluation: held-out policy/WDL, puzzles, arena with explicit caps; separate raw/search.
5. Optional dependency, dedicated CI and docs; preserve existing controls.
6. Integration: web/UCI checkpoint dispatch and raw policy mode.
7. Verify full CI and report remaining gates honestly.

## Rulings
- Candidate-conditioned scoring rather than fixed 4672 action vocabulary: naturally handles underpromotion and future candidate research.
- Lichess evaluation-only FEN clocks and repetition unavailable; explicit masks, not zero-as-observed.
- Engine WDL is a teacher estimate, not an actual outcome probability.
- Terminal policy has no legal action; exact outcome handling belongs outside raw model inference.
- Parameter presets are measured after construction, not promised.
