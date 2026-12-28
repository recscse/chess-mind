import pytest
torch = pytest.importorskip("torch")
import chess

from chess_mind.transformer_benchmark import bootstrap_delta, move_metrics, rank_scores, leaf_values
from chess_mind.transformer_model import ChessTransformer, Config


def test_paired_bootstrap_reproducible():
    a = bootstrap_delta([0, 10, -5, 20], seed=42)
    assert a == bootstrap_delta([0, 10, -5, 20], seed=42)
    assert a[0] <= 6.25 <= a[1]


def test_legal_ranking_ties_and_capped_regret():
    board = chess.Board()
    moves = sorted(board.legal_moves, key=lambda m: m.uci())
    scores = {m: 0. for m in moves}
    scores[moves[0]] = 1.
    teacher = {m.uci(): -5000 for m in moves}
    teacher[moves[1].uci()] = 2000
    ranked = rank_scores(scores)
    result = move_metrics(ranked, teacher, 1000)
    assert result["top1"] == 0
    assert result["capped_regret_cp"] == 2000
    assert ranked[1:] == moves[1:]


def test_leaf_values_batching_and_white_perspective():
    torch.manual_seed(1)
    model = ChessTransformer(Config(d_model=16, n_heads=2, n_layers=1, ffn_dim=32, dropout=0))
    boards = [chess.Board(), chess.Board()]
    boards[1].push_uci("e2e4")
    a = leaf_values(model, boards, "cpu", 1)
    b = leaf_values(model, boards, "cpu", 2)
    assert a == pytest.approx(b, abs=1e-6)
    assert all(-1 <= x <= 1 for x in a)
    assert leaf_values(model, [], "cpu", 2) == []


def test_nonfinite_ranking_rejected():
    with pytest.raises(ValueError):
        rank_scores({chess.Move.from_uci("e2e4"): float("nan")})
