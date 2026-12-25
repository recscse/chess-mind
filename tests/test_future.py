import chess
import numpy as np
from chess_mind.future import FutureRanker, after, distribution, terminal_value, teacher_scores
import pytest

def test_distribution_and_state():
    b = chess.Board()
    child = after(b, chess.Move.from_uci("e2e4"))
    assert b.fullmove_number == 1 and b.turn
    assert not child.turn
    assert np.isclose(distribution([1, 0], True, .2).sum(), 1)
    assert distribution([1, 0], False, .2)[1] > .99

def test_mate_and_training():
    b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    m = FutureRanker(2, 8)
    move = m.rank(b, True)
    assert after(b, move).is_checkmate()
    assert terminal_value(after(b, move)) == 1
    assert m.rank(after(b, move), True) is None
    w = m.w.copy()
    assert np.isfinite(m.train_group(chess.Board(), depth=1, adversarial=True))
    assert not np.array_equal(w, m.w)


def test_teacher_depth_and_meaningful_targets():
    with pytest.raises(ValueError):
        teacher_scores(chess.Board(), depth=0)
    # White queen can capture a hanging black rook. Kings are far apart.
    board = chess.Board("7k/8/8/8/8/8/r7/Q6K w - - 0 1")
    moves, scores = teacher_scores(board, depth=1)
    assert scores.shape == (len(moves),)
    assert np.ptp(scores) > 0.1
    capture = moves.index(chess.Move.from_uci("a1a2"))
    assert scores[capture] > scores[moves.index(chess.Move.from_uci("a1b1"))]
    assert board.fen() == "7k/8/8/8/8/8/r7/Q6K w - - 0 1"


def test_training_reduces_loss_on_differentiated_position():
    board = chess.Board("7k/8/8/8/8/8/r7/Q6K w - - 0 1")
    model = FutureRanker(seed=7, hidden=8)
    before = model.train_group(board, depth=1, lr=0.0)
    for _ in range(20):
        model.train_group(board, depth=1, lr=0.05)
    after_loss = model.train_group(board, depth=1, lr=0.0)
    assert after_loss < before
