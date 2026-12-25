import chess
import numpy as np
from chess_mind.future import FutureRanker, after, distribution, terminal_value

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
    assert np.isfinite(m.train_group(chess.Board(), depth=0, adversarial=True))
    assert not np.array_equal(w, m.w)
