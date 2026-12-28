import math
import pytest

torch = pytest.importorskip("torch")
import chess
from chess_mind.transformer_future import aggregate, score_moves, terminal_value


def test_worst_and_soft_worst():
    assert aggregate([0.8, -0.5, 0.2]) == -0.5
    assert -0.5 <= aggregate([0.8, -0.5, 0.2], "soft_worst") < 0.2
    assert aggregate([0.3, 0.3], "soft_worst") == pytest.approx(0.3)
    with pytest.raises(ValueError):
        aggregate([float("nan")])


def test_initial_board_all_legal_and_unchanged():
    board = chess.Board()
    fen = board.fen()
    seen = []
    def evaluator(boards):
        seen.extend(boards)
        return [0.2] * len(boards)
    scores = score_moves(board, evaluator)
    assert set(scores) == set(board.legal_moves)
    assert len(scores) == 20
    assert len(seen) == 400
    assert all(v == pytest.approx(0.2) for v in scores.values())
    assert board.fen() == fen
    assert not board.move_stack


def test_black_perspective():
    board = chess.Board()
    board.push_uci("e2e4")
    scores = score_moves(board, lambda boards: [0.4] * len(boards))
    assert all(v == pytest.approx(-0.4) for v in scores.values())


def test_mate_in_one_exact_without_evaluator():
    board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    move = chess.Move.from_uci("f7g7")
    scores = score_moves(board, lambda boards: [0.] * len(boards))
    assert scores[move] == 1.
    board.push(move)
    assert terminal_value(board, chess.WHITE) == 1.


def test_evaluator_contract():
    with pytest.raises(ValueError):
        score_moves(chess.Board(), lambda boards: [])
    with pytest.raises(ValueError):
        score_moves(chess.Board(), lambda boards: [2.] * len(boards))
