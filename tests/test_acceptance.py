"""Phase-0 acceptance fixtures. Scores are white-relative; no opening book."""
import chess
import pytest
from chess_mind.environment import Game
from chess_mind.search import MATE, search

def snapshot(b):
    return (b.fen(en_passant='fen'), tuple(b.move_stack), b.halfmove_clock,
            b.fullmove_number, b.castling_rights, b.ep_square)

@pytest.mark.parametrize('fen,score', [
    ('7k/5Q2/6K1/8/8/8/8/8 w - - 0 1', MATE-1),
    ('8/8/8/8/8/6k1/5q2/7K b - - 0 1', -MATE+1),
])
def test_mate_distance_and_pv(fen, score):
    b = chess.Board(fen)
    before = snapshot(b)
    r = search(b, 1)
    assert r.score == score and r.move == r.pv[0]
    replay = b.copy(stack=True)
    for m in r.pv:
        assert m in replay.legal_moves
        replay.push(m)
    assert replay.is_checkmate()
    assert snapshot(b) == before

def test_forced_mate_in_two():
    b = chess.Board('7k/8/4QK2/8/8/8/8/8 w - - 0 1')
    assert b.is_valid()
    c = b.copy(stack=True)
    c.push_uci('e6e7')
    assert {m.uci() for m in c.legal_moves} == {'h8g8'}
    c.push_uci('h8g8')
    c.push_uci('e7g7')
    assert c.is_checkmate()
    assert search(b, 1).score < MATE-3
    assert search(b, 3).score == MATE-3

def test_poisoned_capture():
    b = chess.Board('q6k/8/8/8/8/8/r7/Q5K1 w - - 0 1')
    poisoned = chess.Move.from_uci('a1a2')
    assert poisoned in b.legal_moves
    c = b.copy(stack=True)
    c.push(poisoned)
    c.push_uci('a8a2')
    assert c.piece_at(chess.A2) == chess.Piece(chess.QUEEN, chess.BLACK)
    r = search(b, 2)
    assert r.move != poisoned and r.score > -900

def test_avoid_stalemate_when_mate_exists():
    b = chess.Board('7k/5K2/6Q1/8/8/8/8/8 w - - 0 1')
    draws = []
    for m in b.legal_moves:
        c = b.copy(stack=True)
        c.push(m)
        if c.is_stalemate():
            draws.append(m)
    assert draws
    r = search(b, 1)
    assert r.move not in draws and r.score == MATE-1

@pytest.mark.parametrize('fen,uci,score', [
    ('4k3/P7/8/8/8/8/8/4K3 w - - 0 1', 'a7a8q', 900),
    ('4k3/8/8/8/8/8/p7/4K3 b - - 0 1', 'a2a1q', -900),
])
def test_promotion(fen, uci, score):
    b = chess.Board(fen)
    r = search(b, 1)
    assert r.move.uci() == uci and r.score == score

def test_repetition_policy_and_restore():
    b = chess.Board()
    cycle = ['g1f3','g8f6','f3g1','f6g8']
    for m in cycle*2:
        b.push_uci(m)
    before = snapshot(b)
    assert b.is_repetition(3) and b.can_claim_threefold_repetition()
    assert b.outcome(claim_draw=False) is None
    assert b.outcome(claim_draw=True).termination == chess.Termination.THREEFOLD_REPETITION
    search(b, 2)
    assert snapshot(b) == before
    for m in cycle*2:
        b.push_uci(m)
    assert b.outcome(claim_draw=False).termination == chess.Termination.FIVEFOLD_REPETITION
    assert search(b, 2).score == 0

def test_move_count_draw_policy():
    b = chess.Board('7k/8/8/8/8/8/8/R6K w - - 100 51')
    assert b.can_claim_fifty_moves()
    assert b.outcome(claim_draw=False) is None
    assert b.outcome(claim_draw=True).termination == chess.Termination.FIFTY_MOVES
    b.halfmove_clock = 150
    assert b.outcome(claim_draw=False).termination == chess.Termination.SEVENTYFIVE_MOVES
    assert search(b, 1).score == 0

def test_castling_en_passant_check_and_restore():
    b = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
    before = snapshot(b)
    for uci, king, rook in [('e1g1', chess.G1, chess.F1), ('e1c1', chess.C1, chess.D1)]:
        m = chess.Move.from_uci(uci)
        assert m in b.legal_moves
        b.push(m)
        assert b.piece_at(king) == chess.Piece(chess.KING, chess.WHITE)
        assert b.piece_at(rook) == chess.Piece(chess.ROOK, chess.WHITE)
        b.pop()
        assert snapshot(b) == before
    ep = chess.Board('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1')
    before = snapshot(ep)
    ep.push_uci('e5d6')
    assert ep.piece_at(chess.D5) is None
    assert ep.piece_at(chess.D6) == chess.Piece(chess.PAWN, chess.WHITE)
    ep.pop()
    assert snapshot(ep) == before
    assert search(ep, 2).move in ep.legal_moves
    assert snapshot(ep) == before
    check = chess.Board('4k3/8/8/8/8/8/4r3/4K3 w - - 0 1')
    assert check.is_check()
    for m in check.legal_moves:
        c = check.copy(stack=True)
        c.push(m)
        assert not c.is_attacked_by(chess.BLACK, c.king(chess.WHITE))

def test_illegal_move_does_not_mutate():
    g = Game()
    before = snapshot(g.board)
    with pytest.raises(ValueError):
        g.push('e2e5')
    assert snapshot(g.board) == before
