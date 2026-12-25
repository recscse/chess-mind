import chess
import pytest
from chess_mind.environment import Game
from chess_mind.search import search, MATE

def test_start_and_encoding():
    g = Game()
    x, meta = g.encode()
    assert len(g.legal_moves()) == 20 and x.shape == (18,8,8)
    assert x[:12].sum() == 32 and x[0,1,4] == 1 and x[6,6,4] == 1
    assert x[5,0,4] == 1 and x[11,7,4] == 1
    assert x[7,6,4] == 0
    g.push('e2e4')
    x, meta = g.encode()
    assert not g.board.turn and x[17,2,4] == 1
    with pytest.raises(ValueError): g.push('e2e3')

def test_special_moves():
    g = Game(chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1'))
    assert chess.Move.from_uci('e1g1') in g.legal_moves()
    g = Game(chess.Board('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1'))
    assert chess.Move.from_uci('e5d6') in g.legal_moves()
    g = Game(chess.Board('4k3/P7/8/8/8/8/8/4K3 w - - 0 1'))
    assert chess.Move.from_uci('a7a8q') in g.legal_moves()

def test_mate_stalemate_and_restore():
    b = chess.Board('7k/5Q2/6K1/8/8/8/8/8 w - - 0 1')
    before = b.fen(), tuple(b.move_stack)
    r = search(b, 1)
    assert r.score == MATE-1 and r.move in b.legal_moves
    assert (b.fen(), tuple(b.move_stack)) == before
    b = chess.Board('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1')
    assert b.is_stalemate() and search(b, 1).score == 0

def test_black_search_and_depth_zero():
    b = chess.Board()
    b.push_uci('e2e4')
    before = b.fen(), tuple(b.move_stack)
    r = search(b, 2)
    assert r.move in b.legal_moves and r.pv[0] == r.move
    assert (b.fen(), tuple(b.move_stack)) == before
    assert search(b, 0).move is None
    with pytest.raises(ValueError): search(b, -1)

def test_metadata_and_draw():
    g = Game()
    for m in ['g1f3','g8f6','f3g1','f6g8'] * 2:
        g.push(m)
    _, meta = g.encode()
    assert len(meta['move_history_uci']) == 8
    assert g.board.is_repetition(3)
    assert g.outcome(claim_draw=True).winner is None
