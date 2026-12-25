import sys
import chess
import chess.engine
from chess_mind.uci import position

def test_position_history():
    b = position("startpos moves e2e4 e7e5 g1f3".split())
    assert b.turn == chess.BLACK
    assert len(b.move_stack) == 3

def test_uci_engine():
    with chess.engine.SimpleEngine.popen_uci([sys.executable, "-m", "chess_mind.uci"], timeout=20) as engine:
        assert engine.id["name"] == "Chess Mind"
        engine.ping()
        board = chess.Board()
        result = engine.play(board, chess.engine.Limit(depth=1))
        assert result.move in board.legal_moves
        board.push(result.move)
        result = engine.play(board, chess.engine.Limit(depth=2))
        assert result.move in board.legal_moves

def test_timed_and_interruptible_search():
    with chess.engine.SimpleEngine.popen_uci([sys.executable, "-m", "chess_mind.uci"], timeout=20) as engine:
        board = chess.Board()
        result = engine.play(board, chess.engine.Limit(time=0.05))
        assert result.move in board.legal_moves
        with engine.analysis(board, chess.engine.Limit()) as analysis:
            next(iter(analysis))
            analysis.stop()
            final = analysis.wait()
            assert final.get("pv", [None])[0] in board.legal_moves
        engine.ping()
