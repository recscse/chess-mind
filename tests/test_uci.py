import sys
import subprocess
import threading
import queue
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
            assert final.move in board.legal_moves
        engine.ping()

def test_raw_bare_go_and_immediate_stop():
    """Bare go is emitted by python-chess for an empty Limit."""
    proc = subprocess.Popen([sys.executable, "-u", "-m", "chess_mind.uci"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    lines = queue.Queue()
    def read():
        for line in proc.stdout:
            lines.put(line.strip())
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    def send(line):
        proc.stdin.write(line + "\n")
        proc.stdin.flush()
    def until(prefix):
        while True:
            line = lines.get(timeout=10)
            if line.startswith(prefix):
                return line
    try:
        send("uci")
        until("uciok")
        send("isready")
        until("readyok")
        for command in ("go", "go infinite"):
            send("position startpos")
            send(command)
            send("stop")
            line = until("bestmove")
            assert chess.Move.from_uci(line.split()[1]) in chess.Board().legal_moves
        send("position startpos")
        send("go movetime 1")
        line = until("bestmove")
        assert chess.Move.from_uci(line.split()[1]) in chess.Board().legal_moves
        send("quit")
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()
        proc.stderr.close()
