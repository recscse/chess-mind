"""Bounded UCI adapter for the classical Chess Mind search."""
import sys
import chess
from .search import MATE, search

def position(tokens):
    if not tokens:
        raise ValueError("missing position")
    if tokens[0] == "startpos":
        board, i = chess.Board(), 1
    elif tokens[0] == "fen":
        if len(tokens) < 7:
            raise ValueError("FEN requires six fields")
        board, i = chess.Board(" ".join(tokens[1:7])), 7
    else:
        raise ValueError("expected startpos or fen")
    if i < len(tokens):
        if tokens[i] != "moves":
            raise ValueError("expected moves")
        for move in tokens[i+1:]:
            board.push_uci(move)
    return board

def main():
    board = chess.Board()
    def emit(message):
        print(message, flush=True)
    for line in sys.stdin:
        tokens = line.split()
        if not tokens:
            continue
        cmd, args = tokens[0], tokens[1:]
        try:
            if cmd == "uci":
                emit("id name Chess Mind")
                emit("id author Chess Mind contributors")
                emit("uciok")
            elif cmd == "isready":
                emit("readyok")
            elif cmd == "ucinewgame":
                board = chess.Board()
            elif cmd == "position":
                board = position(args)
            elif cmd == "go":
                if len(args) != 2 or args[0] != "depth":
                    emit("info string Only go depth N (1-3) is supported")
                    emit("bestmove 0000")
                    continue
                depth = int(args[1])
                if not 1 <= depth <= 3:
                    emit("info string Depth must be between 1 and 3")
                    emit("bestmove 0000")
                    continue
                result = search(board, depth)
                score = result.score if board.turn == chess.WHITE else -result.score
                if abs(score) > MATE - 1000:
                    plies = MATE - abs(score)
                    mate = (plies + 1) // 2
                    if score < 0:
                        mate = -mate
                    score_text = f"mate {mate}"
                else:
                    score_text = f"cp {score}"
                ms = max(1, int(result.seconds * 1000))
                pv = " ".join(m.uci() for m in result.pv)
                emit(f"info depth {depth} score {score_text} nodes {result.nodes} time {ms} nps {result.nodes * 1000 // ms} pv {pv}")
                emit("bestmove " + (result.move.uci() if result.move else "0000"))
            elif cmd == "quit":
                break
            elif cmd == "stop":
                emit("info string Search is synchronous; stop cannot interrupt it")
            elif cmd in ("setoption", "ponderhit"):
                continue
        except (ValueError, IndexError) as exc:
            emit("info string " + str(exc))
            if cmd == "go":
                emit("bestmove 0000")

if __name__ == "__main__":
    main()
