"""Bounded UCI adapter for the classical Chess Mind search."""
import sys
import argparse
import threading
import time
import chess
from .search import MATE, search, SearchStopped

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', help='raw Transformer .pt checkpoint')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--transformer-mode', choices=('raw','search','hybrid','think'), default='raw')
    args = parser.parse_args()
    policy = None
    if args.checkpoint:
        from .transformer_agent import TransformerPolicy
        policy = TransformerPolicy(args.checkpoint, args.device, args.transformer_mode)
    board = chess.Board()
    lock = threading.Lock()
    worker = None
    cancel = None
    def emit(message):
        with lock:
            print(message, flush=True)
    def stop():
        nonlocal worker, cancel
        if worker is not None:
            cancel.set()
            worker.join()
            worker = cancel = None
    def run_search(snapshot, depth, budget, event):
        started = time.monotonic()
        deadline = None if budget is None else started + budget
        legal = sorted(snapshot.legal_moves, key=lambda move: move.uci())
        fallback = legal[0] if legal else None
        best = fallback
        try:
            if policy is not None:
                if not legal:
                    emit('bestmove 0000')
                    return
                result = policy.choose(snapshot, depth, should_stop=lambda: event.is_set() or (deadline is not None and time.monotonic() >= deadline))
                w, draw, loss = result.wdl
                emit(f'info string transformer {policy.mode} WDL white={w:.6f} draw={draw:.6f} black={loss:.6f} time_ms={int(result.seconds*1000)}')
                if result.score is not None: emit(f'info string WDL utility proxy={result.score} nodes={result.nodes}')
                emit('bestmove ' + (result.move.uci() if result.move else fallback.uci()))
                return
            for d in range(1, depth + 1):
                result = search(snapshot, d, should_stop=lambda: event.is_set() or (deadline is not None and time.monotonic() >= deadline))
                if result.move in legal:
                    best = result.move
                score = result.score if snapshot.turn == chess.WHITE else -result.score
                if abs(score) > MATE - 1000:
                    mate = (MATE - abs(score) + 1) // 2
                    score_text = f"mate {mate if score >= 0 else -mate}"
                else:
                    score_text = f"cp {score}"
                ms = max(1, int((time.monotonic() - started) * 1000))
                pv = " ".join(m.uci() for m in result.pv)
                emit(f"info depth {d} score {score_text} nodes {result.nodes} time {ms} nps {result.nodes * 1000 // ms} pv {pv}")
                if event.is_set():
                    break
        except SearchStopped:
            pass
        emit("bestmove " + (best.uci() if best is not None and best in legal else fallback.uci() if fallback is not None else "0000"))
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
                stop()
                board = chess.Board()
            elif cmd == "position":
                stop()
                board = position(args)
            elif cmd == "go":
                stop()
                options = {}
                i = 0
                while i < len(args):
                    if args[i] == "infinite":
                        options["infinite"] = True
                        i += 1
                    else:
                        if i + 1 >= len(args):
                            raise ValueError("missing go value")
                        options[args[i]] = int(args[i+1])
                        i += 2
                allowed = {"depth", "movetime", "wtime", "btime", "winc", "binc", "movestogo", "infinite"}
                if not set(options) <= allowed:
                    raise ValueError("unsupported go option")
                # python-chess Limit() emits bare "go" (no limit tokens).
                # Treat it as indefinite analysis, rather than rejecting a client request.
                if not options:
                    options["infinite"] = True
                depth = options.get("depth", 64)
                if not 1 <= depth <= 64:
                    raise ValueError("depth must be 1-64")
                budget = None
                if "movetime" in options:
                    budget = max(0, options["movetime"] / 1000)
                else:
                    clock = "wtime" if board.turn == chess.WHITE else "btime"
                    inc = "winc" if board.turn == chess.WHITE else "binc"
                    if clock in options:
                        remaining = max(0, options[clock])
                        allocation = remaining / max(1, options.get("movestogo", 30)) + max(0, options.get(inc, 0)) * 0.75
                        budget = max(0, min(allocation, remaining * 0.1) - 20) / 1000
                if budget is None and not options.get("infinite") and "depth" not in options:
                    raise ValueError("go requires a depth, time or infinite")
                cancel = threading.Event()
                worker = threading.Thread(target=run_search, args=(board.copy(stack=True), depth, budget, cancel))
                worker.start()
            elif cmd == "stop":
                stop()
            elif cmd == "quit":
                stop()
                break
            elif cmd in ("setoption", "ponderhit"):
                continue
        except (ValueError, IndexError) as exc:
            emit("info string " + str(exc))
            if cmd == "go":
                emit("bestmove 0000")

if __name__ == "__main__":
    main()
