"""Local interactive chess board. Run: python -m chess_mind.web"""
import json
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import urlsplit
import chess
from chess_mind.search import search

ENGINE_EVALUATOR = None
ENGINE_POLICY = None
ENGINE_NAME = 'classical'

def position(moves):
    if not isinstance(moves, list) or len(moves) > 500:
        raise ValueError("invalid move history")
    board = chess.Board()
    for raw in moves:
        if board.is_game_over(claim_draw=False):
            raise ValueError("game already finished")
        move = chess.Move.from_uci(raw)
        if move not in board.legal_moves:
            raise ValueError("illegal move: " + raw)
        board.push(move)
    return board

def state(board, result=None):
    outcome = board.outcome(claim_draw=False)
    return dict(fen=board.fen(), turn="white" if board.turn else "black",
        legal=[m.uci() for m in board.legal_moves],
        history=[m.uci() for m in board.move_stack], evaluator=ENGINE_NAME,
        status=str(outcome.termination.name) if outcome else "playing",
        winner=("white" if outcome.winner else "black") if outcome and outcome.winner is not None else None,
        engine=None if result is None else dict(move=result.move.uci() if result.move else None,
            score=result.score, nodes=result.nodes, seconds=result.seconds,
            pv=[m.uci() for m in result.pv], evaluator=ENGINE_NAME,
            wdl=list(result.wdl) if hasattr(result, 'wdl') else None))

def dispatch(data):
    board = position(data.get("moves", []))
    action = data.get("action", "state")
    if action == "move":
        move = chess.Move.from_uci(data["move"])
        if move not in board.legal_moves:
            raise ValueError("illegal move")
        board.push(move)
    elif action == "engine":
        depth = data.get("depth", 2)
        if type(depth) is not int or not 1 <= depth <= 3:
            raise ValueError("depth must be 1 to 3")
        result = ENGINE_POLICY.choose(board, depth) if ENGINE_POLICY is not None else search(board, depth, evaluator=ENGINE_EVALUATOR)
        if result.move is not None:
            board.push(result.move)
        return state(board, result)
    elif action != "state":
        raise ValueError("unknown action")
    return state(board)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if urlsplit(self.path).path != "/":
            self.send_error(404); return
        body = files("chess_mind").joinpath("web.html").read_bytes()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        if self.path != "/api":
            self.send_error(404); return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 65536: raise ValueError("invalid request size")
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict): raise ValueError("expected object")
            body = json.dumps(dispatch(data)).encode(); code = 200
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            body = json.dumps({"error": str(e)}).encode(); code = 400
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

def configure_engine(checkpoint=None, transformer_mode='raw'):
    """Load a validated checkpoint before serving; None selects classical search."""
    global ENGINE_EVALUATOR, ENGINE_POLICY, ENGINE_NAME
    if checkpoint is None:
        ENGINE_EVALUATOR, ENGINE_POLICY, ENGINE_NAME = None, None, "classical"
        return
    if str(checkpoint).endswith('.pt'):
        from chess_mind.transformer_agent import TransformerPolicy
        ENGINE_POLICY = TransformerPolicy(checkpoint, mode=transformer_mode)
        ENGINE_EVALUATOR, ENGINE_NAME = None, 'transformer raw policy (0-ply)' if transformer_mode == 'raw' else 'transformer WDL-value search (proxy score)'
        return
    ENGINE_POLICY = None
    from chess_mind.value import load_checkpoint
    model, metadata = load_checkpoint(checkpoint)
    ENGINE_EVALUATOR = model.evaluate_cp
    ENGINE_NAME = metadata.get("architecture", "dense") + " neural"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', help='trained .npz value or .pt transformer checkpoint')
    parser.add_argument('--transformer-mode', choices=('raw','search'), default='raw')
    args = parser.parse_args()
    configure_engine(args.checkpoint, args.transformer_mode)
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        print("Chess Mind: http://127.0.0.1:8765", flush=True)
        server.serve_forever()

if __name__ == "__main__":
    main()
