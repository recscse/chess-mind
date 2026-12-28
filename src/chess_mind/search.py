"""White-relative depth-limited alpha-beta. No mate proof at heuristic leaves."""
from dataclasses import dataclass
from time import perf_counter
import chess

MATE = 100000
VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
          chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

@dataclass(frozen=True)
class Result:
    move: chess.Move | None
    score: int
    pv: tuple
    nodes: int
    seconds: float

class SearchStopped(Exception):
    pass

def rule_draw(board):
    """Repeated position or fifty-move draw below the search root.

    One earlier occurrence is enough: a side that can repeat once can usually
    repeat again, so waiting for the third occurrence notices the draw too late.
    """
    return board.is_repetition(2) or board.is_fifty_moves()

def ordered_moves(board):
    """Captures first, then a fixed order, so results are reproducible."""
    return sorted(board.legal_moves, key=lambda m: (not board.is_capture(m), m.uci()))

def material(board):
    """White-relative piece count in centipawns."""
    return sum(v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK))) for p, v in VALUES.items())

def settle(board, max_ply=8):
    """Play out pending captures and return (white-relative score, resulting board).

    Stops a fixed-depth search from judging a position halfway through a trade.
    Either side may decline to capture. A side in check must answer it, so a
    forced mate inside the exchange is found and scored exactly.
    """
    b = board.copy(stack=False)
    def visit(stand, alpha, beta, ply):
        check = b.is_check()
        if ply >= max_ply:
            return stand, ()
        if check:
            moves, best = list(b.legal_moves), -MATE + ply
        else:
            best = stand
            if best >= beta:
                return best, ()
            moves = list(b.generate_legal_captures())
            alpha = max(alpha, best)
        def gain(m):
            taken = chess.PAWN if b.is_en_passant(m) else b.piece_type_at(m.to_square)
            return (VALUES[taken] if taken else 0) + (VALUES[m.promotion] - VALUES[chess.PAWN] if m.promotion else 0)
        line = ()
        for g, _, m in sorted(((gain(m), -VALUES[b.piece_type_at(m.from_square)], m) for m in moves), key=lambda x: (-x[0], -x[1], x[2].uci())):
            b.push(m)
            score, rest = visit(-stand - g, -beta, -alpha, ply + 1)
            b.pop()
            if -score > best:
                best, line = -score, (m,) + rest
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best, line
    sign = 1 if board.turn else -1
    score, line = visit(sign * material(b), -10**9, 10**9, 0)
    for m in line:
        b.push(m)
    return sign * score, b

def search(board, depth, evaluator=None, should_stop=None, repetition_draws=False):
    if depth < 0:
        raise ValueError('depth must be nonnegative')
    b = board.copy(stack=True)
    nodes = 0
    start = perf_counter()
    def visit(d, alpha, beta, ply):
        nonlocal nodes
        if should_stop is not None and should_stop():
            raise SearchStopped()
        nodes += 1
        outcome = b.outcome(claim_draw=False)
        if outcome is not None:
            return (0 if outcome.winner is None else (MATE-ply if outcome.winner == chess.WHITE else -MATE+ply)), ()
        if repetition_draws and ply and rule_draw(b):
            return 0, ()
        if d == 0:
            return (evaluator(b) if evaluator is not None else sum(VALUES[p.piece_type] * (1 if p.color == chess.WHITE else -1) for p in b.piece_map().values())), ()
        white = b.turn == chess.WHITE
        best = -10**9 if white else 10**9
        pv = ()
        moves = ordered_moves(b)
        for m in moves:
            b.push(m)
            try:
                score, line = visit(d-1, alpha, beta, ply+1)
            finally:
                b.pop()
            if (white and score > best) or (not white and score < best):
                best, pv = score, (m,) + line
            if white: alpha = max(alpha, best)
            else: beta = min(beta, best)
            if alpha >= beta: break
        return best, pv
    score, pv = visit(depth, -10**9, 10**9, 0)
    return Result(pv[0] if pv else None, score, pv, nodes, perf_counter()-start)
