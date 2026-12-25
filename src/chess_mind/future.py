"""Experimental NumPy shared successor encoder and adversarial reply backup."""
import chess
import numpy as np
from .environment import Game
from .search import search, MATE

def after(board, move):
    b = board.copy(stack=True)
    b.push(move)
    return b

def terminal_value(board):
    o = board.outcome(claim_draw=False)
    if o is None:
        return None
    return 0.0 if o.winner is None else (1.0 if o.winner else -1.0)

def distribution(scores, white, temperature):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    z = (1 if white else -1) * np.asarray(scores) / temperature
    z -= z.max()
    p = np.exp(z)
    return p / p.sum()

def teacher_scores(board, depth=2, scale=400.0):
    """White-relative search targets. Depth counts the root action.
    
    Nonterminal material scores use tanh(cp / scale); terminal mate
    scores map to their sign. This is a ranking target, not a probability.
    """
    if depth < 1:
        raise ValueError("teacher depth must include at least the root action")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    moves = list(board.legal_moves)
    if terminal_value(board) is not None or not moves:
        raise ValueError("teacher requires a nonterminal board with legal moves")
    scores = []
    for move in moves:
        raw = search(after(board, move), depth - 1).score
        scores.append(float(np.sign(raw)) if abs(raw) >= MATE - depth else float(np.tanh(raw / scale)))
    return moves, np.asarray(scores)

class FutureRanker:
    def __init__(self, seed=0, hidden=32):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, .04, (hidden, 1152))
        self.b = np.zeros(hidden)
        self.v = rng.normal(0, .04, hidden)
        self.c = 0.0

    def evaluate(self, board):
        t = terminal_value(board)
        if t is not None:
            return t, None
        x = Game(board).encode()[0].reshape(-1)
        h = np.tanh(self.w @ x + self.b)
        y = np.tanh(self.v @ h + self.c)
        return float(y), (x, h, y)

    def candidate(self, board, move, adversarial=False):
        child = after(board, move)
        if not adversarial or terminal_value(child) is not None:
            return self.evaluate(child)
        replies = [self.evaluate(after(child, m)) for m in child.legal_moves]
        return (max if child.turn else min)(replies, key=lambda a: a[0])

    def rank(self, board, adversarial=False):
        scores = [(m, self.candidate(board, m, adversarial)[0]) for m in board.legal_moves]
        return (max if board.turn else min)(scores, key=lambda a: a[1])[0] if scores else None

    def train_group(self, board, depth=2, adversarial=False, lr=.02, temperature=.25):
        moves, target = teacher_scores(board, depth)
        candidates = [self.candidate(board, m, adversarial) for m in moves]
        p = distribution([s for s, _ in candidates], board.turn, temperature)
        q = distribution(target, board.turn, temperature)
        sign = 1 if board.turn else -1
        gw, gb, gv, gc = np.zeros_like(self.w), np.zeros_like(self.b), np.zeros_like(self.v), 0.
        for coeff, (_, cache) in zip(sign*(p-q)/temperature, candidates):
            if cache is None:
                continue
            x, h, y = cache
            dy = coeff*(1-y*y)
            dh = dy*self.v*(1-h*h)
            gw += np.outer(dh, x)
            gb += dh
            gv += dy*h
            gc += dy
        self.w -= lr*gw
        self.b -= lr*gb
        self.v -= lr*gv
        self.c -= lr*gc
        return -float(np.sum(q*np.log(np.maximum(p, 1e-300))))
