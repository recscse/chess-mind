"""Neural thinking: look ahead only along moves the network itself suggests.

Every position is judged by the Transformer: its policy says which moves deserve
thought for the side to move, its WDL head says who is winning. The rules supply
legal moves, checkmate and draws. There is no piece counting and no engine.

Each step walks from the current board to a new position, choosing at every turn,
for us and for the opponent alike, the move that maximises

    Q(move) + C * P(move) * sqrt(visits of position) / (1 + visits of move)

Q is the average result found so far for the side choosing, P the network's
suggestion. The result is passed back up the line with its sign changed at every
turn, because what is good for one side is bad for the other.
"""
import math
from dataclasses import dataclass, field

import torch

from .search import rule_draw
from .transformer_data import encode_state, legal_actions

EXPLORATION = 1.5
BATCH = 8


@dataclass
class Node:
    prior: float = 1.
    visits: int = 0
    total: float = 0.          # sum of results for the side that moved into this node
    exact: float | None = None  # rule result for the side to move here
    children: dict = field(default_factory=dict)

    @property
    def value(self):
        return self.total / self.visits if self.visits else 0.


@torch.inference_mode()
def judge(model, boards):
    """For each board: legal moves, move probabilities, and W-L for the side to move."""
    device = next(model.parameters()).device
    encoded = [encode_state(b) for b in boards]
    legal = [legal_actions(b) for b in boards]
    width = max(len(m) for m, _ in legal)
    logits, wdl = model(
        torch.tensor([e[0] for e in encoded], device=device),
        torch.tensor([e[1] for e in encoded], dtype=torch.float32, device=device),
        torch.tensor([a + [(0, 0, 0)] * (width - len(a)) for _, a in legal], device=device),
        torch.tensor([[True] * len(a) + [False] * (width - len(a)) for _, a in legal], device=device))
    policy, odds = logits.softmax(-1).cpu(), wdl.softmax(-1).cpu()
    return [(moves, policy[i, :len(moves)].tolist(), float(odds[i, 0] - odds[i, 2]) * (1 if b.turn else -1))
            for i, (b, (moves, _)) in enumerate(zip(boards, legal))]


def rule_result(board):
    """Exact result for the side to move, or None while the game continues."""
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        return 0. if outcome.winner is None else -1.
    return 0. if rule_draw(board) else None


def select(node):
    scale = EXPLORATION * math.sqrt(node.visits)
    # An unvisited move is assumed as good as the position has looked so far.
    return max(node.children.items(),
               key=lambda mc: ((mc[1].value if mc[1].visits else -node.value) + scale * mc[1].prior / (1 + mc[1].visits), mc[1].prior))


def think(model, board, steps=200, should_stop=None):
    """Grow a tree of `steps` imagined positions and return its root."""
    model.eval()
    if board.is_game_over(claim_draw=False):
        raise ValueError("terminal position")
    root = Node()
    moves, policy, value = judge(model, [board])[0]
    root.children = {m: Node(p) for m, p in zip(moves, policy)}
    root.visits, root.total = 1, -value
    done = 0
    while done < steps and not (should_stop is not None and should_stop()):
        waiting = []
        for _ in range(min(BATCH, steps - done)):
            node, b, path = root, board.copy(stack=True), [root]
            while node.children:
                move, node = select(node)
                b.push(move)
                path.append(node)
            if node.exact is None and not node.visits:
                node.exact = rule_result(b)
            # Count a provisional loss so the next line in this batch looks elsewhere.
            for n in path:
                n.visits += 1
                n.total -= 1
            waiting.append((path, b))
        fresh = {id(path[-1]): b for path, b in waiting if path[-1].exact is None}
        judged = dict(zip(fresh, judge(model, list(fresh.values())))) if fresh else {}
        for path, _ in waiting:
            leaf = path[-1]
            value = leaf.exact
            if value is None:
                moves, policy, value = judged[id(leaf)]
                if not leaf.children:
                    leaf.children = {m: Node(p) for m, p in zip(moves, policy)}
            for n in reversed(path):
                n.total += 1 - value
                value = -value
        done += len(waiting)
    return root


def ranked(node):
    return sorted(node.children.items(), key=lambda mc: (-mc[1].visits, -mc[1].value, mc[0].uci()))


def best_line(node, limit=8):
    """The moves both sides are expected to play."""
    line = []
    while node.children and len(line) < limit:
        move, node = ranked(node)[0]
        if not node.visits:
            break
        line.append(move)
    return tuple(line)
