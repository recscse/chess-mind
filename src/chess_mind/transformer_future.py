"""TM-007 explicit two-ply opponent-aware inference baselines."""
import math
import chess
import torch
from .search import rule_draw
from .transformer_data import encode_state, legal_actions


def progress_scale(board):
    """Shrink values as the fifty-move draw nears, favouring captures and pawn moves when ahead."""
    return 1.-min(board.halfmove_clock,100)/200.


def aggregate(values, mode="worst", temperature=0.25):
    """Aggregate original-player utilities after all opponent replies."""
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("finite nonempty utilities required")
    if mode == "worst":
        return min(values)
    if mode != "soft_worst" or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("invalid aggregation")
    low = min(values)
    weights = [math.exp(-(v-low)/temperature) for v in values]
    return sum(v*w for v,w in zip(values,weights))/sum(weights)


def terminal_value(board, root_color):
    """Terminal or rule-draw result from the original player's perspective, else None."""
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return 0. if rule_draw(board) else None
    if outcome.winner is None:
        return 0.
    return 1. if outcome.winner == root_color else -1.


@torch.inference_mode()
def value_white(model, boards, device="cpu", batch_size=64):
    """White-relative W-L value for nonterminal leaf boards."""
    model.eval()
    result=[]
    for i in range(0,len(boards),batch_size):
        group=boards[i:i+batch_size]
        encoded=[encode_state(b) for b in group]
        sq=torch.tensor([x[0] for x in encoded],device=device)
        md=torch.tensor([x[1] for x in encoded],dtype=torch.float32,device=device)
        # Value head is independent of action features.
        logits=model.wdl(model.encode(sq,md),md)
        p=logits.softmax(-1)
        result.extend(v*progress_scale(b) for v,b in zip((p[:,0]-p[:,2]).cpu().tolist(),group))
    return result


def score_moves(board, evaluator, mode="worst", temperature=0.25):
    """Enumerate every legal root move and every legal opponent reply.

    No policy pruning. evaluator receives a batch of nonterminal leaf boards
    and returns White-relative values. Input board is never mutated.
    """
    root=board.turn
    if board.is_game_over(claim_draw=False):
        raise ValueError("terminal root")
    candidates=[]
    leaves=[]
    for move in sorted(board.legal_moves,key=lambda m:m.uci()):
        child=board.copy(stack=True)
        child.push(move)
        terminal=terminal_value(child,root)
        if terminal is not None:
            candidates.append((move,terminal,[]))
            continue
        replies=[]
        for reply in sorted(child.legal_moves,key=lambda m:m.uci()):
            leaf=child.copy(stack=True)
            leaf.push(reply)
            exact=terminal_value(leaf,root)
            if exact is None:
                replies.append(len(leaves))
                leaves.append(leaf)
            else:
                replies.append(exact)
        # Tagged references avoid ambiguity between integer indices and floats.
        tagged=[("index",x) if type(x) is int else ("exact",x) for x in replies]
        candidates.append((move,None,tagged))
    predictions=list(evaluator(leaves)) if leaves else []
    if len(predictions)!=len(leaves) or not all(math.isfinite(v) and -1<=v<=1 for v in predictions):
        raise ValueError("evaluator must return one finite [-1,1] value per leaf")
    sign=1. if root==chess.WHITE else -1.
    scores={}
    for move,exact,refs in candidates:
        if exact is not None:
            scores[move]=exact
        else:
            values=[sign*predictions[v] if kind=="index" else v for kind,v in refs]
            scores[move]=aggregate(values,mode,temperature)
    return scores
