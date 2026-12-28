"""Playable raw-policy adapter for a trained Transformer checkpoint."""
from dataclasses import dataclass
import math
from time import perf_counter
import torch
from .transformer_model import load_checkpoint,predict
from .search import MATE,ordered_moves,search,rule_draw,settle
from .transformer_future import progress_scale,value_white
from .transformer_think import best_line,ranked,think

THINK_STEPS=200  # imagined positions per look-ahead level
MATERIAL_WEIGHT=.5
LEAF_BATCH=8

@dataclass(frozen=True)
class PolicyResult:
    move: object
    score: object
    pv: tuple
    nodes: int
    seconds: float
    wdl: tuple

class TransformerPolicy:
    def __init__(self,path,device='cpu',mode='raw'):
        if mode not in ('raw','search','hybrid','think'):raise ValueError('unknown transformer mode')
        self.model,self.metadata=load_checkpoint(path,device);self.mode=mode
    @torch.inference_mode()
    def evaluate_cp(self,board):
        """Monotonic White-relative WDL utility scaled for existing search.
        This is not calibrated centipawns.
        """
        return self.evaluate_many([board])[0]
    def evaluate_many(self,boards):
        device=next(self.model.parameters()).device
        return [int(round(10000*v)) for v in value_white(self.model,boards,device,batch_size=256)]
    def evaluate_settled(self,boards):
        """Learned value averaged with a piece count, both after pending captures.

        The small value head barely notices a lost piece, so this mode adds an
        exact count. It is a hybrid: do not report it as pure Transformer play.
        """
        settled=[settle(b) for b in boards];device=next(self.model.parameters()).device
        learned=value_white(self.model,[b for _,b in settled],device,batch_size=256)
        out=[]
        for board,(score,quiet),v in zip(boards,settled,learned):
            if abs(score)>MATE//2:value=math.copysign(1,score)
            elif quiet.outcome(claim_draw=False) is not None:value=0.
            else:value=(1-MATERIAL_WEIGHT)*v+MATERIAL_WEIGHT*math.tanh(score/400)*progress_scale(quiet)
            out.append(int(round(10000*value)))
        return out
    def leaf_evaluator(self,evaluate_boards=None):
        """Leaf scores with a per-search cache.

        Alpha-beta often rejects a parent after a few replies, so the first leaf
        is scored alone and its siblings follow in small batches, in search order.
        """
        evaluate_boards=evaluate_boards or self.evaluate_many;cache={};waiting={}
        def evaluate(board):
            key=board.fen()
            if key in cache:return cache[key]
            group=[board]
            if board.move_stack:
                parent=board.copy(stack=1);parent.pop();name=parent.fen()
                if name not in waiting:waiting[name]=None
                else:
                    if waiting[name] is None:
                        waiting[name]=[]
                        for move in reversed(ordered_moves(parent)):
                            child=parent.copy(stack=False);child.push(move);waiting[name].append(child)
                    rest=waiting[name]
                    while rest and len(group)<LEAF_BATCH:
                        child=rest.pop();fen=child.fen()
                        if fen!=key and fen not in cache:group.append(child)
            cache.update(zip((b.fen() for b in group),evaluate_boards(group)))
            return cache[key]
        return evaluate
    def insight(self,board,top=3):
        """White-relative odds and the policy's favourite moves, without search."""
        moves,policy,wdl=predict(self.model,board)
        best=policy.argsort(descending=True)[:top].tolist()
        return {'wdl':wdl.tolist(),'moves':[{'uci':moves[i].uci(),'san':board.san(moves[i]),'p':float(policy[i])} for i in best]}
    def policy_move(self,board,moves,policy,wdl):
        """Best policy move, skipping draws by rule when the mover is ahead."""
        order=[moves[int(i)] for i in policy.argsort(descending=True)]
        if float(wdl[0]-wdl[2])*(1 if board.turn else -1)>0:
            for move in order:
                child=board.copy(stack=True);child.push(move)
                if not rule_draw(child):return move
        return order[0]
    def choose(self,board,depth=1,should_stop=None):
        start=perf_counter()
        moves,policy,wdl=predict(self.model,board)
        if self.mode=='think':
            root=think(self.model,board,THINK_STEPS*depth,should_stop);move,child=ranked(root)[0]
            score=int(round(10000*child.value))*(1 if board.turn else -1)
            return PolicyResult(move,score,best_line(root),root.visits,perf_counter()-start,tuple(float(x) for x in wdl))
        if self.mode!='raw':
            leaves=self.leaf_evaluator(self.evaluate_settled if self.mode=='hybrid' else None)
            result=search(board,depth,evaluator=leaves,should_stop=should_stop,repetition_draws=True)
            return PolicyResult(result.move,result.score,result.pv,result.nodes,perf_counter()-start,tuple(float(x) for x in wdl))
        move=self.policy_move(board,moves,policy,wdl)
        return PolicyResult(move,None,(move,),len(moves),perf_counter()-start,tuple(float(x) for x in wdl))
