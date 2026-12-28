"""Playable raw-policy adapter for a trained Transformer checkpoint."""
from dataclasses import dataclass
from time import perf_counter
import torch
from .transformer_model import load_checkpoint,predict
from .search import search,rule_draw
from .transformer_future import value_white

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
        if mode not in ('raw','search'):raise ValueError('unknown transformer mode')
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
    def leaf_evaluator(self):
        """evaluate_cp with a per-search cache.

        Alpha-beta often rejects a parent after one reply, so the first leaf is
        scored alone; a second one triggers a single batch for all its siblings.
        """
        cache={};started=set()
        def evaluate(board):
            key=board.fen()
            if key in cache:return cache[key]
            group=[board]
            if board.move_stack:
                parent=board.copy(stack=1);parent.pop();name=parent.fen()
                if name in started:
                    group=[]
                    for move in parent.legal_moves:
                        child=parent.copy(stack=False);child.push(move)
                        if child.fen() not in cache:group.append(child)
                started.add(name)
            cache.update(zip((b.fen() for b in group),self.evaluate_many(group)))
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
        if self.mode=='search':
            result=search(board,depth,evaluator=self.leaf_evaluator(),should_stop=should_stop,repetition_draws=True)
            return PolicyResult(result.move,result.score,result.pv,result.nodes,perf_counter()-start,tuple(float(x) for x in wdl))
        move=self.policy_move(board,moves,policy,wdl)
        return PolicyResult(move,None,(move,),len(moves),perf_counter()-start,tuple(float(x) for x in wdl))
