"""Playable raw-policy adapter for a trained Transformer checkpoint."""
from dataclasses import dataclass
from time import perf_counter
import torch
from .transformer_model import load_checkpoint,predict
from .transformer_data import encode_state
from .search import search,rule_draw
from .transformer_future import progress_scale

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
        device=next(self.model.parameters()).device
        sq,meta=encode_state(board)
        md=torch.tensor([meta],dtype=torch.float32,device=device)
        w=self.model.wdl(self.model.encode(torch.tensor([sq],device=device),md),md).softmax(-1)[0]
        return int(round(10000*float(w[0]-w[2])*progress_scale(board)))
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
            result=search(board,depth,evaluator=self.evaluate_cp,should_stop=should_stop,repetition_draws=True)
            return PolicyResult(result.move,result.score,result.pv,result.nodes,perf_counter()-start,tuple(float(x) for x in wdl))
        move=self.policy_move(board,moves,policy,wdl)
        return PolicyResult(move,None,(move,),len(moves),perf_counter()-start,tuple(float(x) for x in wdl))
