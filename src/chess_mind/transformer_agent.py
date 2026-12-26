"""Playable raw-policy adapter for a trained Transformer checkpoint."""
from dataclasses import dataclass
from time import perf_counter
import torch
from .transformer_model import load_checkpoint,predict
from .transformer_data import encode_state
from .search import search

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
        sq,meta=encode_state(board,history_available=bool(board.move_stack),clocks_known=True)
        x=self.model.encode(torch.tensor([sq],device=device),torch.tensor([meta],dtype=torch.float32,device=device))
        w=self.model.value(x[:,0]).softmax(-1)[0]
        return int(round(10000*float(w[0]-w[2])))
    def choose(self,board,depth=1,should_stop=None):
        start=perf_counter()
        moves,policy,wdl=predict(self.model,board)
        if self.mode=='search':
            result=search(board,depth,evaluator=self.evaluate_cp,should_stop=should_stop)
            return PolicyResult(result.move,result.score,result.pv,result.nodes,perf_counter()-start,tuple(float(x) for x in wdl))
        move=moves[int(policy.argmax())]
        return PolicyResult(move,None,(move,),len(moves),perf_counter()-start,tuple(float(x) for x in wdl))
