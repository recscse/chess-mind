"""Playable raw-policy adapter for a trained Transformer checkpoint."""
from dataclasses import dataclass
from time import perf_counter
from .transformer_model import load_checkpoint,predict

@dataclass(frozen=True)
class PolicyResult:
    move: object
    score: None
    pv: tuple
    nodes: int
    seconds: float
    wdl: tuple

class TransformerPolicy:
    def __init__(self,path,device='cpu'):
        self.model,self.metadata=load_checkpoint(path,device)
    def choose(self,board):
        start=perf_counter()
        moves,policy,wdl=predict(self.model,board)
        move=moves[int(policy.argmax())]
        return PolicyResult(move,None,(move,),len(moves),perf_counter()-start,tuple(float(x) for x in wdl))
