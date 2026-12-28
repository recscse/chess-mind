"""TM-002: action-conditioned WDL using the existing board Transformer."""
import torch
from torch import nn
import torch.nn.functional as F
from .transformer_model import ChessTransformer, Config

class ActionTransformer(ChessTransformer):
    def __init__(self, config=Config()):
        super().__init__(config)
        d=config.d_model
        self.action_wdl=nn.Sequential(nn.Linear(3*d+d//4,d),nn.GELU(),nn.Linear(d,3))

    def action_values(self,squares,metadata,actions,legal_mask):
        x=self.encode(squares,metadata)
        src=actions[:,:,0,None].expand(-1,-1,x.shape[-1])
        dst=actions[:,:,1,None].expand_as(src)
        features=torch.cat((x[:,1:].gather(1,src),x[:,1:].gather(1,dst),
                            x[:,:1].expand(-1,actions.shape[1],-1),
                            self.promotion(actions[:,:,2])),dim=-1)
        return self.white_wdl(self.action_wdl(features),metadata).masked_fill(~legal_mask[:,:,None],0.)

def action_loss(model,batch,candidate_wdl,observed):
    sq,meta,actions,legal,_,_,_=batch
    if observed.shape!=legal.shape or candidate_wdl.shape!=(*legal.shape,3):
        raise ValueError('candidate label shape mismatch')
    if (observed & ~legal).any() or not observed.any():
        raise ValueError('labels must cover at least one legal action')
    target=candidate_wdl[observed]
    if not torch.isfinite(target).all() or (target<0).any() or not torch.allclose(target.sum(-1),torch.ones_like(target[:,0]),atol=1e-5):
        raise ValueError('invalid candidate WDL')
    logits=model.action_values(sq,meta,actions,legal)
    return -(target*F.log_softmax(logits[observed],-1)).sum(-1).mean()

def utility(logits,white_to_move):
    p=logits.softmax(-1)
    white=p[...,0]-p[...,2]
    return torch.where(white_to_move[:,None],white,-white)
