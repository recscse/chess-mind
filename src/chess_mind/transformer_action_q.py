"""TM-006 explicit bounded side-to-move action-Q head."""
import math
import random
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .transformer_model import ChessTransformer, Config, load_checkpoint, ENCODING_VERSION
from .transformer_action_v3 import atomic_save, atomic_json, digest
from .transformer_ranking import targets, load_labels, collate

KIND = "tm006-action-q-v1"

class ActionQTransformer(ChessTransformer):
    """Shared board encoder and separate scalar Q head, bounded to [-1, 1]."""
    def __init__(self, config=Config()):
        super().__init__(config)
        d = config.d_model
        self.action_q = nn.Sequential(nn.Linear(3*d+d//4,d),nn.GELU(),nn.Linear(d,1))

    def q_values(self,squares,metadata,actions,legal_mask):
        if legal_mask.dtype != torch.bool or legal_mask.shape != actions.shape[:2] or not legal_mask.any(1).all():
            raise ValueError("invalid legal mask")
        x = self.encode(squares,metadata)
        src = actions[:,:,0,None].expand(-1,-1,x.shape[-1])
        dst = actions[:,:,1,None].expand_as(src)
        features = torch.cat((x[:,1:].gather(1,src),x[:,1:].gather(1,dst),
                              x[:,:1].expand(-1,actions.shape[1],-1),
                              self.promotion(actions[:,:,2])),dim=-1)
        return self.action_q(features).squeeze(-1).tanh().masked_fill(~legal_mask,0.)

    @classmethod
    def from_parent(cls,path,device="cpu"):
        parent,_ = load_checkpoint(path,device)
        model = cls(parent.config).to(device)
        result = model.load_state_dict(parent.state_dict(),strict=False)
        if set(result.missing_keys) != {k for k in model.state_dict() if k.startswith("action_q.")} or result.unexpected_keys:
            raise ValueError("parent architecture mismatch")
        return model

def q_loss(pred,scores,mask,cap=1000.,tie_cp=10.,regression_weight=1.,ranking_weight=0.25):
    if not math.isfinite(tie_cp) or tie_cp<0 or any(not math.isfinite(x) or x<0 for x in (regression_weight,ranking_weight)):
        raise ValueError("invalid loss configuration")
    clipped,_ = targets(scores,mask,cap=cap)
    if pred.shape != scores.shape or not torch.isfinite(pred[mask]).all():
        raise ValueError("invalid Q predictions")
    truth = clipped/cap
    regression = F.smooth_l1_loss(pred[mask],truth[mask])
    delta = clipped.unsqueeze(2)-clipped.unsqueeze(1)
    pairs = mask.unsqueeze(2)&mask.unsqueeze(1)&(delta>tie_cp)
    diff = (pred.unsqueeze(2)-pred.unsqueeze(1))*2
    ranking = F.softplus(-diff[pairs]).mean() if pairs.any() else pred[mask].sum()*0
    return regression_weight*regression+ranking_weight*ranking,regression,ranking

@torch.inference_mode()
def metrics(model,rows,device="cpu",batch_size=32,cap=1000.):
    model.eval(); n=top1=top3=0; regret=absolute=0.
    for start in range(0,len(rows),batch_size):
        sq,md,a,m,s = [x.to(device) for x in collate(rows[start:start+batch_size])]
        q = model.q_values(sq,md,a,m)
        clipped,_ = targets(s,m,cap=cap)
        absolute += (q[m]-clipped[m]/cap).abs().sum().item()
        order = q.masked_fill(~m,float("-inf")).argsort(-1,descending=True)
        best = s.masked_fill(~m,float("-inf")).max(-1).values
        chosen = s.gather(1,order[:,:1]).squeeze(1)
        top = s.gather(1,order[:,:3])
        n += len(sq); top1 += (chosen==best).sum().item()
        top3 += ((top==best[:,None]) & m.gather(1,order[:,:3])).any(-1).sum().item()
        regret += (best-chosen).sum().item()
    if not n: raise ValueError("empty evaluation")
    return {"positions":n,"top1":top1/n,"top3":top3/n,"mean_raw_regret_cp":regret/n,
            "mean_normalized_absolute_error":absolute/sum(len(r["moves"]) for r in rows)}

def fit(train_path,val_path,initial,best_path,report,epochs=10,batch_size=32,lr=3e-4,seed=42,device="cpu",cap=1000.):
    if epochs<1 or batch_size<1 or not math.isfinite(lr) or lr<=0 or not math.isfinite(cap) or cap<=0:
        raise ValueError("invalid training configuration")
    if Path(best_path).exists() or Path(report).exists(): raise FileExistsError("choose fresh output paths")
    train,val = load_labels(train_path),load_labels(val_path)
    if {r["position_hash"] for r in train}&{r["position_hash"] for r in val}: raise ValueError("split overlap")
    torch.manual_seed(seed); random.seed(seed)
    if device.startswith("cuda"): torch.cuda.manual_seed_all(seed)
    model = ActionQTransformer.from_parent(initial,device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=lr)
    rng = random.Random(seed); history=[]; best=float("inf")
    signature = {"parent_sha256":digest(initial),"train_sha256":digest(train_path),
                 "validation_sha256":digest(val_path),"seed":seed,"epochs":epochs,"batch_size":batch_size,
                 "lr":lr,"cap":cap,"device":device,"torch":str(torch.__version__)}
    for epoch in range(1,epochs+1):
        model.train(); indices=list(range(len(train))); rng.shuffle(indices); total=0.
        for start in range(0,len(indices),batch_size):
            batch=[train[i] for i in indices[start:start+batch_size]]
            sq,md,a,m,s=[x.to(device) for x in collate(batch)]
            optimizer.zero_grad(set_to_none=True)
            loss,_,_=q_loss(model.q_values(sq,md,a,m),s,m,cap=cap)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step(); total+=loss.item()*len(batch)
        val_metrics=metrics(model,val,device,batch_size,cap)
        history.append({"epoch":epoch,"train_loss":total/len(train),"validation":val_metrics})
        criterion=val_metrics["mean_normalized_absolute_error"]
        if criterion<best:
            best=criterion
            atomic_save(best_path,{"kind":KIND,"encoding_version":ENCODING_VERSION,"config":model.config.__dict__,
                                   "state_dict":model.state_dict(),"signature":signature,"epoch":epoch,"validation":val_metrics})
        atomic_json(report,{"signature":signature,"history":history,"best_validation_normalized_mae":best})
    return history

def load_q(path,device="cpu"):
    obj=torch.load(path,map_location=device,weights_only=True)
    if obj.get("kind")!=KIND or obj.get("encoding_version")!=ENCODING_VERSION: raise ValueError("incompatible TM-006 checkpoint")
    model=ActionQTransformer(Config(**obj["config"])).to(device)
    model.load_state_dict(obj["state_dict"],strict=True)
    return model.eval(),obj

def main():
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("train-path","val-path","initial","best-path","report"): p.add_argument("--"+key,required=True)
    p.add_argument("--epochs",type=int,default=10); p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cpu"); p.add_argument("--cap",type=float,default=1000.)
    print(json.dumps(fit(**vars(p.parse_args()))[-1],indent=2))

if __name__=="__main__": main()
