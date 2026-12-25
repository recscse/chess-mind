"""Pairwise candidate ranking and value objectives."""
import argparse,json
from pathlib import Path
import chess
import numpy as np
from .search import search
from .value import ValueNet,features,target,read_dataset,arrays,mse

def candidate_group(board,depth=1):
    if depth<1: raise ValueError("positive depth required")
    if board.outcome(claim_draw=False): return None
    moves=sorted(board.legal_moves,key=lambda m:m.uci())
    if len(moves)<2: return None
    xs=[]; ys=[]
    sign=1 if board.turn else -1
    for move in moves:
        board.push(move)
        try:
            xs.append(features(board))
            ys.append(sign*target(search(board,depth-1).score,depth))
        finally: board.pop()
    return np.stack(xs),np.array(ys)

def pairs(y):
    i,j=np.triu_indices(len(y),1)
    keep=y[i]!=y[j]
    i,j=i[keep],j[keep]
    return i,j,np.sign(y[i]-y[j])

def rank_loss(model,groups,gradient=False):
    grads=[np.zeros_like(p) for p in model.parameters()]
    loss=0.; count=0
    for x,y in groups:
        i,j,s=pairs(y)
        if not len(i): continue
        h,p=model.forward(x)
        z=s*(p[i]-p[j])
        loss+=float(np.logaddexp(0,-z).sum()); count+=len(z)
        if gradient:
            d=-s/(1+np.exp(np.clip(z,-700,700)))
            dy=np.zeros_like(p)
            np.add.at(dy,i,d); np.add.at(dy,j,-d)
            dy*=1-p*p
            grads[2]+=h.T@dy; grads[3]+=dy.sum()
            dh=np.outer(dy,model.v)*(1-h*h)
            grads[0]+=dh.T@x; grads[1]+=dh.sum(axis=0)
    if not count: raise ValueError("no unequal candidate pairs")
    return (loss/count,[g/count for g in grads]) if gradient else loss/count

def groups_from_file(path,split,depth):
    result=[]
    with open(path) as f:
        for line in f:
            game=json.loads(line)
            if game["split"]!=split: continue
            b=chess.Board(game["initial_fen"])
            for move in game["moves_uci"]:
                g=candidate_group(b,depth)
                if g is not None: result.append(g)
                b.push_uci(move)
    return result

def fit(model,x,y,groups,objective,lr=.01,rank_weight=1.):
    if objective not in ("value","ranking","combined"): raise ValueError("unknown objective")
    h,p=model.forward(x)
    value_loss=float(np.mean((p-y)**2))
    dy=2*(p-y)*(1-p*p)/len(y)
    dh=np.outer(dy,model.v)*(1-h*h)
    vg=[dh.T@x,dh.sum(axis=0),h.T@dy,np.array([dy.sum()])]
    rl,rg=rank_loss(model,groups,True)
    weight=0 if objective=="value" else 1 if objective=="ranking" else rank_weight
    for param,v,r in zip(model.parameters(),vg,rg):
        param-=lr*((v if objective!="ranking" else 0)+weight*r)
    return value_loss,rl

def run(dataset,out,epochs=30,lr=.01,hidden=32,seed=42,depth=1,rank_weight=1.):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    data=read_dataset(dataset)
    xt,yt=arrays(data["train"]); xv,yv=arrays(data["validation"])
    gt=groups_from_file(dataset,"train",depth); gv=groups_from_file(dataset,"validation",depth)
    report={}
    for objective in ("value","ranking","combined"):
        model=ValueNet(hidden,seed)
        best=float("inf"); best_params=None; best_epoch=0
        for epoch in range(1,epochs+1):
            fit(model,xt,yt,gt,objective,lr,rank_weight)
            val=(mse(model,xv,yv) if objective=="value" else 0)+(rank_loss(model,gv) if objective!="value" else 0)
            if val<best:
                best=val; best_epoch=epoch; best_params=[p.copy() for p in model.parameters()]
        for p,b in zip(model.parameters(),best_params): p[...]=b
        meta={"feature_version":1,"hidden":hidden,"architecture":"dense","objective":objective,"selected_epoch":best_epoch}
        model.save(out/(objective+".npz"),meta)
        report[objective]={**meta,"validation_value_mse":mse(model,xv,yv),"validation_rank_loss":rank_loss(model,gv)}
    (out/"ranking.json").write_text(json.dumps(report,indent=2,sort_keys=True))
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset"); p.add_argument("out")
    p.add_argument("--epochs",type=int,default=30); p.add_argument("--depth",type=int,default=1)
    a=p.parse_args(); print(json.dumps(run(a.dataset,a.out,a.epochs,depth=a.depth),indent=2))
if __name__=="__main__": main()
