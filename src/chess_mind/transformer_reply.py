"""TM-009 opponent reply policy: train a dedicated legal-response head."""
import argparse
import copy
import json
import math
import random
from pathlib import Path

import chess
import chess.engine
import torch
import torch.nn.functional as F

from .transformer_action_v3 import atomic_json, atomic_save, digest
from .transformer_action_v4 import stockfish_scores
from .transformer_data import encode_state, iter_jsonl, legal_actions, position_hash
from .transformer_model import load_checkpoint


def child_rows(roots, engine, nodes):
    """Each candidate root action produces a separately labelled opponent turn."""
    seen = set()
    rows = []
    for root in roots:
        board = chess.Board(root["fen"])
        for move in sorted(board.legal_moves, key=lambda m: m.uci()):
            child = board.copy()
            child.push(move)
            if child.is_game_over(claim_draw=False):
                continue
            key = position_hash(child)
            if key in seen:
                continue
            seen.add(key)
            scores = stockfish_scores(engine, child, nodes)
            if set(scores) != set(child.legal_moves):
                raise ValueError("incomplete reply labels")
            rows.append({"fen": child.fen(), "position_hash": key,
                         "root_hash": root["position_hash"],
                         "root_move": move.uci(),
                         "scores": {m.uci(): scores[m] for m in sorted(scores, key=lambda m:m.uci())}})
    return rows


def generate(train_roots, val_roots, out, engine_path, nodes=1000, train_limit=30, val_limit=10):
    if min(nodes, train_limit, val_limit) < 1:
        raise ValueError("positive budgets required")
    train_roots, val_roots = train_roots[:train_limit], val_roots[:val_limit]
    if not train_roots or not val_roots:
        raise ValueError("empty root split")
    if {r["position_hash"] for r in train_roots} & {r["position_hash"] for r in val_roots}:
        raise ValueError("root leakage")
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        engine.configure({"Threads":1,"Hash":64})
        train = child_rows(train_roots, engine, nodes)
        val = child_rows(val_roots, engine, nodes)
        identity = engine.id
    if {r["position_hash"] for r in train} & {r["position_hash"] for r in val}:
        raise ValueError("child leakage")
    if not train or not val:
        raise ValueError("no nonterminal reply positions")
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train",train),("validation",val)):
        with (out / (name+".jsonl")).open("x",encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row,sort_keys=True)+"\n")
    return {"teacher":identity,"nodes_per_reply":nodes,"train_positions":len(train),
            "validation_positions":len(val),"scope":"all legal replies after sampled root actions"}


def tensors(rows, device):
    squares, metadata, actions, masks, scores = [], [], [], [], []
    for row in rows:
        board = chess.Board(row["fen"])
        if position_hash(board) != row["position_hash"] or set(row["scores"]) != {m.uci() for m in board.legal_moves}:
            raise ValueError("invalid reply row")
        moves, a = legal_actions(board)
        sq, md = encode_state(board)
        squares.append(sq); metadata.append(md); actions.append(a)
        scores.append([row["scores"][m.uci()] for m in moves])
    n = max(map(len,actions))
    for i in range(len(actions)):
        masks.append([True]*len(actions[i])+[False]*(n-len(actions[i])))
        scores[i] += [0.]*(n-len(scores[i]))
        actions[i] += [(0,0,0)]*(n-len(actions[i]))
    return (torch.tensor(squares,device=device),torch.tensor(metadata,dtype=torch.float32,device=device),
            torch.tensor(actions,device=device),torch.tensor(masks,dtype=torch.bool,device=device),
            torch.tensor(scores,dtype=torch.float32,device=device))


def logits(model, head, sq, md, actions, mask):
    x = model.encode(sq,md)
    src = actions[:,:,0,None].expand(-1,-1,x.shape[-1])
    dst = actions[:,:,1,None].expand_as(src)
    feat = torch.cat((x[:,1:].gather(1,src),x[:,1:].gather(1,dst),
                      x[:,:1].expand(-1,actions.shape[1],-1),
                      model.promotion(actions[:,:,2])),dim=-1)
    return head(feat).squeeze(-1).masked_fill(~mask,float("-inf"))


def loss_fn(pred, scores, mask, temperature=100., cap=1000.):
    if temperature<=0 or cap<=0 or not math.isfinite(temperature+cap):
        raise ValueError("invalid teacher scale")
    target = (scores.clamp(-cap,cap)/temperature).masked_fill(~mask,float("-inf")).softmax(-1)
    logp = F.log_softmax(pred,-1).masked_fill(~mask,0.)
    return -(target*logp).sum(-1).mean()


@torch.inference_mode()
def evaluate(model, head, rows, device="cpu", batch_size=32):
    model.eval(); head.eval(); top1=top3=regret=0.
    for start in range(0,len(rows),batch_size):
        sq,md,a,mask,scores=tensors(rows[start:start+batch_size],device)
        pred=logits(model,head,sq,md,a,mask)
        order=pred.argsort(-1,descending=True)
        best=scores.masked_fill(~mask,float("-inf")).max(-1).values
        chosen=scores.gather(1,order[:,:1]).squeeze(1)
        top=scores.gather(1,order[:,:3])
        top1+=(chosen==best).sum().item()
        top3+=((top==best[:,None])&mask.gather(1,order[:,:3])).any(-1).sum().item()
        regret+=(best.clamp(-1000,1000)-chosen.clamp(-1000,1000)).sum().item()
    n=len(rows)
    return {"positions":n,"top1":top1/n,"top3":top3/n,"mean_capped_regret_cp":regret/n}


def fit(train_path,val_path,parent_path,output,report,epochs=10,batch_size=32,lr=3e-4,seed=42,device="cpu"):
    if min(epochs,batch_size)<1 or not math.isfinite(lr) or lr<=0:
        raise ValueError("invalid training parameters")
    if Path(output).exists() or Path(report).exists():
        raise FileExistsError("fresh output required")
    def read(path):
        with open(path,encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    train,val=read(train_path),read(val_path)
    if not train or not val or {r["position_hash"] for r in train}&{r["position_hash"] for r in val}:
        raise ValueError("empty or overlapping data")
    torch.manual_seed(seed); rng=random.Random(seed)
    model,_=load_checkpoint(parent_path,device)
    for p in model.parameters(): p.requires_grad_(False)
    head=copy.deepcopy(model.policy).to(device).requires_grad_(True)
    opt=torch.optim.AdamW(head.parameters(),lr=lr)
    baseline=evaluate(model,model.policy,val,device,batch_size)
    best=baseline["mean_capped_regret_cp"]; history=[]
    signature={"parent_sha256":digest(parent_path),"train_sha256":digest(train_path),
               "validation_sha256":digest(val_path),"seed":seed,"epochs":epochs,
               "batch_size":batch_size,"lr":lr,"device":device}
    for epoch in range(1,epochs+1):
        head.train(); order=list(range(len(train))); rng.shuffle(order); total=0.
        for start in range(0,len(order),batch_size):
            batch=[train[i] for i in order[start:start+batch_size]]
            sq,md,a,mask,scores=tensors(batch,device)
            with torch.no_grad(): x=model.encode(sq,md)
            src=a[:,:,0,None].expand(-1,-1,x.shape[-1]); dst=a[:,:,1,None].expand_as(src)
            feat=torch.cat((x[:,1:].gather(1,src),x[:,1:].gather(1,dst),
                            x[:,:1].expand(-1,a.shape[1],-1),model.promotion(a[:,:,2])),dim=-1)
            pred=head(feat).squeeze(-1).masked_fill(~mask,float("-inf"))
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(pred,scores,mask); loss.backward(); opt.step()
            total+=loss.item()*len(batch)
        metrics=evaluate(model,head,val,device,batch_size)
        history.append({"epoch":epoch,"train_loss":total/len(train),"validation":metrics})
        if metrics["mean_capped_regret_cp"]<best:
            best=metrics["mean_capped_regret_cp"]
            atomic_save(output,{"kind":"tm009-reply-head-v1","head":head.state_dict(),
                                "signature":signature,"epoch":epoch,"validation":metrics})
        atomic_json(report,{"signature":signature,"baseline":baseline,"history":history,
                            "selected_candidate":Path(output).exists(),
                            "scope":"held-out opponent reply prediction; no root move strength claim"})
    return baseline,history


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    g=sub.add_parser("generate")
    for k in ("train-roots","val-roots","out","engine"): g.add_argument("--"+k,required=True,dest="engine_path" if k=="engine" else k.replace("-","_"))
    g.add_argument("--nodes",type=int,default=1000);g.add_argument("--train-limit",type=int,default=30);g.add_argument("--val-limit",type=int,default=10)
    t=sub.add_parser("train")
    for k in ("train-path","val-path","parent-path","output","report"): t.add_argument("--"+k,required=True,dest=k.replace("-","_"))
    t.add_argument("--epochs",type=int,default=10);t.add_argument("--batch-size",type=int,default=32);t.add_argument("--lr",type=float,default=3e-4);t.add_argument("--seed",type=int,default=42);t.add_argument("--device",default="cpu")
    a=vars(p.parse_args()); cmd=a.pop("cmd")
    if cmd=="generate":
        for k in ("train_roots","val_roots"): a[k]=list(iter_jsonl(a[k]))
        result=generate(**a)
    else:
        result=fit(**a)[-1]
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
