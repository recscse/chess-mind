"""Train TM-002 from a TM-001 checkpoint and separately generated candidate labels."""
import argparse,json,random
from pathlib import Path
import chess,torch
from torch.utils.data import DataLoader
from .transformer_data import iter_jsonl,legal_actions
from .transformer_train import collate,load_rows
from .transformer_model import load_checkpoint
from .transformer_action import ActionTransformer,action_loss,utility

def joined(rows,path):
    labels={}
    for r in iter_jsonl(path):
        if r['position_hash'] in labels:raise ValueError('duplicate labels')
        labels[r['position_hash']]=r['candidate_wdl']
    selected=[r for r in rows if r['position_hash'] in labels]
    if not selected:raise ValueError('no matching labels')
    return [(r,labels[r['position_hash']]) for r in selected]

def batch(items):
    rows,labels=zip(*items);base=collate(rows)
    n=base[3].shape[1];target=torch.zeros(len(rows),n,3);mask=torch.zeros(len(rows),n,dtype=torch.bool)
    for i,(row,label) in enumerate(items):
        moves,_=legal_actions(chess.Board(row['fen']));lookup={m.uci():j for j,m in enumerate(moves)}
        if any(k not in lookup for k in label):raise ValueError('illegal candidate label')
        for k,v in label.items():target[i,lookup[k]]=torch.tensor(v);mask[i,lookup[k]]=True
    return base,target,mask

@torch.no_grad()
def metrics(model,loader,device):
    model.eval();total=correct=0;loss=0.
    for base,target,mask in loader:
        base=[x.to(device) for x in base];target=target.to(device);mask=mask.to(device)
        loss+=action_loss(model,base,target,mask).item()*len(target)
        logits=model.action_values(base[0],base[1],base[2],base[3])
        scores=utility(logits,base[1][:,0].bool()).masked_fill(~mask,float('-inf'))
        expected=(target[:,:,0]-target[:,:,2])*torch.where(base[1][:,0,None].bool(),1.,-1.)
        expected=expected.masked_fill(~mask,float('-inf'))
        correct+=(scores.argmax(-1)==expected.argmax(-1)).sum().item();total+=len(target)
    return {'loss':loss/total,'candidate_top1':correct/total,'positions':total}

def train(data,initial,train_labels,val_labels,output,report,epochs=3,batch_size=32,lr=.0003,seed=42,device='cpu'):
    if epochs<1 or batch_size<1:raise ValueError('invalid training parameters')
    random.seed(seed);torch.manual_seed(seed)
    rows=load_rows(data);base,meta=load_checkpoint(initial,device)
    model=ActionTransformer(base.config).to(device);model.load_state_dict(base.state_dict(),strict=False)
    trainset=joined(rows['train'],train_labels);valset=joined(rows['validation'],val_labels)
    gen=torch.Generator().manual_seed(seed)
    tr=DataLoader(trainset,batch_size=batch_size,shuffle=True,generator=gen,collate_fn=batch)
    va=DataLoader(valset,batch_size=batch_size,collate_fn=batch)
    opt=torch.optim.AdamW(model.parameters(),lr=lr);history=[];best=float('inf')
    for epoch in range(1,epochs+1):
        model.train()
        for b,t,m in tr:
            b=[x.to(device) for x in b];t=t.to(device);m=m.to(device);opt.zero_grad()
            loss=action_loss(model,b,t,m);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        val=metrics(model,va,device);history.append({'epoch':epoch,'validation':val})
        if val['loss']<best:
            best=val['loss']
            torch.save({'kind':'tm002-action-wdl','config':model.config.__dict__,'state_dict':model.state_dict(),
                        'parent':meta,'validation':val},output)
        Path(report).write_text(json.dumps({'history':history,'seed':seed,'train_positions':len(trainset),'validation_positions':len(valset)},indent=2))
    return history

def main():
    p=argparse.ArgumentParser()
    for x in ('data','initial','train-labels','val-labels','output','report'):p.add_argument('--'+x,required=True)
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--lr',type=float,default=.0003);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cpu')
    train(**vars(p.parse_args()))
if __name__=='__main__':main()
