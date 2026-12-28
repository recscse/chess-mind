"""Train Chess Mind Transformer on prepared real teacher data."""
import argparse,hashlib,json,math,os,random,subprocess,time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from dataclasses import replace
from pathlib import Path
import chess
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .transformer_data import encode_state,legal_actions,iter_jsonl,validate_splits
from .transformer_model import ChessTransformer,Config,save_checkpoint

IGNORE=-100  # policy target of value-only rows

def load_rows(root):
    root=Path(root);rows={s:list(iter_jsonl(root/(s+'.jsonl'))) for s in ('train','validation','test')}
    validate_splits(rows)
    if not rows['train'] or not rows['validation']:raise ValueError('train and validation must be nonempty')
    return rows

def collate(rows):
    squares=[];metadata=[];actions=[];targets=[];wdl=[];soft=[]
    for r in rows:
        b=chess.Board(r['fen']);moves,a=legal_actions(b);lookup={m.uci():i for i,m in enumerate(moves)}
        value_only=r.get('value_only',False)
        if not value_only and (len(r['policy'])!=1 or r['policy'][0] not in lookup):raise ValueError('expected one legal best-move label')
        s,g=encode_state(b,r.get('history_available',False),r.get('clocks_known',r.get('history_available',False)));squares.append(s);metadata.append(g);actions.append(a)
        wdl.append(r['wdl'])
        if value_only:targets.append(IGNORE);soft.append([0.]*len(moves));continue
        targets.append(lookup[r['policy'][0]])
        distribution=r.get('policy_soft',{r['policy'][0]:1.})
        if any(m not in lookup for m in distribution) or abs(sum(distribution.values())-1)>1e-5:raise ValueError('invalid soft policy')
        soft.append([distribution.get(m.uci(),0.) for m in moves])
    n=max(map(len,actions));mask=[];padded=[]
    for a in actions:
        mask.append([True]*len(a)+[False]*(n-len(a)));padded.append(a+[(0,0,0)]*(n-len(a)))
    return (torch.tensor(squares),torch.tensor(metadata,dtype=torch.float32),torch.tensor(padded),
            torch.tensor(mask),torch.tensor(targets),torch.tensor(wdl,dtype=torch.float32),
            torch.tensor([q+[0.]*(n-len(q)) for q in soft],dtype=torch.float32))

def losses(model,batch,policy_weight=1.,value_weight=1.,soft_policy_weight=0.):
    sq,meta,a,mask,t,w,q=batch
    if model.training and getattr(model,'loops',0)>1:
        # Every loop must answer, so extra loops refine an answer instead of hiding it.
        parts=[step_loss(logits,v,mask,t,w,q,policy_weight,value_weight,soft_policy_weight) for logits,v in model.forward_steps(sq,meta,a,mask)]
        return (sum(p[0] for p in parts)/len(parts),*parts[-1][1:])
    return step_loss(*model(sq,meta,a,mask),mask,t,w,q,policy_weight,value_weight,soft_policy_weight)

def step_loss(logits,v,mask,t,w,q,policy_weight,value_weight,soft_policy_weight):
    lp=F.cross_entropy(logits,t,ignore_index=IGNORE,reduction='sum')/(t!=IGNORE).sum().clamp_min(1);lv=-(w*F.log_softmax(v,-1)).sum(-1).mean()
    logp=F.log_softmax(logits,-1).masked_fill(~mask,0.)
    soft=-(q*logp).sum(-1).mean()
    return policy_weight*lp+value_weight*lv+soft_policy_weight*soft,lp,lv,logits,v

@torch.inference_mode()
def evaluate(model,loader,device,prior):
    model.eval();n=0;lp=lv=top1=top3=brier=baseline=0.;confidence=[];correct=[]
    for batch in loader:
        batch=[x.to(device) for x in batch];_,p,v,logits,values=losses(model,batch)
        t,w=batch[4:6];k=len(t);n+=k;lp+=p.item()*k;lv+=v.item()*k
        order=logits.argsort(-1,descending=True);top1+=(order[:,0]==t).sum().item()
        top3+=(order[:,:3]==t[:,None]).any(-1).sum().item()
        probs=values.softmax(-1);brier+=((probs-w)**2).sum(-1).sum().item()
        prior_tensor=torch.tensor(prior,device=device).clamp_min(1e-12);baseline+=(-(w*prior_tensor.log()).sum(-1)).sum().item()
        conf,pred=probs.max(-1);confidence.extend(conf.cpu().tolist());correct.extend(w.gather(1,pred[:,None]).squeeze(1).cpu().tolist())
    if not n:raise ValueError('empty evaluation split')
    ece=0.
    for i in range(10):
        ids=[j for j,c in enumerate(confidence) if i/10<=c<(i+1)/10 or (i==9 and c==1)]
        if ids:ece+=len(ids)/n*abs(sum(confidence[j] for j in ids)/len(ids)-sum(correct[j] for j in ids)/len(ids))
    return {'policy_loss':lp/n,'wdl_loss':lv/n,'top1':top1/n,'top3':top3/n,'brier':brier/n,'ece_10':ece,
            'prior_wdl_loss':baseline/n}

def train(data,checkpoint,report,preset='tiny',epochs=10,batch_size=32,lr=3e-4,seed=42,device='auto',warmup=0.1,policy_weight=1.,value_weight=1.,soft_policy_weight=0.,side_relative=False,move_aware=False,loops=0):
    if epochs<1 or batch_size<1 or not 0<=warmup<1:raise ValueError('invalid training configuration')
    random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device='cuda' if device=='auto' and torch.cuda.is_available() else 'cpu' if device=='auto' else device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    rows=load_rows(data);manifest=json.loads((Path(data)/'manifest.json').read_text())
    cfg=replace(Config.preset(preset),side_relative=side_relative,move_aware=move_aware,loops=loops);model=ChessTransformer(cfg).to(device)
    try:revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):revision=None
    gen=torch.Generator().manual_seed(seed)
    train_loader=DataLoader(rows['train'],batch_size=batch_size,shuffle=True,generator=gen,collate_fn=collate)
    val_loader=DataLoader(rows['validation'],batch_size=batch_size,collate_fn=collate)
    prior=[sum(r['wdl'][i] for r in rows['train'])/len(rows['train']) for i in range(3)]
    opt=torch.optim.AdamW(model.parameters(),lr=lr);total=epochs*len(train_loader);warm=int(total*warmup)
    def schedule(step):
        if warm and step<warm:return (step+1)/warm
        return .5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,schedule)
    dtype=torch.bfloat16 if device=='cuda' and torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.cuda.amp.GradScaler(enabled=device=='cuda' and dtype==torch.float16)
    best=float('inf');history=[]
    for epoch in range(1,epochs+1):
        start=time.perf_counter();model.train();seen=0;train_loss=0.
        for batch in train_loader:
            batch=[x.to(device) for x in batch];opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=dtype,enabled=device=='cuda'):
                loss,_,_,_,_=losses(model,batch,policy_weight,value_weight,soft_policy_weight)
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt);scaler.update();sched.step()
            k=len(batch[0]);seen+=k;train_loss+=loss.item()*k
        if device=='cuda':torch.cuda.synchronize()
        seconds=time.perf_counter()-start;val=evaluate(model,val_loader,device,prior)
        entry={'epoch':epoch,'train_loss':train_loss/seen,'validation':val,'seconds':seconds,'positions_per_second':seen/seconds}
        history.append(entry)
        if val['policy_loss']+val['wdl_loss']<best:
            best=val['policy_loss']+val['wdl_loss']
            save_checkpoint(checkpoint,model,{'dataset_sha256':manifest['normalized_sha256'],'metrics':val,'epoch':epoch,'seed':seed,'source_sha256':manifest.get('source_sha256'),
                'training':{'lr':lr,'batch_size':batch_size,'policy_weight':policy_weight,'value_weight':value_weight,'soft_policy_weight':soft_policy_weight}})
        Path(report).write_text(json.dumps({'preset':preset,'parameters':model.parameter_count(),'device':device,'seed':seed,
            'dataset_sha256':manifest['normalized_sha256'],'source_sha256':manifest.get('source_sha256'),
            'config':cfg.__dict__,'training':{'epochs':epochs,'batch_size':batch_size,'lr':lr,'warmup':warmup,'policy_weight':policy_weight,'value_weight':value_weight,'soft_policy_weight':soft_policy_weight},
            'torch_version':torch.__version__,'cuda_device':torch.cuda.get_device_name() if device=='cuda' else None,'git_revision':revision,
            'deterministic_algorithms':True,'history':history,'best_validation_loss':best},indent=2),encoding='utf-8')
    return history

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--report',required=True)
    p.add_argument('--preset',choices=('tiny','small','base'),default='tiny');p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto');p.add_argument('--warmup',type=float,default=.1)
    p.add_argument('--policy-weight',type=float,default=1.);p.add_argument('--value-weight',type=float,default=1.);p.add_argument('--soft-policy-weight',type=float,default=0.)
    p.add_argument('--side-relative',action='store_true',help='show boards from the side to move')
    p.add_argument('--move-aware',action='store_true',help='let attention follow how pieces can move')
    p.add_argument('--loops',type=int,default=0,help='reuse all layers this many times')
    print(json.dumps(train(**vars(p.parse_args()))[-1],indent=2))

if __name__=='__main__':main()
