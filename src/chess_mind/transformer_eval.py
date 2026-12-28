"""Held-out raw policy and WDL evaluation; no search or terminal shortcuts."""
import argparse,json,math
from pathlib import Path
import chess
import chess.engine
import torch
from .transformer_data import iter_jsonl,validate_splits,legal_actions
from .transformer_model import load_checkpoint,predict

def evaluate_positions(model,rows,prior=None):
    n=0;top=[0,0,0];uniform=[0.,0.,0.];wdl_loss=0.;brier=0.;conf=[];acc=[];targets=[]
    for r in rows:
        b=chess.Board(r['fen']);moves,p,w=predict(model,b,clocks_known=r.get('clocks_known',False),history_available=r.get('history_available',False));n+=1
        target=r['policy'][0];order=p.argsort(descending=True)
        for j,k in enumerate((1,3,5)):
            top[j]+=target in {moves[i].uci() for i in order[:k]}
            uniform[j]+=min(k,len(moves))/len(moves)
        y=torch.tensor(r['wdl']);wdl_loss-=float((y*w.clamp_min(1e-12).log()).sum());brier+=float(((w-y)**2).sum())
        conf.append(float(w.max()));acc.append(float(y[int(w.argmax())]));targets.append(r['wdl'])
    if not n:raise ValueError('empty test split')
    if prior is None:raise ValueError('provide training-only WDL prior')
    ece=0.
    for i in range(10):
        ids=[j for j,c in enumerate(conf) if i/10<=c<(i+1)/10 or (i==9 and c==1)]
        if ids:ece+=len(ids)/n*abs(sum(conf[j] for j in ids)/len(ids)-sum(acc[j] for j in ids)/len(ids))
    return {'positions':n,'top1':top[0]/n,'top3':top[1]/n,'top5':top[2]/n,
            'uniform_top1':uniform[0]/n,'uniform_top3':uniform[1]/n,'uniform_top5':uniform[2]/n,
            'wdl_cross_entropy':wdl_loss/n,'prior_cross_entropy':sum(sum(-p*math.log(max(q,1e-12)) for p,q in zip(y,prior)) for y in targets)/n,
            'brier':brier/n,'ece_10':ece}

def queen_odds_sanity(model):
    """Label-independent sign check: the side a queen up must be favoured.

    Held-out metrics share the training label pipeline, so they cannot detect an
    inverted score convention. These positions can.
    """
    results={}
    for favoured in chess.COLORS:
        for turn in chess.COLORS:
            b=chess.Board();b.remove_piece_at(chess.D8 if favoured==chess.WHITE else chess.D1);b.turn=turn
            w=predict(model,b)[2];edge=float(w[0]-w[2])*(1 if favoured==chess.WHITE else -1)
            results[f'{chess.COLOR_NAMES[favoured]}_queen_up_{chess.COLOR_NAMES[turn]}_to_move']=edge
    return {'favoured_side_edge':results,'passed':all(v>0 for v in results.values())}

def stockfish_acpl(model,rows,binary,nodes):
    """Teacher-relative ACPL, fixed node cap per analysis, not match strength."""
    if nodes<1:raise ValueError('nodes must be positive')
    losses=[];skipped=0
    with chess.engine.SimpleEngine.popen_uci(binary) as engine:
        options={k:v for k,v in {'Threads':1,'Hash':64}.items() if k in engine.options}
        if options:engine.configure(options)
        engine_id=dict(engine.id)
        for r in rows:
            b=chess.Board(r['fen']);moves,p,_=predict(model,b,clocks_known=r.get('clocks_known',False),history_available=r.get('history_available',False));chosen=moves[int(p.argmax())]
            best=engine.analyse(b,chess.engine.Limit(nodes=nodes))['score'].pov(b.turn).score()
            played=engine.analyse(b,chess.engine.Limit(nodes=nodes),root_moves=[chosen])['score'].pov(b.turn).score()
            if best is None or played is None:skipped+=1;continue
            losses.append(max(0,best-played))
    return {'acpl':sum(losses)/len(losses) if losses else None,'positions':len(losses),'mate_skipped':skipped,'nodes_per_analysis':nodes,'engine_id':engine_id,'threads':1,'hash_mb':64}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--stockfish');p.add_argument('--stockfish-nodes',type=int,default=10000)
    a=p.parse_args();root=Path(a.data);rows={s:list(iter_jsonl(root/(s+'.jsonl'))) for s in ('train','validation','test')};validate_splits(rows)
    if not rows['train']:raise ValueError('empty training split')
    prior=[sum(r['wdl'][i] for r in rows['train'])/len(rows['train']) for i in range(3)]
    model,meta=load_checkpoint(a.checkpoint)
    result=evaluate_positions(model,rows['test'],prior);result['checkpoint_metadata']=meta;result['queen_odds_sanity']=queen_odds_sanity(model)
    if a.stockfish:result['stockfish_acpl']=stockfish_acpl(model,rows['test'],a.stockfish,a.stockfish_nodes)
    Path(a.output).write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
