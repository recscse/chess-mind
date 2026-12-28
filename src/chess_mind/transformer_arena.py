"""Paired color-swapped Transformer raw-policy arena; unfinished excluded from score."""
import argparse,json,math,random
from pathlib import Path
import chess
import chess.engine
from .transformer_agent import TransformerPolicy
from .search import search

def game(neural,opponent,fen,neural_white,max_plies):
    b=chess.Board(fen);plies=0
    while not b.is_game_over(claim_draw=True) and plies<max_plies:
        move=neural(b) if b.turn==neural_white else opponent(b)
        if move not in b.legal_moves:raise ValueError('agent returned illegal move')
        b.push(move);plies+=1
    outcome=b.outcome(claim_draw=True)
    return {'result':None if outcome is None else 'draw' if outcome.winner is None else 'win' if outcome.winner==neural_white else 'loss',
            'plies':plies,'final_fen':b.fen(),'termination':None if outcome is None else outcome.termination.name}

def summary(pairs,seed=42,bootstrap=2000):
    results=[g['result'] for pair in pairs for g in pair];w=results.count('win');d=results.count('draw');l=results.count('loss');u=results.count(None);n=w+d+l
    score=(w+.5*d)/n if n else None
    def elo(p):return 400*math.log10(max(1e-6,p)/max(1e-6,1-p))
    rng=random.Random(seed);est=[]
    for _ in range(bootstrap):
        sample=[pairs[rng.randrange(len(pairs))] for _ in pairs]
        rr=[g['result'] for pair in sample for g in pair if g['result'] is not None]
        if rr:est.append(elo((rr.count('win')+.5*rr.count('draw'))/len(rr)))
    est.sort()
    return {'wins':w,'draws':d,'losses':l,'unfinished':u,'completed':n,'score':score,
            'elo_relative':elo(score) if score is not None else None,
            'paired_bootstrap_95_elo':[est[int(.025*(len(est)-1))],est[int(.975*(len(est)-1))]] if est else None,
            'bootstrap_samples':bootstrap,'draw_policy':'claim_draw=True'}

def run(checkpoint,openings,output,material_depth=1,stockfish=None,stockfish_depth=None,stockfish_nodes=None,stockfish_time=None,max_plies=200,seed=42,transformer_depth=0,transformer_mode='search'):
    if max_plies<1 or material_depth<1 or transformer_depth<0:raise ValueError('invalid limits')
    agent=TransformerPolicy(checkpoint,mode='raw' if transformer_depth==0 else transformer_mode);meta=agent.metadata
    neural=lambda b:agent.choose(b,max(1,transformer_depth)).move
    fens=[line.strip() for line in Path(openings).read_text().splitlines() if line.strip() and not line.startswith('#')]
    if not fens:raise ValueError('provide nonempty held-out opening FEN list')
    engine=None;engine_id=None
    if stockfish:
        if sum(x is not None for x in (stockfish_depth,stockfish_nodes,stockfish_time))!=1:raise ValueError('specify exactly one Stockfish depth, nodes or time cap')
        engine=chess.engine.SimpleEngine.popen_uci(stockfish)
        options={k:v for k,v in {'Threads':1,'Hash':64}.items() if k in engine.options}
        if options:engine.configure(options)
        engine_id=dict(engine.id)
        opponent=lambda b:engine.play(b,chess.engine.Limit(depth=stockfish_depth,nodes=stockfish_nodes,time=stockfish_time)).move
        label='stockfish'
    else:
        opponent=lambda b:search(b,material_depth).move;label='material'
    try:
        pairs=[[game(neural,opponent,fen,True,max_plies),game(neural,opponent,fen,False,max_plies)] for fen in fens]
    finally:
        if engine:engine.quit()
    result={'opponent':label,'openings':len(fens),'max_plies':max_plies,'material_depth':material_depth if not stockfish else None,
            'stockfish_cap':{'depth':stockfish_depth,'nodes':stockfish_nodes,'time':stockfish_time} if stockfish else None,
            'stockfish_id':engine_id,
            'transformer_depth':transformer_depth,'transformer_mode':'raw' if transformer_depth==0 else 'wdl-value search' if transformer_mode=='search' else 'hybrid value and material search' if transformer_mode=='hybrid' else 'neural thinking',
            'metrics':summary(pairs,seed),'pairs':pairs,'checkpoint_metadata':meta}
    Path(output).write_text(json.dumps(result,indent=2));return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--openings',required=True);p.add_argument('--output',required=True)
    p.add_argument('--material-depth',type=int,default=1);p.add_argument('--stockfish');p.add_argument('--stockfish-depth',type=int);p.add_argument('--stockfish-nodes',type=int);p.add_argument('--stockfish-time',type=float);p.add_argument('--max-plies',type=int,default=200);p.add_argument('--seed',type=int,default=42);p.add_argument('--transformer-depth',type=int,default=0);p.add_argument('--transformer-mode',choices=('search','hybrid','think'),default='search')
    print(json.dumps(run(**vars(p.parse_args()))['metrics'],indent=2))

if __name__=='__main__':main()
