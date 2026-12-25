"""Classical versus trained value-network tournament, with held-out openings."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import chess
import chess.pgn
import numpy as np
from .search import search, MATE
from .value import ValueNet, FEATURE_VERSION, features, target, SCALE

def opening(seed):
    b = chess.Board()
    rng = random.Random(seed)
    for _ in range(2):
        b.push(rng.choice(sorted(b.legal_moves, key=lambda m: m.uci())))
    return b

def fit(seed=42, games=64, plies=8, epochs=30, hidden=32):
    """Teacher is depth-two classical search; training openings exclude arena seeds."""
    rows=[]
    for i in range(games):
        b=opening(seed+10000+i)
        for _ in range(plies):
            if b.is_game_over():
                break
            result=search(b,2)
            rows.append((features(b),target(result.score,2)))
            b.push(result.move)
    x=np.stack([r[0] for r in rows])
    y=np.asarray([r[1] for r in rows])
    model=ValueNet(hidden,seed)
    initial=float(np.mean((model.forward(x)[1]-y)**2))
    for _ in range(epochs):
        model.fit_epoch(x,y)
    final=float(np.mean((model.forward(x)[1]-y)**2))
    meta={"feature_version":FEATURE_VERSION,"hidden":hidden,"architecture":"dense",
          "seed":seed,"epochs":epochs,"teacher_depth":2,"positions":len(y),
          "train_mse_before":initial,"train_mse_after":final,
          "label_scale":SCALE,"perspective":"white"}
    return model,meta

def play(model, neural_white, seed, depth=1, max_plies=120):
    b=opening(seed)
    g=chess.pgn.Game()
    g.headers["Event"]="Chess Mind neural vs classical"
    g.headers["White"]="Neural" if neural_white else "Classical"
    g.headers["Black"]="Classical" if neural_white else "Neural"
    g.headers["Seed"]=str(seed)
    node=g
    for m in b.move_stack:
        node=node.add_variation(m)
    for _ in range(max_plies):
        if b.is_game_over(claim_draw=True): break
        neural=b.turn==neural_white
        result=search(b,depth,evaluator=model.evaluate_cp if neural else None)
        if result.move not in b.legal_moves: raise RuntimeError("illegal engine move")
        b.push(result.move)
        node=node.add_variation(result.move)
    outcome=b.outcome(claim_draw=True)
    g.headers["Result"]=b.result(claim_draw=True) if outcome else "*"
    return g

def run(model, games=100, seed=42, depth=1, max_plies=120):
    if games<2 or games%2 or depth<1 or max_plies<1:
        raise ValueError("positive even game count and positive depth/plies required")
    records=[]; wins=draws=losses=unfinished=0
    for i in range(games):
        nw=i%2==0
        g=play(model,nw,seed+i//2,depth,max_plies)
        result=g.headers["Result"]
        if result=="*": unfinished+=1
        elif result=="1/2-1/2": draws+=1
        elif (result=="1-0")==nw: wins+=1
        else: losses+=1
        records.append(g)
    completed=wins+draws+losses
    score=(wins+.5*draws)/completed if completed else None
    return records,{"games":games,"wins":wins,"draws":draws,"losses":losses,
        "unfinished":unfinished,"completed":completed,"neural_score_rate":score,
        "depth":depth,"seed":seed,"max_plies_after_opening":max_plies}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--games",type=int,default=100)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--depth",type=int,default=1)
    p.add_argument("--max-plies",type=int,default=120)
    p.add_argument("--train-games",type=int,default=64)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--output",default="neural-arena")
    a=p.parse_args()
    model,meta=fit(a.seed,a.train_games,epochs=a.epochs)
    prefix=Path(a.output)
    model.save(str(prefix)+".npz",meta)
    records,report=run(model,a.games,a.seed,a.depth,a.max_plies)
    with open(str(prefix)+".pgn","w") as f:
        for g in records: print(g,file=f,end="\n\n")
    report["training"]=meta
    report["checkpoint_sha256"]=hashlib.sha256(Path(str(prefix)+".npz").read_bytes()).hexdigest()
    with open(str(prefix)+".json","w") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
