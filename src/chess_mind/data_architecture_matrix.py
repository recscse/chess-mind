"""Four-way controlled data-policy x neural-architecture experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import chess
import numpy as np
from .dataset import Config, write_jsonl
from .guided import write_guided
from .value import compare, features, load_checkpoint, target, train

ARCHITECTURES=("dense","cnn")
POLICIES=("random","guided")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def make_dataset(path, policy, config, policy_depth, exploration_plies):
    if policy=="random":
        write_jsonl(path,config)
    elif policy=="guided":
        write_guided(path,config,policy_depth=policy_depth,exploration_plies=exploration_plies)
    else:
        raise ValueError("unknown policy")

def external_rows(path):
    rows=[]
    for line in path.read_text().splitlines():
        game=json.loads(line)
        b=chess.Board(game["initial_fen"])
        for pos,uci in zip(game["positions"],game["moves_uci"]):
            assert pos["fen"]==b.fen(en_passant="fen")
            label=pos["label"]
            rows.append((game["game_id"],pos["ply"],b.copy(stack=True),
                         target(label["score_white_cp"],label["depth"])))
            b.push_uci(uci)
    return rows

def evaluate(model,rows,depth):
    if not rows:
        raise ValueError("empty external evaluation")
    y=np.array([r[3] for r in rows])
    pred=np.array([model.evaluate(r[2]) for r in rows])
    per_game={}
    for game,ply,board,label in rows:
        per_game.setdefault(game,[]).append((model.evaluate(board)-label)**2)
    boards=[r[2] for r in rows if r[1]==max(p[1] for p in rows if p[0]==r[0])]
    comparisons=compare(model,boards,depth=depth)
    return {"positions":len(rows),"games":len(per_game),
            "mse":float(np.mean((pred-y)**2)),"mae":float(np.mean(np.abs(pred-y))),
            "zero_mse":float(np.mean(y*y)),
            "per_game_mse":{g:float(np.mean(v)) for g,v in per_game.items()},
            "search_positions":len(boards),
            "classical_move_agreement":sum(r["classical_move"]==r["neural_move"] for r in comparisons)/len(comparisons),
            "classical_nodes":sum(r["classical_nodes"] for r in comparisons),
            "neural_nodes":sum(r["neural_nodes"] for r in comparisons),
            "classical_seconds":sum(r["classical_seconds"] for r in comparisons),
            "neural_seconds":sum(r["neural_seconds"] for r in comparisons)}

def label_stats(path):
    groups={s:[] for s in ("train","validation","test")}
    for line in path.read_text().splitlines():
        g=json.loads(line)
        groups[g["split"]].extend(target(p["label"]["score_white_cp"],p["label"]["depth"])
                                  for p in g["positions"])
    return {s:{"positions":len(v),"mean":float(np.mean(v)) if v else None,
               "std":float(np.std(v)) if v else None,
               "zero_fraction":float(np.mean(np.asarray(v)==0)) if v else None}
            for s,v in groups.items()}

def matrix(out, games=60, holdout_games=12, plies=16, depth=2,
           epochs=30, seed=42, hidden=32, lr=.01, policy_depth=None,
           exploration_plies=4):
    if min(games,holdout_games,plies,depth,epochs,hidden)<1:
        raise ValueError("positive dimensions required")
    if policy_depth is None:
        policy_depth=depth
    if policy_depth<1 or exploration_plies<0:
        raise ValueError("invalid policy parameters")
    root=Path(out); root.mkdir(parents=True,exist_ok=True)
    training={}
    for policy in POLICIES:
        path=root/(policy+"_train.jsonl")
        make_dataset(path,policy,Config(seed,games,plies,depth),policy_depth,exploration_plies)
        training[policy]=path
    external={}
    for policy in POLICIES:
        path=root/(policy+"_external.jsonl")
        make_dataset(path,policy,Config(seed+1001,holdout_games,plies,depth),policy_depth,exploration_plies)
        external[policy]=(path,external_rows(path))
    cells={}
    for policy in POLICIES:
        for architecture in ARCHITECTURES:
            key=policy+"_"+architecture
            checkpoint=root/(key+".npz")
            fit=train(training[policy],checkpoint,epochs=epochs,lr=lr,hidden=hidden,
                      seed=seed,architecture=architecture)
            model,metadata=load_checkpoint(checkpoint)
            if metadata!=fit:
                raise RuntimeError("checkpoint metadata mismatch")
            cells[key]={"training":fit,"external":{p:evaluate(model,rows,depth)
                        for p,(_,rows) in external.items()}}
    for policy in POLICIES:
        if cells[policy+"_dense"]["training"]["dataset_sha256"]!=cells[policy+"_cnn"]["training"]["dataset_sha256"]:
            raise RuntimeError("architecture datasets differ")
    effects={}
    for holdout in POLICIES:
        effects[holdout]={}
        for architecture in ARCHITECTURES:
            a=cells["random_"+architecture]["external"][holdout]
            b=cells["guided_"+architecture]["external"][holdout]
            effects[holdout][architecture]={"guided_minus_random_mse":b["mse"]-a["mse"],
                "paired_game_delta":{g:b["per_game_mse"][g]-a["per_game_mse"][g] for g in a["per_game_mse"]}}
    report={"protocol":"data_policy_architecture_matrix_v1",
            "config":{"games":games,"holdout_games":holdout_games,"plies":plies,"teacher_depth":depth,
                      "policy_depth":policy_depth,"exploration_plies":exploration_plies,
                      "epochs":epochs,"seed":seed,"external_seed":seed+1001,"hidden":hidden,"lr":lr},
            "datasets":{p:{"sha256":digest(path),"labels":label_stats(path)} for p,path in training.items()},
            "external_datasets":{p:{"sha256":digest(path),"positions":len(rows)} for p,(path,rows) in external.items()},
            "cells":cells,"paired_effects":effects,
            "limitations":["single seed","shared starting position","game split not opening-family split",
                           "teacher agreement not playing strength","same epochs not equal compute"]}
    (root/"matrix.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,sort_keys=True))
    return report

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    for name,default in (("games",60),("holdout-games",12),("plies",16),("depth",2),
                         ("epochs",30),("seed",42),("hidden",32),("exploration-plies",4)):
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--policy-depth",type=int)
    p.add_argument("--lr",type=float,default=.01)
    a=vars(p.parse_args(argv)); out=a.pop("output")
    matrix(out,**{k.replace("-","_"):v for k,v in a.items()})

if __name__=="__main__":
    main()
