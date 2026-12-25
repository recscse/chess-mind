"""Reproducible small neural-value experiment; no strength claims."""
import argparse
import json
from pathlib import Path
import chess
from .dataset import Config, generate, write_jsonl
from .search import search
from .value import load_checkpoint, compare, features, target, train
import numpy as np

def experiment(out, games=60, holdout_games=12, plies=8, depth=2, epochs=30, seed=42, architecture="dense"):
    if min(games,holdout_games,plies,depth,epochs) < 1:
        raise ValueError("experiment dimensions must be positive")
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    dataset = out/"training.jsonl"
    holdout = out/"holdout.jsonl"
    checkpoint = out/(architecture+".npz")
    write_jsonl(dataset,Config(seed=seed,games=games,max_plies=plies,label_depth=depth))
    write_jsonl(holdout,Config(seed=seed+1001,games=holdout_games,max_plies=plies,label_depth=depth))
    report = train(dataset,checkpoint,epochs=epochs,seed=seed,architecture=architecture)
    model, metadata = load_checkpoint(checkpoint)
    if report != metadata:
        raise RuntimeError("checkpoint metadata mismatch")
    boards, predictions, labels = [],[],[]
    for game in generate(Config(seed=seed+1001,games=holdout_games,max_plies=plies,label_depth=depth)):
        b=chess.Board(game["initial_fen"])
        for pos,uci in zip(game["positions"],game["moves_uci"]):
            label=pos["label"]
            predictions.append(model.evaluate(b))
            labels.append(target(label["score_white_cp"],label["depth"]))
            if pos["ply"] == plies-1:
                boards.append(b.copy(stack=True))
            b.push_uci(uci)
    if not boards or not labels:
        raise RuntimeError("no external evaluation positions")
    y=np.asarray(labels)
    p=np.asarray(predictions)
    comparisons=compare(model,boards,depth=depth)
    result={"architecture":architecture,"protocol":"random_legal_external_seed_v1","config":{"games":games,
            "holdout_games":holdout_games,"plies":plies,"depth":depth,"epochs":epochs,
            "seed":seed,"holdout_seed":seed+1001},"training":report,
            "external":{"positions":len(y),"mse":float(np.mean((p-y)**2)),
                        "zero_mse":float(np.mean(y*y)),"search_positions":len(boards),
                        "same_move":sum(r["classical_move"]==r["neural_move"] for r in comparisons),
                        "classical_nodes":sum(r["classical_nodes"] for r in comparisons),
                        "neural_nodes":sum(r["neural_nodes"] for r in comparisons),
                        "classical_seconds":sum(r["classical_seconds"] for r in comparisons),
                        "neural_seconds":sum(r["neural_seconds"] for r in comparisons)}}
    (out/"report.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result,sort_keys=True))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    p.add_argument("--games",type=int,default=60)
    p.add_argument("--holdout-games",type=int,default=12)
    p.add_argument("--plies",type=int,default=8)
    p.add_argument("--depth",type=int,default=2)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--architecture",choices=("dense","cnn"),default="dense")
    a=p.parse_args()
    experiment(a.output,a.games,a.holdout_games,a.plies,a.depth,a.epochs,a.seed,a.architecture)

if __name__=="__main__":
    main()
