"""Held-out value experiment: split by canonical opening position, not by ply."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .neural_arena import opening, run as arena
from .search import search
from .value import ValueNet, features, target, mse

def key(board):
    return " ".join(board.fen().split()[:4])

def groups(seed, count, offset, plies, depth, excluded=None):
    result, seen = [], set(excluded or ())
    i = 0
    while len(result) < count:
        if i >= count * 100:
            raise ValueError("not enough distinct openings")
        b = opening(seed + offset + i)
        i += 1
        k = key(b)
        if k in seen:
            continue
        seen.add(k)
        rows = []
        for _ in range(plies):
            if b.is_game_over():
                break
            s = search(b, depth)
            rows.append((features(b), target(s.score, depth)))
            b.push(s.move)
        if rows:
            result.append((k, rows))
    return result

def arrays(data):
    rows = [r for _, group in data for r in group]
    x, y = zip(*rows)
    return np.stack(x), np.asarray(y)

def experiment(output, seed=42, train_games=128, validation_games=32,
               test_games=32, plies=8, teacher_depth=2, epochs=30, arena_games=100):
    if min(train_games, validation_games, test_games, plies, teacher_depth, epochs) < 1:
        raise ValueError("all sizes must be positive")
    train = groups(seed, train_games, 10000, plies, teacher_depth)
    val = groups(seed, validation_games, 20000, plies, teacher_depth, {k for k,_ in train})
    test = groups(seed, test_games, 30000, plies, teacher_depth,
                  {k for k,_ in train+val})
    xt, yt = arrays(train)
    xv, yv = arrays(val)
    xe, ye = arrays(test)
    model = ValueNet(32, seed)
    initial = mse(model, xv, yv)
    best, best_epoch, params = float("inf"), 0, None
    history = []
    for epoch in range(1, epochs+1):
        model.fit_epoch(xt, yt)
        v = mse(model, xv, yv)
        history.append({"epoch":epoch,"train_mse":mse(model,xt,yt),"validation_mse":v})
        if v < best:
            best, best_epoch = v, epoch
            params = [p.copy() for p in model.parameters()]
    for p, q in zip(model.parameters(), params):
        p[...] = q
    report = {"seed":seed,"architecture":"dense","teacher_depth":teacher_depth,
              "split_unit":"canonical opening (piece placement, side, castling, en passant)",
              "opening_overlap":0,"train_positions":len(yt),"validation_positions":len(yv),
              "test_positions":len(ye),"validation_initial_mse":initial,
              "validation_mse":best,"test_mse":mse(model,xe,ye),
              "test_zero_mse":float(np.mean(ye**2)),"selected_epoch":best_epoch,
              "history":history}
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out/"model.npz"
    from .value import FEATURE_VERSION, SCALE
    model.save(checkpoint, {**report,"feature_version":FEATURE_VERSION,"hidden":32,
                            "label_scale":SCALE,"perspective":"white"})
    report["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if arena_games:
        games, report["arena"] = arena(model,arena_games,seed+40000,1,120)
        with (out/"arena.pgn").open("w") as f:
            for g in games:
                print(g,file=f,end="\n\n")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output",default="experiment-v2")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--train-games",type=int,default=128)
    p.add_argument("--validation-games",type=int,default=32)
    p.add_argument("--test-games",type=int,default=32)
    p.add_argument("--plies",type=int,default=8)
    p.add_argument("--teacher-depth",type=int,default=2)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--arena-games",type=int,default=100)
    print(json.dumps(experiment(**vars(p.parse_args())),indent=2))

if __name__ == "__main__":
    main()
