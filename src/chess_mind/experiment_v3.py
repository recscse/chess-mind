"""V3: positional teacher, tactical probes, and paired dense/CNN arena."""
import argparse
import json
from pathlib import Path
import chess
import chess.pgn
import numpy as np
from .search import search, VALUES
from .value import ValueNet, features, target, mse, FEATURE_VERSION, SCALE
from .cnn import ConvValueNet
from .neural_arena import opening
from .experiment_v2 import key

def positional(b):
    """White-relative centipawns: material, center, activity, pawn structure, king shelter."""
    score = 0
    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color else -1
        for square, piece in b.piece_map().items():
            if piece.color != color:
                continue
            file, rank = chess.square_file(square), chess.square_rank(square)
            center = 7 - (abs(2*file-7) + abs(2*rank-7))
            value = VALUES[piece.piece_type]
            if piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                value += 4*center + 2*len(b.attacks(square))
            elif piece.piece_type in (chess.ROOK, chess.QUEEN):
                value += len(b.attacks(square))
            elif piece.piece_type == chess.PAWN:
                value += 2*center
                pawns = b.pieces(chess.PAWN,color)
                same = sum(chess.square_file(s)==file for s in pawns)
                adjacent = any(abs(chess.square_file(s)-file)==1 for s in pawns)
                if same>1: value -= 12
                if not adjacent: value -= 8
                ahead = lambda s: (chess.square_rank(s)-rank)*(1 if color else -1)>0
                if not any(abs(chess.square_file(s)-file)<=1 and ahead(s)
                           for s in b.pieces(chess.PAWN,not color)):
                    value += 8*(rank if color else 7-rank)
            elif piece.piece_type == chess.KING:
                forward = 1 if color else -1
                for df in (-1,0,1):
                    f,r=file+df,rank+forward
                    if 0<=f<8 and 0<=r<8 and chess.square(f,r) in b.pieces(chess.PAWN,color):
                        value += 8
            score += sign*value
    return score

TACTICS = (
    ("capture rook","6k1/8/8/8/8/8/r7/Q6K w - - 0 1","a1a2"),
    ("black captures rook","q6k/R7/8/8/8/8/8/6K1 b - - 0 1","a8a7"),
    ("white mate in one","7k/8/5KQ1/8/8/8/8/8 w - - 0 1","g6g7"),
    ("black mate in one","8/8/8/8/8/5kq1/8/7K b - - 0 1","g3g2"),
)

def tactical(evaluator, depth=1):
    rows=[]
    for name,fen,move in TACTICS:
        b=chess.Board(fen)
        if not b.is_valid() or chess.Move.from_uci(move) not in b.legal_moves:
            raise ValueError("invalid tactical case: " + name)
        chosen=search(b,depth,evaluator=evaluator).move
        rows.append({"name":name,"expected":move,"chosen":chosen.uci(),"correct":chosen.uci()==move})
    return {"correct":sum(r["correct"] for r in rows),"total":len(rows),"positions":rows}

def dataset(seed, games, plies, depth):
    seen=set()
    def split(offset):
        rows=[]; i=0
        while len(rows)<games*plies:
            if i>=games*100: raise ValueError("insufficient unique openings")
            b=opening(seed+offset+i); i+=1
            k=key(b)
            if k in seen: continue
            seen.add(k)
            for _ in range(plies):
                if b.is_game_over(): break
                s=search(b,depth,evaluator=positional)
                rows.append((features(b),target(s.score,depth)))
                b.push(s.move)
        return np.stack([x for x,_ in rows]),np.array([y for _,y in rows])
    return split(10000),split(20000),split(30000)

def train(model, train_data, val_data, epochs):
    xt,yt=train_data; xv,yv=val_data
    best=float("inf"); best_epoch=0; params=None; history=[]
    for epoch in range(1,epochs+1):
        model.fit_epoch(xt,yt)
        v=mse(model,xv,yv)
        history.append({"epoch":epoch,"train_mse":mse(model,xt,yt),"validation_mse":v})
        if v<best:
            best,best_epoch=v,epoch
            params=[p.copy() for p in model.parameters()]
    for p,q in zip(model.parameters(),params): p[...] = q
    return best_epoch,history

def match(a,b,seed,pairs,max_plies,depth=1):
    records=[]; wins=draws=losses=unfinished=0
    for i in range(pairs*2):
        board=opening(seed+i//2)
        game=chess.pgn.Game()
        aw=i%2==0
        game.headers["White"]="Dense" if aw else "CNN"
        game.headers["Black"]="CNN" if aw else "Dense"
        node=game
        for move in board.move_stack: node=node.add_variation(move)
        for _ in range(max_plies):
            if board.is_game_over(claim_draw=True): break
            model=a if board.turn==aw else b
            move=search(board,depth,evaluator=model.evaluate_cp).move
            if move not in board.legal_moves: raise RuntimeError("illegal move")
            board.push(move); node=node.add_variation(move)
        outcome=board.outcome(claim_draw=True)
        game.headers["Result"]=board.result(claim_draw=True) if outcome else "*"
        if not outcome: unfinished+=1
        elif outcome.winner is None: draws+=1
        elif outcome.winner==aw: wins+=1
        else: losses+=1
        records.append(game)
    n=wins+draws+losses
    return records,{"games":pairs*2,"wins":wins,"draws":draws,"losses":losses,
                    "unfinished":unfinished,"completed":n,"dense_score":(wins+.5*draws)/n if n else None}

def run(output,seed=42,games=16,plies=6,depth=2,epochs=12,hidden=8,pairs=10,max_plies=100):
    if min(games,plies,depth,epochs,hidden,pairs,max_plies)<1: raise ValueError("positive sizes required")
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    tr,va,te=dataset(seed,games,plies,depth)
    dense=ValueNet(hidden,seed); cnn=ConvValueNet(hidden,seed)
    report={"seed":seed,"teacher_depth":depth,"teacher":"positional","models":{}}
    for name,model in (("dense",dense),("cnn",cnn)):
        epoch,history=train(model,tr,va,epochs)
        meta={"architecture":name,"hidden":hidden,"feature_version":FEATURE_VERSION,"label_scale":SCALE}
        model.save(out/(name+".npz"),meta)
        report["models"][name]={"selected_epoch":epoch,"history":history,
            "test_mse":mse(model,*te),"test_zero_mse":float(np.mean(te[1]**2)),
            "tactical":tactical(model.evaluate_cp)}
    report["teacher_tactical"]=tactical(positional)
    records,report["arena"]=match(dense,cnn,seed+40000,pairs,max_plies)
    with (out/"arena.pgn").open("w") as f:
        for g in records: print(g,file=f,end="\n\n")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    return report

def main():
    p=argparse.ArgumentParser()
    for name,default in (("seed",42),("games",16),("plies",6),("depth",2),("epochs",12),("hidden",8),("pairs",10),("max-plies",100)):
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--output",default="experiment-v3")
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
if __name__=="__main__": main()
