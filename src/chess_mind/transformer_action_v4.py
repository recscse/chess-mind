"""TM-004 paired all-legal action evaluation and explicit opponent reply distributions."""
import argparse
import json
import math
from pathlib import Path

import chess
import chess.engine
import torch

from .transformer_data import encode_state, legal_actions, iter_jsonl
from .transformer_model import load_checkpoint
from .transformer_action_v3 import load_action


def rank_moves(board, scorer):
    """Return all legal moves, ordered by descending side-to-move utility."""
    values=[]
    for move in board.legal_moves:
        value=float(scorer(board,move))
        if not math.isfinite(value):
            raise ValueError("scores must be finite")
        values.append((move,value))
    return [m for m,_ in sorted(values,key=lambda x:(-x[1],x[0].uci()))]


def compare_position(board, scorer_a, scorer_b, teacher):
    legal=set(board.legal_moves)
    if not legal or set(teacher)!=legal:
        raise ValueError("teacher must score every legal move")
    values={m:float(v) for m,v in teacher.items()}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("teacher scores must be finite")
    optimum=max(values.values())
    result={}
    for name,scorer in (("model_a",scorer_a),("model_b",scorer_b)):
        move=rank_moves(board,scorer)[0]
        result[name+"_top1"]=int(values[move]==optimum)
        result[name+"_regret"]=optimum-values[move]
        result[name+"_move"]=move.uci()
    result["legal_moves"]=len(legal)
    return result


def reply_distribution(board,move,scorer,temperature=1.):
    if not math.isfinite(temperature) or temperature<=0:
        raise ValueError("temperature must be positive and finite")
    if move not in board.legal_moves:
        raise ValueError("illegal candidate")
    board.push(move)
    try:
        values={m:float(scorer(board,m)) for m in board.legal_moves}
        if not values:
            return {}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("scores must be finite")
        peak=max(values.values())
        weights={m:math.exp((v-peak)/temperature) for m,v in values.items()}
        total=sum(weights.values())
        return {m.uci():v/total for m,v in weights.items()}
    finally:
        board.pop()


def model_scorer(model,device="cpu"):
    @torch.inference_mode()
    def score(board,move):
        moves,actions=legal_actions(board)
        sq,meta=encode_state(board,history_available=bool(board.move_stack),clocks_known=True)
        x=torch.tensor([sq],device=device)
        md=torch.tensor([meta],dtype=torch.float32,device=device)
        a=torch.tensor([actions],device=device)
        mask=torch.ones((1,len(moves)),dtype=torch.bool,device=device)
        if hasattr(model,"action_values"):
            logits=model.action_values(x,md,a,mask)
            probs=logits.softmax(-1)[0,moves.index(move)]
            white=float(probs[0]-probs[2])
            return white if board.turn else -white
        policy,_=model(x,md,a,mask)
        return float(policy[0,moves.index(move)])
    return score


def stockfish_scores(engine,board,nodes):
    """Score every root move separately at identical fixed-node budgets; side-to-move POV."""
    if nodes<1:raise ValueError("nodes must be positive")
    scores={}
    for move in sorted(board.legal_moves,key=lambda m:m.uci()):
        info=engine.analyse(board,chess.engine.Limit(nodes=nodes),root_moves=[move])
        scores[move]=info["score"].pov(board.turn).score(mate_score=100000)
    return scores


def evaluate(data,parent,action,engine_path,nodes,limit,device="cpu"):
    if limit<1:raise ValueError("limit must be positive")
    a=model_scorer(load_checkpoint(parent,device)[0],device)
    b=model_scorer(load_action(action,device)[0],device)
    rows=[]
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        engine.configure({"Threads":1,"Hash":64})
        identity=engine.id
        for row in iter_jsonl(data):
            board=chess.Board(row["fen"])
            if board.is_game_over():continue
            teacher=stockfish_scores(engine,board,nodes)
            result=compare_position(board,a,b,teacher)
            result["position_hash"]=row["position_hash"]
            # Predict opponent distribution after each model's chosen move.
            for name,scorer in (("model_a",a),("model_b",b)):
                move=chess.Move.from_uci(result[name+"_move"])
                replies=reply_distribution(board,move,scorer)
                result[name+"_reply_count"]=len(replies)
                result[name+"_reply_probability_sum"]=sum(replies.values())
            rows.append(result)
            if len(rows)>=limit:break
    if not rows:raise ValueError("no evaluable positions")
    summary={"positions":len(rows),"teacher":identity,"nodes_per_root_move":nodes,
             "scope":"all legal root moves; independent fixed-node Stockfish root searches",
             "models":{"model_a":"TM-001 policy","model_b":"TM-003 action WDL"},
             "metrics":{k:sum(r[k] for r in rows)/len(rows) for k in
                        ("model_a_top1","model_b_top1","model_a_regret","model_b_regret")},
             "positions_detail":rows}
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","parent","action","engine","output"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--nodes",type=int,default=1000)
    p.add_argument("--limit",type=int,default=100)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    result=evaluate(a.data,a.parent,a.action,a.engine,a.nodes,a.limit,a.device)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result["metrics"],indent=2))


if __name__=="__main__":
    main()
