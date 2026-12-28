"""Paired TM-005 checkpoint evaluation on the same all-legal teacher labels."""
import argparse
import json
import statistics
import math

import chess

from .transformer_action_v3 import atomic_json, digest
from .transformer_action_v4 import model_scorer, rank_moves
from .transformer_model import load_checkpoint
from .transformer_ranking import load_labels


def compare(labels_path, parent_path, candidate_path, output, cap=1000., device="cpu"):
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("cap must be positive")
    labels = load_labels(labels_path)
    parent, pm = load_checkpoint(parent_path, device)
    candidate, cm = load_checkpoint(candidate_path, device)
    signature = cm.get("ranking_signature")
    if not signature or signature["parent_sha256"] != digest(parent_path):
        raise ValueError("candidate parent checkpoint mismatch")
    test_hash = digest(labels_path)
    if test_hash in (signature["train_labels_sha256"], signature["validation_labels_sha256"]):
        raise ValueError("test labels match training or validation")
    scorers = {"parent":model_scorer(parent,device), "candidate":model_scorer(candidate,device)}
    rows=[]
    for record in labels:
        board=chess.Board(record["fen"])
        teacher=record["moves"]
        best=max(teacher.values())
        result={"position_hash":record["position_hash"],"legal_moves":len(teacher)}
        for name, scorer in scorers.items():
            ranked=rank_moves(board,scorer)
            if len(ranked)!=len(teacher):
                raise ValueError("model did not rank every legal move")
            scores=[teacher[m.uci()] for m in ranked]
            result[name]={"move":ranked[0].uci(),"top1":int(scores[0]==best),
                          "top3":int(best in scores[:3]),"regret_cp":best-scores[0],
                          "capped_regret_cp":max(-cap,min(cap,best))-max(-cap,min(cap,scores[0]))}
        rows.append(result)
    summary={}
    for name in scorers:
        vals=[r[name] for r in rows]
        summary[name]={"top1":sum(v["top1"] for v in vals)/len(vals),
                       "top3":sum(v["top3"] for v in vals)/len(vals),
                       "median_regret_cp":statistics.median(v["regret_cp"] for v in vals),
                       "mean_capped_regret_cp":statistics.mean(v["capped_regret_cp"] for v in vals)}
    result={"positions":len(rows),"test_labels_sha256":test_hash,
            "parent_sha256":digest(parent_path),"candidate_sha256":digest(candidate_path),
            "teacher":"fixed-node Stockfish labels; side-to-move POV",
            "cap_cp":cap,"metrics":summary,"positions_detail":rows}
    atomic_json(output,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("labels-path","parent-path","candidate-path","output"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--cap",type=float,default=1000.)
    p.add_argument("--device",default="cpu")
    result=compare(**vars(p.parse_args()))
    print(json.dumps(result["metrics"],indent=2))


if __name__=="__main__":
    main()
