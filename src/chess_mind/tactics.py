"""Hand-authored tactical decision suite; not an Elo benchmark."""
import argparse
import json
from pathlib import Path
import chess
from .search import MATE, search
from .value import load_checkpoint

CASES=(
 {"id":"white_mate1","fen":"7k/5Q2/6K1/8/8/8/8/8 w - - 0 1","kind":"mate1","depth":1},
 {"id":"black_mate1","fen":"8/8/8/8/8/6k1/5q2/7K b - - 0 1","kind":"mate1","depth":1},
 {"id":"white_mate2","fen":"7k/8/4QK2/8/8/8/8/8 w - - 0 1","kind":"mate2","depth":3},
 {"id":"white_promote","fen":"4k3/P7/8/8/8/8/8/4K3 w - - 0 1","kind":"move","moves":["a7a8q"],"depth":1},
 {"id":"black_promote","fen":"4k3/8/8/8/8/8/p7/4K3 b - - 0 1","kind":"move","moves":["a2a1q"],"depth":1},
 {"id":"white_capture_queen","fen":"q6k/R7/8/8/8/8/8/7K w - - 0 1","kind":"move","moves":["a7a8"],"depth":1},
 {"id":"black_capture_queen","fen":"7k/8/8/8/8/8/r7/Q6K b - - 0 1","kind":"move","moves":["a2a1"],"depth":1},
 {"id":"avoid_stalemate","fen":"7k/5K2/6Q1/8/8/8/8/8 w - - 0 1","kind":"mate1","depth":1},
)

def mates_in_one(board):
    result=[]
    for m in list(board.legal_moves):
        board.push(m)
        try:
            if board.is_checkmate(): result.append(m.uci())
        finally: board.pop()
    return sorted(result)

def oracle(board,case):
    if case["kind"]=="move": return sorted(case["moves"])
    if case["kind"]=="mate1": return mates_in_one(board)
    if case["kind"]=="mate2":
        winners=[]
        for m in list(board.legal_moves):
            board.push(m)
            try:
                replies=list(board.legal_moves)
                if replies:
                    ok=True
                    for reply in replies:
                        board.push(reply)
                        try:
                            if not mates_in_one(board): ok=False; break
                        finally: board.pop()
                    if ok: winners.append(m.uci())
            finally: board.pop()
        return sorted(winners)
    raise ValueError("unknown case kind")

def evaluate(evaluator=None,cases=CASES,depth_override=None):
    rows=[]
    for case in cases:
        b=chess.Board(case["fen"])
        if not b.is_valid() or b.outcome(claim_draw=False) is not None:
            raise ValueError("fixture must be valid and nonterminal")
        before=b.fen(en_passant="fen")
        expected=oracle(b,case)
        if not expected: raise ValueError("fixture has no oracle move: "+case["id"])
        if any(chess.Move.from_uci(m) not in b.legal_moves for m in expected):
            raise ValueError("illegal oracle move")
        depth=case["depth"] if depth_override is None else depth_override
        if depth<1: raise ValueError("depth must be positive")
        r=search(b,depth,evaluator=evaluator)
        if b.fen(en_passant="fen")!=before: raise RuntimeError("board mutated")
        move=r.move.uci() if r.move else None
        rows.append({"id":case["id"],"kind":case["kind"],"depth":depth,
                     "expected_moves":expected,"selected_move":move,"passed":move in expected,
                     "score_white":r.score,"nodes":r.nodes,"seconds":r.seconds})
    return {"correct":sum(r["passed"] for r in rows),"total":len(rows),
            "fraction":sum(r["passed"] for r in rows)/len(rows),"cases":rows}

def evaluate_checkpoints(checkpoints,depth_override=None):
    results={"classical":evaluate(depth_override=depth_override)}
    for name,path in sorted(checkpoints.items()):
        if name=="classical": raise ValueError("reserved name")
        model,metadata=load_checkpoint(path)
        results[name]=evaluate(model.evaluate_cp,depth_override=depth_override)
    return {"suite":"hand_authored_tactics_v1","results":results,
            "limitations":["small hand-authored suite","some fixtures overlap classical acceptance tests",
                           "not Elo","fixed depth not equal compute","no repetition history in FEN"]}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",action="append",default=[],help="NAME=PATH")
    p.add_argument("--depth",type=int)
    p.add_argument("--output",type=Path)
    a=p.parse_args(argv)
    checkpoints={}
    for item in a.checkpoint:
        name,path=item.split("=",1)
        if not name or not path or name in checkpoints: p.error("invalid or duplicate checkpoint")
        checkpoints[name]=path
    result=evaluate_checkpoints(checkpoints,a.depth)
    payload=json.dumps(result,indent=2,sort_keys=True)+"\n"
    if a.output: a.output.write_text(payload)
    print(payload)

if __name__=="__main__": main()
