"""Seeded search-guided game generation, compatible with dataset schema v1."""
import argparse
import random
import chess
from .dataset import Config, SCHEMA, fen, split_for, write_jsonl
from .search import search

def generate(config, policy_depth=2, top_k=3, exploration_plies=4,
             initial_fen=chess.STARTING_FEN):
    if policy_depth < 1 or top_k < 1 or exploration_plies < 0:
        raise ValueError("invalid policy parameters")
    if config.label_depth is None:
        raise ValueError("guided dataset requires teacher labels")
    for index in range(config.games):
        game_id=f"g{index:08d}"
        rng=random.Random(f"guided-v1:{config.seed}:{game_id}")
        board=chess.Board(initial_fen)
        if not board.is_valid():
            raise ValueError("invalid initial board")
        positions=[]; moves=[]
        while len(moves)<config.max_plies and board.outcome(claim_draw=False) is None:
            history=[m.uci() for m in board.move_stack]
            teacher=search(board,config.label_depth)
            label={"depth":config.label_depth,"score_white_cp":teacher.score,
                   "pv_uci":[m.uci() for m in teacher.pv],"nodes":teacher.nodes,
                   "kind":"material_alpha_beta_estimate_or_terminal"}
            positions.append({"ply":len(moves),"fen":fen(board),"history_uci":history,
                              "halfmove_clock":board.halfmove_clock,
                              "fullmove_number":board.fullmove_number,"label":label})
            legal=sorted(board.legal_moves,key=lambda m:m.uci())
            if len(moves)<exploration_plies:
                move=rng.choice(legal)
            else:
                scored=[]
                for m in legal:
                    board.push(m)
                    try:
                        # Child search starts at ply zero; adjust mate distance to parent.
                        r=search(board,policy_depth-1)
                        score=r.score
                        if abs(score)>=100000-policy_depth:
                            score-=1 if score>0 else -1
                    finally:
                        board.pop()
                    scored.append((score,m.uci(),m))
                scored.sort(key=lambda t:((-t[0] if board.turn==chess.WHITE else t[0]),t[1]))
                # Sample only tied best moves within the top-k cap.
                best=scored[0][0]
                candidates=[s[2] for s in scored[:top_k] if s[0]==best]
                move=rng.choice(candidates)
            moves.append(move.uci()); board.push(move)
        outcome=board.outcome(claim_draw=False)
        yield {"schema":SCHEMA,"game_id":game_id,"split":split_for(game_id,config),
               "initial_fen":fen(chess.Board(initial_fen)),"moves_uci":moves,"positions":positions,
               "final_fen":fen(board),"termination":outcome.termination.name if outcome else "MAX_PLIES",
               "result":outcome.result() if outcome else None,
               "generator":{"policy":"material_alpha_beta_tied_top_k","version":1,
                            "seed":config.seed,"policy_depth":policy_depth,"label_depth":config.label_depth,
                            "top_k":top_k,"exploration_plies":exploration_plies}}

def write_guided(path,config,**kwargs):
    import json
    with open(path,"w",encoding="utf-8",newline="\n") as f:
        for g in generate(config,**kwargs):
            f.write(json.dumps(g,sort_keys=True,separators=(",",":"))+"\n")

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output"); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--games",type=int,default=60); p.add_argument("--max-plies",type=int,default=24)
    p.add_argument("--label-depth",type=int,default=2); p.add_argument("--policy-depth",type=int,default=2)
    p.add_argument("--top-k",type=int,default=3); p.add_argument("--exploration-plies",type=int,default=4)
    a=p.parse_args(argv)
    write_guided(a.output,Config(a.seed,a.games,a.max_plies,a.label_depth),
                 policy_depth=a.policy_depth,top_k=a.top_k,exploration_plies=a.exploration_plies)

if __name__=="__main__": main()
