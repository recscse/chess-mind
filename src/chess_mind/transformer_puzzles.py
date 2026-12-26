"""Evaluate raw Transformer policy on held-out Lichess puzzle CSV positions."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import chess
from .transformer_model import load_checkpoint,predict

def puzzles(model,path):
    buckets=defaultdict(lambda:{'total':0,'solved':0,'skipped_terminal':0,'terminal_steps_skipped':0,'no_nonterminal_decision':0})
    with Path(path).open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            b=chess.Board(row['FEN']);moves=row['Moves'].split();rating=int(row['Rating']);bucket=f'{rating//200*200}-{rating//200*200+199}'
            stats=buckets[bucket]
            if len(moves)<2:continue
            first=chess.Move.from_uci(moves[0])
            if first not in b.legal_moves:raise ValueError('invalid puzzle setup')
            b.push(first)
            if b.is_game_over(claim_draw=False):stats['skipped_terminal']+=1;continue
            solved=True;evaluated=0
            for i in range(1,len(moves)):
                expected=chess.Move.from_uci(moves[i])
                if expected not in b.legal_moves:raise ValueError('invalid puzzle continuation')
                if i%2==1:
                    after=b.copy();after.push(expected)
                    if after.is_game_over(claim_draw=False):
                        stats['terminal_steps_skipped']+=1
                    else:
                        candidates,p,_=predict(model,b)
                        solved &= candidates[int(p.argmax())]==expected;evaluated+=1
                b.push(expected)
            if not evaluated:
                stats['no_nonterminal_decision']+=1;continue
            stats['total']+=1;stats['solved']+=int(solved)
    return {k:{**v,'solve_rate':v['solved']/v['total'] if v['total'] else None} for k,v in sorted(buckets.items())}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--csv',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();model,_=load_checkpoint(a.checkpoint);result=puzzles(model,a.csv)
    Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
