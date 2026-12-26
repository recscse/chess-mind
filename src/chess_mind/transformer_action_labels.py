"""Generate independently searched candidate WDL labels for TM-002."""
import argparse,hashlib,json
from pathlib import Path
import chess
import chess.engine
from .transformer_data import iter_jsonl,legal_actions,score_wdl

def generate(source,output,engine_path,nodes=1000,candidates=4,limit=None):
    if nodes<1 or candidates<1:raise ValueError('positive limits required')
    source=Path(source);output=Path(output)
    if source.resolve()==output.resolve():raise ValueError('output must differ from source')
    count=0
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine,output.open('w') as out:
        engine.configure({'Threads':1,'Hash':64})
        identity=engine.id
        for row in iter_jsonl(source):
            board=chess.Board(row['fen'])
            moves,_=legal_actions(board)
            if not moves:continue
            info=engine.analyse(board,chess.engine.Limit(nodes=nodes),multipv=min(candidates,len(moves)),info=chess.engine.INFO_SCORE|chess.engine.INFO_PV)
            labels={}
            for item in info:
                move=item['pv'][0]
                if move not in board.legal_moves:raise ValueError('illegal engine PV')
                labels[move.uci()]=score_wdl(item['score'])
            if not labels:raise ValueError('empty teacher result')
            out.write(json.dumps({'position_hash':row['position_hash'],'candidate_wdl':labels},sort_keys=True)+'\n')
            count+=1
            if limit is not None and count>=limit:break
    return {'positions':count,'nodes':nodes,'multipv':candidates,'engine':identity,
            'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'labels_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--engine',required=True);p.add_argument('--nodes',type=int,default=1000);p.add_argument('--candidates',type=int,default=4);p.add_argument('--limit',type=int);p.add_argument('--report',required=True)
    a=p.parse_args();r=generate(a.source,a.output,a.engine,a.nodes,a.candidates,a.limit);Path(a.report).write_text(json.dumps(r,indent=2))
if __name__=='__main__':main()
