"""Transformer data contracts; Lichess labels are Stockfish estimates."""
import argparse, hashlib, json, math
from pathlib import Path
import chess
import chess.engine

SCHEMA=1
SPLITS=('train','validation','test')

def canonical_fen(board):
    return ' '.join(board.fen(en_passant='legal').split()[:4])

def position_hash(board):
    return hashlib.sha256(canonical_fen(board).encode()).hexdigest()

def split_for(key):
    n=int(hashlib.sha256(key.encode()).hexdigest(),16)%100
    return 'train' if n<80 else 'validation' if n<90 else 'test'

def encode_state(board,history_available=False,clocks_known=None):
    """a1..h8; empty=0, White P..K=1..6, Black P..K=7..12.
    Global features: turn, WK/WQ/BK/BQ, EP presence/file, log clocks,
    clock-known flags and history availability. Full history is not encoded.
    """
    # canonical_fen keeps the en passant square only when a capture is legal.
    ep=board.ep_square if board.has_legal_en_passant() else None
    # Lichess training FENs have no clocks or history, so inference must use the
    # defaults too; other values reach input weights that were never trained.
    if clocks_known is None:clocks_known=history_available
    squares=[]
    for sq in chess.SQUARES:
        p=board.piece_at(sq)
        squares.append(0 if p is None else p.piece_type+(0 if p.color else 6))
    meta=[float(board.turn),float(board.has_kingside_castling_rights(chess.WHITE)),
          float(board.has_queenside_castling_rights(chess.WHITE)),
          float(board.has_kingside_castling_rights(chess.BLACK)),
          float(board.has_queenside_castling_rights(chess.BLACK)),
          float(ep is not None),
          0 if ep is None else (chess.square_file(ep)+1)/8,
          math.log1p(board.halfmove_clock)/5 if clocks_known else 0,
          math.log1p(board.fullmove_number)/8 if clocks_known else 0,
          float(clocks_known),float(clocks_known),float(history_available)]
    return squares,meta

def move_tuple(move):
    """from, to, promotion ID (none, N, B, R, Q)."""
    return move.from_square,move.to_square,{None:0,chess.KNIGHT:1,chess.BISHOP:2,chess.ROOK:3,chess.QUEEN:4}[move.promotion]

def legal_actions(board):
    moves=sorted(board.legal_moves,key=lambda m:m.uci())
    return moves,[move_tuple(m) for m in moves]

def iter_jsonl(path):
    path=Path(path)
    if path.suffix=='.zst':
        try: import zstandard
        except ImportError as exc: raise RuntimeError('Install chess-mind[transformer] for .zst input') from exc
        import io
        with path.open('rb') as raw,zstandard.ZstdDecompressor().stream_reader(raw) as stream,io.TextIOWrapper(stream,encoding='utf-8') as f:
            for line in f:
                if line.strip(): yield json.loads(line)
    else:
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip(): yield json.loads(line)

def score_wdl(score,ply=30,model='sf16.1'):
    """Versioned python-chess engine-model conversion; not observed outcome."""
    w=score.wdl(model=model,ply=ply).white()
    return [w.wins/1000,w.draws/1000,w.losses/1000]

def lichess_record(raw,source='lichess_eval'):
    fields=raw['fen'].split()
    if len(fields)!=4: raise ValueError('Lichess eval FEN must have exactly four fields')
    board=chess.Board(raw['fen']+' 0 1')
    if not board.is_valid() or board.is_game_over(claim_draw=False): raise ValueError('invalid or terminal position')
    moves,_=legal_actions(board); legal={m.uci() for m in moves}; labels={}
    for ev in raw['evals']:
        for pv in ev['pvs']:
            uci=pv['line'].split()[0]
            if uci not in legal: raise ValueError('illegal teacher move: '+uci)
            s=chess.engine.Mate(pv['mate']) if 'mate' in pv else chess.engine.Cp(pv['cp'])
            # Lichess exports cp/mate from White's point of view, whoever is to move.
            score=chess.engine.PovScore(s,chess.WHITE)
            candidate=(ev['depth'],score.white().score(mate_score=100000),score,ev.get('knodes'))
            if uci not in labels or candidate[0]>labels[uci][0]: labels[uci]=candidate
    if not labels: raise ValueError('no principal variations')
    depth=max(v[0] for v in labels.values())
    selected=[(u,v) for u,v in labels.items() if v[0]==depth]
    utility=lambda v:v[1] if board.turn else -v[1]
    best=max(selected,key=lambda uv:utility(uv[1]))
    # Soft teacher distribution over observed deepest-PV candidates only.
    # Temperature is 100 cp; mate scores are clipped for numerical stability.
    weights=[math.exp(max(-50,min(50,utility(v)/100))) for _,v in selected]
    z=sum(weights);soft={u:w/z for (u,_),w in zip(selected,weights)}
    return {'schema':SCHEMA,'fen':canonical_fen(board),'position_hash':position_hash(board),
            'source':source,'group':raw.get('game_id'),'history_available':False,'clocks_known':False,
            'policy':[best[0]],'policy_soft':soft,'policy_temperature_cp':100,'wdl':score_wdl(best[1][2]),'wdl_source':'converted_sf16.1',
            'depth':depth,'pv_count':len(selected),'knodes':best[1][3]}

def validate_splits(rows):
    seen={}
    for split,records in rows.items():
        for r in records:
            key=position_hash(chess.Board(r['fen']))
            if key in seen and seen[key]!=split: raise ValueError('position leakage: '+key)
            seen[key]=split
    return len(seen)

def prepare(source,output,limit=None):
    if not source: raise ValueError('Provide --source Lichess JSONL/.zst or a Stockfish labeling pipeline; no material fallback.')
    if limit is not None and limit<1: raise ValueError('limit must be positive')
    source_digest=hashlib.sha256()
    with Path(source).open('rb') as raw_source:
        for chunk in iter(lambda:raw_source.read(1024*1024),b''):source_digest.update(chunk)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    files={s:(out/(s+'.jsonl')).open('w',encoding='utf-8') for s in SPLITS}
    seen=set();counts=dict.fromkeys(SPLITS,0);rejected=0;digest=hashlib.sha256()
    try:
        for raw in iter_jsonl(source):
            try: r=lichess_record(raw)
            except (ValueError,KeyError,IndexError): rejected+=1;continue
            key=r['position_hash']
            if key in seen: continue
            seen.add(key);split=split_for(r['group'] or key);r['split']=split
            line=json.dumps(r,sort_keys=True)+'\n';files[split].write(line);digest.update(line.encode());counts[split]+=1
            if limit and len(seen)>=limit: break
    finally:
        for f in files.values():f.close()
    manifest={'schema':SCHEMA,'source_score_pov':'white','source':str(source),'normalized_sha256':digest.hexdigest(),
              'source_sha256':source_digest.hexdigest(),'counts':counts,'rejected':rejected,'deduplication':'canonical legal FEN',
              'wdl_model':'python-chess sf16.1, assumed ply 30; teacher estimate','grouping':'game_id if supplied else position hash'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int)
    a=p.parse_args();print(json.dumps(prepare(a.source,a.output,a.limit),indent=2))

if __name__=='__main__':main()
