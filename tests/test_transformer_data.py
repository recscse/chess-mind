"""Test-only synthetic Lichess-shaped records; never a training benchmark."""
import json
import pytest
import chess
from chess_mind.transformer_data import prepare,iter_jsonl,validate_splits,lichess_record

def test_prepare_deduplicates_and_records_provenance(tmp_path):
    b=chess.Board()
    raw={'fen':' '.join(b.fen().split()[:4]),'evals':[{'depth':12,'knodes':100,'pvs':[{'cp':30,'line':'e2e4 e7e5'},{'cp':10,'line':'d2d4 d7d5'}]}]}
    src=tmp_path/'unit_only.jsonl';src.write_text(json.dumps(raw)+'\n'+json.dumps(raw)+'\n')
    manifest=prepare(src,tmp_path/'out')
    assert sum(manifest['counts'].values())==1
    assert len(manifest['source_sha256'])==64 and len(manifest['normalized_sha256'])==64
    rows={s:list(iter_jsonl(tmp_path/'out'/(s+'.jsonl'))) for s in ('train','validation','test')}
    assert validate_splits(rows)==1
    record=next(iter(next(v for v in rows.values() if v)))
    assert record['policy']==['e2e4'] and record['depth']==12 and record['pv_count']==2
    assert record['history_available'] is False and record['clocks_known'] is False and record['wdl_source']=='converted_sf16.1'
    assert abs(sum(record['wdl'])-1)<1e-9

def test_illegal_teacher_move_is_rejected():
    b=chess.Board()
    raw={'fen':' '.join(b.fen().split()[:4]),'evals':[{'depth':10,'pvs':[{'cp':0,'line':'e2e5'}]}]}
    with pytest.raises(ValueError,match='illegal'):
        lichess_record(raw)

QUEEN_UP={'white':'rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR','black':'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR'}

@pytest.mark.parametrize('score',['cp','mate'])
@pytest.mark.parametrize('favoured,sign,winner',[('white',1,0),('black',-1,2)])
@pytest.mark.parametrize('turn,line',[('w','e2e4'),('b','e7e5')])
def test_lichess_scores_are_white_relative(turn,line,favoured,sign,winner,score):
    """The side a queen up is winning whoever is to move."""
    value=sign*(900 if score=='cp' else 5)
    raw={'fen':f'{QUEEN_UP[favoured]} {turn} KQkq -','evals':[{'depth':30,'pvs':[{score:value,'line':line}]}]}
    wdl=lichess_record(raw)['wdl']
    assert wdl[winner]==max(wdl) and wdl[winner]>.9

@pytest.mark.parametrize('turn,good,bad,best',[('w','e2e4','a2a3',80),('b','e7e5','a7a6',-80)])
def test_best_move_label_uses_side_to_move_preference(turn,good,bad,best):
    raw={'fen':' '.join([chess.STARTING_BOARD_FEN,turn,'KQkq','-']),
         'evals':[{'depth':30,'pvs':[{'cp':best,'line':good},{'cp':-best,'line':bad}]}]}
    record=lichess_record(raw)
    assert record['policy']==[good] and record['policy_soft'][good]>record['policy_soft'][bad]
