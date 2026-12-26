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
