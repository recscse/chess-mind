"""Synthetic contract tests only; not a real TM-001 benchmark."""
import json
import pytest
import chess
from chess_mind.transformer_data import SPLITS, position_hash
from chess_mind.tm001_audit import audit


def fixture(root):
    root.mkdir()
    counts = {}
    for split, move in zip(SPLITS, ('e2e4', 'd2d4', 'g1f3')):
        b = chess.Board()
        b.push_uci(move)
        row = {'fen': b.fen(), 'position_hash': position_hash(b), 'split': split,
               'group': split, 'opening_family': split, 'policy': [next(iter(b.legal_moves)).uci()],
               'wdl': [.3,.4,.3], 'depth': 12}
        (root / (split+'.jsonl')).write_text(json.dumps(row)+'\n')
        counts[split] = 1
    (root/'manifest.json').write_text(json.dumps({'counts':counts}))
    return root


def test_audit_accepts_disjoint_splits(tmp_path):
    root = fixture(tmp_path/'data')
    result = audit(root, require_opening=True)
    assert result['unique_positions'] == 3
    assert result['opening_holdout_verified']


def test_audit_rejects_opening_leak(tmp_path):
    root = fixture(tmp_path/'data')
    path = root/'test.jsonl'
    row = json.loads(path.read_text())
    row['opening_family'] = 'train'
    path.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError, match='opening leakage'):
        audit(root, require_opening=True)


def test_audit_rejects_missing_opening_metadata(tmp_path):
    root = fixture(tmp_path/'data')
    path = root/'test.jsonl'
    row = json.loads(path.read_text())
    del row['opening_family']
    path.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError, match='opening_family missing'):
        audit(root, require_opening=True)
