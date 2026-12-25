import chess
import pytest
from chess_mind.search import MATE
from chess_mind.tactics import CASES,evaluate,evaluate_checkpoints,oracle
from chess_mind.value import FEATURE_VERSION,ValueNet

def test_oracles_and_classical():
    for case in CASES:
        b=chess.Board(case["fen"])
        before=b.fen(en_passant="fen")
        expected=oracle(b,case)
        assert expected and all(chess.Move.from_uci(m) in b.legal_moves for m in expected)
        assert b.fen(en_passant="fen")==before
    assert oracle(chess.Board(CASES[2]["fen"]),CASES[2])==["e6d7","e6e7","e6g4","f6f7"]
    r=evaluate()
    assert r["correct"]==r["total"]==8
    assert all(x["passed"] for x in r["cases"])

def test_depth_limit_and_neural_checkpoint(tmp_path):
    shallow=evaluate(depth_override=1)
    mate2=next(r for r in shallow["cases"] if r["id"]=="white_mate2")
    assert not mate2["passed"]
    model=ValueNet(hidden=4,seed=1)
    path=tmp_path/"model.npz"
    model.save(path,{"feature_version":FEATURE_VERSION,"hidden":4,"architecture":"dense"})
    r=evaluate_checkpoints({"candidate":path})
    assert r["results"]["candidate"]["total"]==8
    assert 0<=r["results"]["candidate"]["fraction"]<=1
    with pytest.raises(ValueError):
        evaluate_checkpoints({"classical":path})
