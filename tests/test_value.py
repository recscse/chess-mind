import json
import chess
import numpy as np
import pytest
from chess_mind.dataset import Config, write_jsonl
from chess_mind.search import MATE, search
from chess_mind.value import ValueNet, arrays, compare, features, mse, read_dataset, target, train

def test_features_include_global_state_and_repetition():
    b=chess.Board()
    for u in ("g1f3","g8f6","f3g1","f6g8"):
        b.push_uci(u)
    x=features(b)
    assert x.shape == (1156,)
    assert x[-2] == 1 and x[-1] == 0
    assert x[-4] > 0 and x[-3] > 0
    assert features(chess.Board())[-4] == 0
    assert target(MATE-2,2) == 1
    assert target(-MATE+2,2) == -1
    assert target(0,2) == 0

def test_checkpoint_roundtrip_and_training(tmp_path):
    rng=np.random.default_rng(4)
    x=rng.normal(size=(24,1156))
    y=np.tanh(x[:,0])
    m=ValueNet(8,2)
    before=mse(m,x,y)
    for _ in range(40):
        m.fit_epoch(x,y,.02)
    assert mse(m,x,y) < before
    p=tmp_path/"model.npz"
    meta={"feature_version":1,"hidden":8}
    m.save(p,meta)
    loaded,got=ValueNet.load(p)
    assert got == meta
    np.testing.assert_array_equal(m.forward(x)[1],loaded.forward(x)[1])
    with pytest.raises(ValueError):
        m.fit_epoch(x,y,0)

def test_dataset_training_and_search_comparison(tmp_path):
    data=tmp_path/"data.jsonl"
    checkpoint=tmp_path/"model.npz"
    write_jsonl(data,Config(seed=42,games=60,max_plies=4,label_depth=1))
    splits=read_dataset(data)
    assert all(splits.values())
    report=train(data,checkpoint,epochs=3,hidden=8,seed=1)
    loaded,meta=ValueNet.load(checkpoint)
    assert report == meta
    assert 1 <= report["selected_epoch"] <= 3
    assert report["test_positions"] == len(splits["test"])
    board=chess.Board()
    result=search(board,1,evaluator=loaded.evaluate_cp)
    assert result.move in board.legal_moves
    rows=compare(loaded,[board],depth=1)
    assert rows[0]["classical_nodes"] > 0 and rows[0]["neural_nodes"] > 0
    assert chess.Move.from_uci(rows[0]["neural_move"]) in board.legal_moves

def test_empty_and_corrupt_data_rejected(tmp_path):
    p=tmp_path/"empty.jsonl"
    p.write_text("")
    with pytest.raises(ValueError,match="no labeled"):
        arrays([])
    with pytest.raises(ValueError,match="no labeled"):
        train(p,tmp_path/"x.npz")
    p.write_text(json.dumps({"schema":2,"game_id":"x"})+"\n")
    with pytest.raises(ValueError,match="schema"):
        read_dataset(p)
