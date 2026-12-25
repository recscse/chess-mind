import json
from chess_mind.experiment_v2 import experiment, groups

def test_disjoint_and_reproducible():
    a=groups(42,2,10000,1,1)
    b=groups(42,2,20000,1,1,{k for k,_ in a})
    assert len({k for k,_ in a+b}) == 4
    assert [k for k,_ in a] == [k for k,_ in groups(42,2,10000,1,1)]

def test_smoke(tmp_path):
    r=experiment(tmp_path,train_games=2,validation_games=2,test_games=2,
                 plies=1,teacher_depth=1,epochs=2,arena_games=0)
    assert r["opening_overlap"] == 0
    assert r["selected_epoch"] in (1,2)
    assert json.loads((tmp_path/"report.json").read_text())["test_positions"] == 2
    assert (tmp_path/"model.npz").exists()
