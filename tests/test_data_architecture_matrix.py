import json
import pytest
from chess_mind.data_architecture_matrix import matrix,make_dataset
from chess_mind.dataset import Config

def test_four_way_shared_holdouts_and_artifacts(tmp_path):
    r=matrix(tmp_path,games=40,holdout_games=4,plies=3,depth=1,epochs=2,
             hidden=4,exploration_plies=1)
    assert set(r["cells"])=={"random_dense","random_cnn","guided_dense","guided_cnn"}
    assert r["datasets"]["random"]["sha256"]!=r["datasets"]["guided"]["sha256"]
    for policy in ("random","guided"):
        for arch in ("dense","cnn"):
            cell=r["cells"][policy+"_"+arch]
            assert cell["training"]["dataset_sha256"]==r["datasets"][policy]["sha256"]
            assert (tmp_path/(policy+"_"+arch+".npz")).is_file()
            for ext in ("random","guided"):
                e=cell["external"][ext]
                assert e["positions"]==r["external_datasets"][ext]["positions"]
                assert 0<=e["classical_move_agreement"]<=1
                assert e["mse"]>=0
                assert len(e["per_game_mse"])==e["games"]
    assert json.loads((tmp_path/"matrix.json").read_text())==r

def test_reproducible_data_and_invalid_policy(tmp_path):
    a,b=tmp_path/"a",tmp_path/"b"
    c=Config(42,2,2,1)
    make_dataset(a,"guided",c,1,0); make_dataset(b,"guided",c,1,0)
    assert a.read_bytes()==b.read_bytes()
    with pytest.raises(ValueError):
        make_dataset(a,"unknown",c,1,0)
