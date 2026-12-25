import chess
from chess_mind.experiment_v3 import positional, tactical, dataset, match, run

def test_positional_symmetry():
    b=chess.Board()
    assert positional(b)==0
    b.push_uci("e2e4")
    assert positional(b)==-positional(b.mirror())

def test_tactical_positions_legal():
    r=tactical(positional)
    assert r["total"]==4
    assert all(len(x["chosen"])>=4 for x in r["positions"])

def test_dataset_reproducible():
    a=dataset(42,2,1,1)
    b=dataset(42,2,1,1)
    assert all((x==y).all() for pair,other in zip(a,b) for x,y in zip(pair,other))

def test_smoke(tmp_path):
    r=run(tmp_path,games=2,plies=1,depth=1,epochs=1,hidden=2,pairs=1,max_plies=2)
    assert r["arena"]["games"]==2
    assert (tmp_path/"dense.npz").exists()
    assert (tmp_path/"cnn.npz").exists()
    assert (tmp_path/"report.json").exists()
