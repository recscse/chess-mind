import chess
import pytest
from chess_mind.dataset import Config,generate as random_games
from chess_mind.guided import generate,write_guided
from chess_mind.search import search
from chess_mind.value import read_dataset

def test_replay_determinism_and_policy():
    c=Config(seed=42,games=60,max_plies=4,label_depth=1)
    a=list(generate(c,policy_depth=2,exploration_plies=2))
    assert a==list(generate(c,policy_depth=2,exploration_plies=2))
    assert {g["split"] for g in a}=={"train","validation","test"}
    assert a!=list(random_games(c))
    assert all(g["generator"]["policy_depth"]==2 for g in a)
    for g in a:
        b=chess.Board(g["initial_fen"])
        for p,m in zip(g["positions"],g["moves_uci"]):
            assert b.fen(en_passant="fen")==p["fen"]
            assert chess.Move.from_uci(m) in b.legal_moves
            assert search(b,1).score==p["label"]["score_white_cp"]
            b.push_uci(m)
        assert b.fen(en_passant="fen")==g["final_fen"]
        assert g["result"] is None

def test_forced_mate_and_black_direction():
    for fen in ["7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",
                "8/8/8/8/8/6k1/5q2/7K b - - 0 1"]:
        c=Config(games=1,max_plies=1,label_depth=2)
        g=next(generate(c,policy_depth=2,exploration_plies=0,initial_fen=fen))
        b=chess.Board(fen); b.push_uci(g["moves_uci"][0])
        assert b.is_checkmate()
        assert abs(g["positions"][0]["label"]["score_white_cp"])==99999

def test_shared_reader(tmp_path):
    p=tmp_path/"guided.jsonl"
    write_guided(p,Config(games=60,max_plies=2,label_depth=1),policy_depth=1)
    splits=read_dataset(p)
    assert all(splits[s] for s in splits)
    with pytest.raises(ValueError):
        list(generate(Config(),policy_depth=0))
