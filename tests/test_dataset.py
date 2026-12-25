import json
import chess
import pytest
from chess_mind.dataset import Config, generate, split_for, write_jsonl

def test_deterministic_and_replayable(tmp_path):
    cfg = Config(seed=17, games=5, max_plies=12, label_depth=1)
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_jsonl(a, cfg)
    write_jsonl(b, cfg)
    assert a.read_bytes() == b.read_bytes()
    records = [json.loads(line) for line in a.read_text().splitlines()]
    assert len(records) == 5
    for game in records:
        board = chess.Board(game["initial_fen"])
        for ply, pos in enumerate(game["positions"]):
            assert pos["ply"] == ply
            assert pos["history_uci"] == game["moves_uci"][:ply]
            assert pos["fen"] == board.fen(en_passant="fen")
            assert pos["halfmove_clock"] == board.halfmove_clock
            label = pos["label"]
            assert label["depth"] == 1 and label["nodes"] > 0
            pv_board = board.copy(stack=True)
            for uci in label["pv_uci"]:
                move = chess.Move.from_uci(uci)
                assert move in pv_board.legal_moves
                pv_board.push(move)
            move = chess.Move.from_uci(game["moves_uci"][ply])
            assert move in board.legal_moves
            board.push(move)
        assert board.fen(en_passant="fen") == game["final_fen"]
        assert game["termination"] == "MAX_PLIES"
        assert game["result"] is None

def test_game_level_split_stable_and_disjoint():
    cfg = Config(seed=7, games=500, max_plies=1)
    groups = {s: set() for s in ("train", "validation", "test")}
    for g in generate(cfg):
        groups[g["split"]].add(g["game_id"])
        assert g["split"] == split_for(g["game_id"], cfg)
    assert all(groups.values())
    assert sum(map(len, groups.values())) == 500
    assert not groups["train"] & groups["test"]
    assert not groups["train"] & groups["validation"]
    assert not groups["validation"] & groups["test"]

def test_terminal_root_and_custom_history():
    mate = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"
    g = next(generate(Config(games=1), mate))
    assert g["positions"] == [] and g["moves_uci"] == []
    assert g["termination"] == "CHECKMATE" and g["result"] == "1-0"
    board = chess.Board()
    for u in ("g1f3", "g8f6", "f3g1", "f6g8"):
        board.push_uci(u)
    g = next(generate(Config(games=1, max_plies=1), board.fen()))
    assert g["positions"][0]["history_uci"] == []
    assert g["initial_fen"] == board.fen(en_passant="fen")

def test_invalid_configuration():
    for kwargs in ({"games": 0}, {"max_plies": 0}, {"label_depth": 0},
                   {"train_percent": 90, "validation_percent": 10},
                   {"validation_percent": 0}):
        with pytest.raises(ValueError):
            Config(**kwargs)
    with pytest.raises(ValueError):
        list(generate(Config(), "8/8/8/8/8/8/8/8 w - - 0 1"))

def test_no_labels_and_seed_changes_moves():
    a = list(generate(Config(seed=1, games=3, max_plies=10)))
    b = list(generate(Config(seed=2, games=3, max_plies=10)))
    assert all(p["label"] is None for g in a for p in g["positions"])
    assert [g["moves_uci"] for g in a] != [g["moves_uci"] for g in b]
