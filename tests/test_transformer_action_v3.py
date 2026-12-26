import json
import chess
import pytest

torch = pytest.importorskip("torch")

from chess_mind.transformer_action_v3 import fit, load_action, test_set as evaluate_test
from chess_mind.transformer_data import canonical_fen, position_hash
from chess_mind.transformer_model import ChessTransformer, Config, save_checkpoint


def setup_data(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    labels = {}
    for split, move in (("train", "e2e4"), ("validation", "d2d4"), ("test", "g1f3")):
        board = chess.Board()
        if split != "train":
            board.push_uci(move)
        row = {"fen": canonical_fen(board), "position_hash": position_hash(board),
               "policy": [next(iter(board.legal_moves)).uci()], "wdl": [.4, .3, .3]}
        (data / (split + ".jsonl")).write_text(json.dumps(row) + "\n")
        labels[split] = tmp_path / (split + "-labels.jsonl")
        candidates = list(board.legal_moves)[:2]
        record = {"position_hash": row["position_hash"],
                  "candidate_wdl": {candidates[0].uci(): [.8, .1, .1], candidates[1].uci(): [.2, .3, .5]}}
        labels[split].write_text(json.dumps(record) + "\n")
    initial = tmp_path / "parent.pt"
    torch.manual_seed(123)
    model = ChessTransformer(Config(d_model=16, n_heads=2, n_layers=1, ffn_dim=32, dropout=.1))
    save_checkpoint(initial, model, {"dataset_sha256": "fixture", "metrics": {}})
    return data, labels, initial


def paths(tmp_path, prefix):
    return [tmp_path / (prefix + x) for x in ("-best.pt", "-resume.pt", "-report.json")]


def test_resume_matches_uninterrupted(tmp_path):
    torch.set_num_threads(1)
    data, labels, initial = setup_data(tmp_path)
    a, b = paths(tmp_path, "a"), paths(tmp_path, "b")
    kwargs = dict(epochs=3, batch_size=1, seed=42)
    whole = fit(data, initial, labels["train"], labels["validation"], *a, **kwargs)
    first = fit(data, initial, labels["train"], labels["validation"], *b, stop_after=1, **kwargs)
    assert len(first) == 1
    resumed = fit(data, initial, labels["train"], labels["validation"], *b, resume=True, **kwargs)
    assert whole == resumed
    m1, c1 = load_action(a[0])
    m2, c2 = load_action(b[0])
    assert c1["epoch"] == c2["epoch"]
    assert all(torch.equal(m1.state_dict()[k], m2.state_dict()[k]) for k in m1.state_dict())
    result = evaluate_test(data, labels["test"], b[0], tmp_path / "test.json", batch_size=1)
    assert result["positions"] == 1
    assert result["metric_scope"] == "teacher-labelled candidates only"


def test_resume_rejects_changed_config(tmp_path):
    torch.set_num_threads(1)
    data, labels, initial = setup_data(tmp_path)
    p = paths(tmp_path, "x")
    fit(data, initial, labels["train"], labels["validation"], *p, epochs=2, batch_size=1, stop_after=1)
    with pytest.raises(ValueError, match="configuration"):
        fit(data, initial, labels["train"], labels["validation"], *p, epochs=3, batch_size=1, resume=True)
