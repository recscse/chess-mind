"""TM-011 look-ahead positions: data contract, value-only training, comparison."""
import json
import random

import chess
import pytest

import chess_mind.transformer_leaves as leaves
from chess_mind.search import MATE
from chess_mind.transformer_data import SPLITS, canonical_fen, iter_jsonl, position_hash


def row(board, split):
    move = min(m.uci() for m in board.legal_moves)
    return {"schema": 1, "fen": canonical_fen(board), "position_hash": position_hash(board), "split": split,
            "source": "test-only", "policy": [move], "wdl": [.2, .6, .2]}


@pytest.fixture
def data(tmp_path):
    rng = random.Random(1)
    board, rows = chess.Board(), []
    while len(rows) < 12:
        board.push(rng.choice(sorted(board.legal_moves, key=str)))
        rows.append(board.copy())
    root = tmp_path / "base"
    root.mkdir()
    for split, part in zip(SPLITS, (rows[:6], rows[6:9], rows[9:])):
        (root / f"{split}.jsonl").write_text("".join(json.dumps(row(b, split)) + "\n" for b in part))
    (root / "manifest.json").write_text(json.dumps({"normalized_sha256": "x", "counts": {"train": 6, "validation": 3, "test": 3}}))
    return root


def test_generated_rows_descend_from_training_roots_only(data, tmp_path, monkeypatch):
    monkeypatch.setattr(leaves, "label_chunk", lambda fens, engine_path, nodes: ([[1., 0., 0.]] * len(fens), "fake"))
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    leaves.generate(data, a, "engine", 30, workers=1)
    leaves.generate(data, b, "engine", 30, workers=1)
    assert a.read_bytes() == b.read_bytes()
    rows = list(iter_jsonl(a))
    train = {r["fen"] for r in iter_jsonl(data / "train.jsonl")}
    held = {r["position_hash"] for s in SPLITS for r in iter_jsonl(data / f"{s}.jsonl")}
    assert len({r["position_hash"] for r in rows}) == 30
    assert all(r["root_fen"] in train and r["position_hash"] not in held for r in rows)
    out = tmp_path / "out"
    manifest = leaves.combine(data, a, out, 20)
    assert manifest["counts"]["train"] == 26 and manifest["normalized_sha256"] != "x"
    for s in ("validation", "test"):
        assert (out / f"{s}.jsonl").read_bytes() == (data / f"{s}.jsonl").read_bytes()
    assert all(r["value_only"] for r in list(iter_jsonl(out / "train.jsonl"))[6:])
    leaves.combine(data, a, out, keep_policy=True)
    with pytest.raises(ValueError):
        leaves.combine(data, a, out, 31)


def test_value_only_rows_train_the_value_head_but_not_the_policy():
    torch = pytest.importorskip("torch")
    from chess_mind.transformer_model import ChessTransformer, Config
    from chess_mind.transformer_train import collate, losses
    torch.manual_seed(0)
    model = ChessTransformer(Config(32, 4, 1, 64, 0))
    normal = row(chess.Board(), "train")
    extra = {k: v for k, v in row(chess.Board("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1"), "train").items() if k != "policy"}
    extra.update(value_only=True, wdl=[1., 0., 0.])
    assert losses(model, collate([normal, extra]))[1].item() == pytest.approx(losses(model, collate([normal]))[1].item(), abs=1e-5)
    loss, policy, value, _, _ = losses(model, collate([extra]))
    assert policy.item() == 0 and value.item() > 0 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or not p.grad.any() for p in model.policy.parameters())
    assert model.value[0].weight.grad.any()


def test_two_ply_choice_is_exact_and_colour_symmetric():
    fen = "6k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1"
    for board, best in ((chess.Board(fen), "e1e8"), (chess.Board(fen).mirror(), "e8e1")):
        lines = leaves.two_ply(board)
        assert leaves.choose(lines, [0.] * sum(e is None for _, e, _ in lines), board.turn) == best


def test_compare_reports_paired_regret_for_every_method(tmp_path):
    pytest.importorskip("torch")
    from chess_mind.transformer_model import ChessTransformer, Config, save_checkpoint
    for name in "ab":
        save_checkpoint(tmp_path / name, ChessTransformer(Config(32, 4, 1, 64, 0)), {"dataset_sha256": "t", "metrics": {}})
    board = chess.Board("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1")
    moves = {m.uci(): 900 if m.uci() == "d1d5" else -MATE for m in board.legal_moves}
    roots = tmp_path / "roots.jsonl"
    roots.write_text(json.dumps({"fen": canonical_fen(board), "moves": moves}) + "\n")
    result = leaves.compare(roots, [f"{n}={tmp_path / n}" for n in "ab"], tmp_path / "out.json", ["a"], workers=1)
    assert result["methods"][leaves.CONTROL]["mean_regret_cp"] == 0
    assert set(result["methods"]) == {leaves.CONTROL} | {f"{n}/{m}" for n in "ab" for m in leaves.METHODS}
    assert result["methods"]["a/hybrid"]["minus_a"]["mean"] == 0
