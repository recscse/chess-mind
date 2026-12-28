"""Looping network and unseen-length mate test."""
import csv
import json

import chess
import pytest
torch = pytest.importorskip("torch")
from chess_mind.transformer_data import encode_state, iter_jsonl, split_for
from chess_mind.transformer_mates import evaluate, prepare
from chess_mind.transformer_model import ChessTransformer, Config, load_checkpoint, predict, save_checkpoint
from chess_mind.transformer_train import collate, losses

FENS = ["r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w Kq - 0 1", "4k3/P7/8/8/8/8/7p/4K3 b - - 0 1"]


def looped(loops=3):
    torch.manual_seed(4)
    return ChessTransformer(Config(32, 4, 2, 64, 0, True, True, loops))


def batch():
    return collate([{"fen": f, "policy": [min(m.uci() for m in chess.Board(f).legal_moves)], "wdl": [.5, .3, .2]} for f in FENS])


def test_loops_reuse_weights_and_first_loop_is_the_plain_network():
    model, plain = looped().eval(), ChessTransformer(Config(32, 4, 2, 64, 0, True, True)).eval()
    assert model.parameter_count() - plain.parameter_count() == 64
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("carry")})
    sq, md, a, mask = batch()[:4]
    steps = model.forward_steps(sq, md, a, mask)
    assert len(steps) == 3 and torch.equal(steps[0][1], plain(sq, md, a, mask)[1])
    assert not torch.allclose(steps[0][1], steps[2][1])
    assert torch.equal(steps[2][0], model(sq, md, a, mask)[0])
    model.loops = 6
    assert torch.allclose(model.forward_steps(sq, md, a, mask)[2][1], steps[2][1])
    with pytest.raises(ValueError):
        plain.encode(sq, md, 2)


def test_colours_stay_symmetric_at_every_loop():
    model, board = looped().eval(), chess.Board(FENS[0])
    for count in (1, 2, 5):
        model.loops = count
        assert predict(model, board)[2].flip(0).tolist() == pytest.approx(predict(model, board.mirror())[2].tolist(), abs=1e-5)


def test_training_loss_averages_every_loop_and_trains_the_carry():
    model, data = looped().train(), batch()
    loss, policy, value, _, _ = losses(model, data)
    parts = [torch.nn.functional.cross_entropy(l, data[4]) - (data[5] * v.log_softmax(-1)).sum(-1).mean() for l, v in model.forward_steps(*data[:4])]
    assert loss.item() == pytest.approx(sum(parts).item() / 3, abs=1e-5)
    assert (policy + value).item() == pytest.approx(parts[-1].item(), abs=1e-5)
    loss.backward()
    assert model.carry.weight.grad.any()


def test_mates_split_by_game_and_scored_per_loop(tmp_path):
    source, rows = tmp_path / "p.csv", []
    # Black shuffles its rook pawn, then White mates on e8 from many squares.
    for i, square in enumerate(s for s in chess.SQUARES if chess.square_file(s) == 4 and chess.square_rank(s) < 6):
        for king in ("a1", "b1", "c1", "h1", "a2", "b2", "c2", "h2", "a3", "b3", "c3", "h3"):
            b = chess.Board("6k1/p4ppp/8/8/8/8/8/8 b - - 0 1")
            b.set_piece_at(chess.parse_square(king), chess.Piece.from_symbol("K"))
            b.set_piece_at(square, chess.Piece.from_symbol("R"))
            rows.append({"FEN": b.fen(), "Moves": f"a7a6 {chess.square_name(square)}e8", "Themes": "mate mateIn1 short",
                         "GameUrl": f"https://lichess.org/g{i}{king}/black#30"})
    with source.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    counts = prepare(source, tmp_path, train=20, test=50, train_lengths=(1,), lengths=(1,))
    train, test = (list(iter_jsonl(tmp_path / f"mates-{s}.jsonl")) for s in ("train", "test"))
    assert counts["train"][1] == 20 == len(train) and test
    assert all(split_for(r["group"]) == "train" for r in train) and all(split_for(r["group"]) == "test" for r in test)
    collate(train)
    save_checkpoint(tmp_path / "m.pt", looped(), {"dataset_sha256": "test-only", "metrics": {}})
    assert load_checkpoint(tmp_path / "m.pt")[0].loops == 3
    result = evaluate(tmp_path / "m.pt", tmp_path / "mates-test.jsonl", tmp_path / "o.json", (1, 4))
    assert set(result["solved"]) == {1, 4} and 0 <= result["solved"][4][1] <= 1
