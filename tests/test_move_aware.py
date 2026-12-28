"""Movement-aware attention must follow the real rules for both colours."""
import random

import chess
import pytest
torch = pytest.importorskip("torch")
from chess_mind.transformer_attack_probe import auc, pieces
from chess_mind.transformer_data import encode_state
from chess_mind.transformer_model import ChessTransformer, Config, Movement, load_checkpoint, predict, save_checkpoint


def boards(count=40, seed=5):
    rng, board, out = random.Random(seed), chess.Board(), []
    while len(out) < count:
        if board.is_game_over():
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        out.append(board.copy(stack=False))
    return out


def test_relations_match_python_chess():
    group = boards()
    hit, ray, push = Movement()(torch.tensor([encode_state(b)[0] for b in group]))
    for n, b in enumerate(group):
        for s in chess.SQUARES:
            assert set(hit[n, s].nonzero().flatten().tolist()) == set(b.attacks(s))
        for color in chess.COLORS:
            c = b.copy(stack=False)
            c.turn = color
            pawns = [m for m in c.pseudo_legal_moves if c.piece_type_at(m.from_square) == chess.PAWN
                     and chess.square_file(m.from_square) == chess.square_file(m.to_square)]
            expected = {(m.from_square, m.to_square) for m in pawns}
            own = {(i, j) for i, j in push[n].nonzero().tolist() if c.color_at(i) == color}
            assert own == expected
    rook = chess.Board("4k3/8/8/p7/8/8/P7/R3K3 w - - 0 1")
    hit, ray, _ = Movement()(torch.tensor([encode_state(rook)[0]]))
    assert ray[0, chess.A1, chess.A5] and not hit[0, chess.A1, chess.A5]


def trained_like(config):
    torch.manual_seed(1)
    model = ChessTransformer(config).eval()
    with torch.no_grad():
        for block in model.blocks:
            for p in block.moves.parameters():
                p.normal_()
    return model


def test_colour_mirrored_boards_are_judged_identically():
    model = trained_like(Config(32, 4, 2, 64, 0, True, True))
    for b in boards(6):
        if b.is_game_over():
            continue
        moves, p, w = predict(model, b)
        other, q, v = predict(model, b.mirror())
        q = dict(zip(other, q.tolist()))
        same = [q[chess.Move(m.from_square ^ 56, m.to_square ^ 56, m.promotion)] for m in moves]
        assert same == pytest.approx(p.tolist(), abs=1e-5)
        assert v.flip(0).tolist() == pytest.approx(w.tolist(), abs=1e-5)


def test_every_movement_weight_learns_and_checkpoint_round_trips(tmp_path):
    model = ChessTransformer(Config(32, 4, 2, 64, 0, True, True))
    encoded = [encode_state(b) for b in boards()]
    sq, md = torch.tensor([e[0] for e in encoded]), torch.tensor([e[1] for e in encoded])
    model.wdl(model.encode(sq, md), md).square().sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in model.blocks[0].moves.parameters())
    save_checkpoint(tmp_path / "m.pt", model, {"dataset_sha256": "test-only", "metrics": {}})
    assert load_checkpoint(tmp_path / "m.pt")[0].config.move_aware
    obj = torch.load(tmp_path / "m.pt", weights_only=True)
    assert not any("movement" in k or "delta" in k for k in obj["state_dict"])


def test_plain_model_is_unchanged():
    assert ChessTransformer(Config()).parameter_count() == 224852


def test_probe_scores_perfect_and_useless_signals():
    rows = pieces([chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")])
    assert [r[1:].tolist() for r in rows] == [[chess.E4, 1, 1], [chess.D5, 1, 1]]
    y = torch.tensor([0, 1] * 50)
    x = y[:, None].float() + torch.linspace(0, .5, 100)[:, None]
    assert auc(x, y, x, y) == 1
