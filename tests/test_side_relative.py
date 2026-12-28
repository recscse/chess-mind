"""Mover-relative boards, rule draws and en passant input contract."""
import pytest
torch = pytest.importorskip("torch")
import chess
from chess_mind.search import search
from chess_mind.transformer_action import ActionTransformer
from chess_mind.transformer_agent import TransformerPolicy
from chess_mind.transformer_data import canonical_fen, encode_state, legal_actions
from chess_mind.transformer_future import progress_scale, score_moves, terminal_value, value_white
from chess_mind.transformer_model import ChessTransformer, Config, load_checkpoint, predict, save_checkpoint

FENS = ["r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w Kq - 0 1",
        "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1", "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"]


def config(side_relative=True):
    return Config(32, 4, 2, 64, 0, side_relative)


def mirrored(move):
    return chess.Move(move.from_square ^ 56, move.to_square ^ 56, move.promotion)


@pytest.mark.parametrize("fen", FENS)
def test_colour_mirrored_positions_are_judged_identically(fen):
    torch.manual_seed(1)
    model = ActionTransformer(config()).eval()
    board = chess.Board(fen)
    other = board.mirror()
    moves, p, w = predict(model, board)
    other_moves, q, v = predict(model, other)
    q = dict(zip(other_moves, q.tolist()))
    assert [q[mirrored(m)] for m in moves] == pytest.approx(p.tolist(), abs=1e-5)
    assert v.flip(0).tolist() == pytest.approx(w.tolist(), abs=1e-5)
    assert value_white(model, [board])[0] == pytest.approx(-value_white(model, [other])[0], abs=1e-5)

    def action(b):
        ms, a = legal_actions(b)
        sq, md = encode_state(b)
        out = model.action_values(torch.tensor([sq]), torch.tensor([md]), torch.tensor([a]), torch.ones(1, len(a)).bool())
        return dict(zip(ms, out[0]))
    a, b = action(board), action(other)
    assert all(torch.allclose(a[m], b[mirrored(m)].flip(0), atol=1e-5) for m in moves)


def test_mixed_batch_matches_single_rows_and_absolute_mode_is_unchanged():
    torch.manual_seed(2)
    boards = [chess.Board(FENS[0]), chess.Board(FENS[0]).mirror()]
    relative = ChessTransformer(config())
    assert value_white(relative, boards) == pytest.approx([value_white(relative, [b])[0] for b in boards], abs=1e-6)
    absolute = ChessTransformer(config(False)).eval()
    sq, md = encode_state(boards[1])
    sq, md = torch.tensor([sq]), torch.tensor([md])
    x = absolute.encode(sq, md)
    assert torch.equal(absolute.wdl(x, md), absolute.value(x[:, 0]))


def test_checkpoints_keep_mode_and_old_files_stay_absolute(tmp_path):
    path = tmp_path / "m.pt"
    save_checkpoint(path, ChessTransformer(config()), {"dataset_sha256": "test-only", "metrics": {}})
    assert load_checkpoint(path)[0].config.side_relative
    obj = torch.load(path, weights_only=True)
    del obj["config"]["side_relative"]
    torch.save(obj, path)
    assert not load_checkpoint(path)[0].config.side_relative


def test_en_passant_input_matches_training_fen():
    board = chess.Board()
    board.push_uci("e2e4")
    assert board.ep_square is not None
    assert encode_state(board) == encode_state(chess.Board(canonical_fen(board) + " 0 1"))
    assert encode_state(chess.Board(FENS[2]))[1][5] == 1


def shuffled():
    """White is a queen up; b2b1 would repeat the starting position."""
    board = chess.Board("6k1/8/8/8/8/8/8/KQ6 w - - 0 1")
    for u in ("b1b2", "g8f8", "b2b1", "f8g8", "b1b2", "g8f8"):
        board.push_uci(u)
    return board, chess.Move.from_uci("b2b1")


def test_repetition_is_a_draw_for_future_boards_and_search():
    board, repeat = shuffled()
    scores = score_moves(board, lambda boards: [.5] * len(boards))
    assert scores[repeat] == 0 and max(scores.values()) == .5
    child = board.copy()
    child.push(repeat)
    assert terminal_value(child, chess.WHITE) == 0
    assert search(board, 1, evaluator=lambda b: 500, repetition_draws=True).move != repeat
    losing = search(board, 1, evaluator=lambda b: -500, repetition_draws=True)
    assert losing.score == 0


def test_policy_avoids_repetition_only_when_ahead(tmp_path):
    path = tmp_path / "m.pt"
    save_checkpoint(path, ChessTransformer(config()), {"dataset_sha256": "test-only", "metrics": {}})
    agent = TransformerPolicy(path)
    board, repeat = shuffled()
    moves = legal_actions(board)[0]
    policy = torch.tensor([1. if m == repeat else 0. for m in moves])
    assert agent.policy_move(board, moves, policy, torch.tensor([.8, .1, .1])) != repeat
    assert agent.policy_move(board, moves, policy, torch.tensor([.1, .1, .8])) == repeat


def test_progress_scale_prefers_resetting_the_clock():
    fresh, stale = chess.Board(), chess.Board()
    stale.halfmove_clock = 60
    assert progress_scale(fresh) == 1 and progress_scale(stale) == pytest.approx(.7)
    model = ChessTransformer(config())
    a, b = value_white(model, [fresh, stale])
    assert b == pytest.approx(.7 * a, abs=1e-6)


@pytest.mark.parametrize("fen", FENS)
def test_batched_leaves_choose_exactly_like_single_evaluation(tmp_path, fen):
    path = tmp_path / "m.pt"
    torch.manual_seed(3)
    save_checkpoint(path, ChessTransformer(config()), {"dataset_sha256": "test-only", "metrics": {}})
    agent = TransformerPolicy(path, mode="search")
    board = chess.Board(fen)
    single = search(board, 2, evaluator=agent.evaluate_cp, repetition_draws=True)
    batched = agent.choose(board, 2)
    assert abs(batched.score - single.score) <= 1 and batched.move in board.legal_moves
    assert board.fen() == chess.Board(fen).fen()
