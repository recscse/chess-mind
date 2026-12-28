"""Neural thinking uses only the network and the rules, for both colours."""
import chess
import pytest
torch = pytest.importorskip("torch")
from chess_mind.transformer_agent import TransformerPolicy
from chess_mind.transformer_model import ChessTransformer, Config, save_checkpoint
from chess_mind.transformer_think import best_line, judge, ranked, think


def model():
    torch.manual_seed(2)
    return ChessTransformer(Config(32, 4, 2, 64, 0, True, True)).eval()


def test_batched_judgement_matches_single_boards():
    from chess_mind.transformer_model import predict
    m, boards = model(), [chess.Board(), chess.Board("4k3/P7/8/8/8/8/7p/4K3 b - - 0 1")]
    for board, (moves, policy, value) in zip(boards, judge(m, boards)):
        a, p, w = predict(m, board)
        assert a == moves and policy == pytest.approx(p.tolist(), abs=1e-5)
        assert value == pytest.approx(float(w[0] - w[2]) * (1 if board.turn else -1), abs=1e-5)


@pytest.mark.parametrize("mirror", (False, True))
def test_finds_mate_and_avoids_being_mated(mirror):
    mate = chess.Board("6k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1")
    # Black must stop Re8 mate; the untrained network does not know that.
    danger = chess.Board("6k1/5ppp/8/8/8/8/8/K3R3 b - - 0 1")
    if mirror:
        mate, danger = mate.mirror(), danger.mirror()
    m = model()
    board = mate.copy()
    move, child = ranked(think(m, mate, 200))[0]
    board.push(move)
    assert board.is_checkmate() and child.value == pytest.approx(1)
    danger.push(ranked(think(m, danger, 600))[0][0])
    for reply in danger.legal_moves:
        after = danger.copy()
        after.push(reply)
        assert not after.is_checkmate()


def test_web_shows_the_expected_line(tmp_path, monkeypatch):
    from chess_mind import web
    save_checkpoint(tmp_path / "m.pt", model(), {"dataset_sha256": "test-only", "metrics": {}})
    for name in ("ENGINE_POLICY", "ENGINE_EVALUATOR", "ENGINE_NAME"):
        monkeypatch.setattr(web, name, getattr(web, name))
    web.configure_engine(tmp_path / "m.pt", "think")
    engine = web.dispatch({"action": "engine", "depth": 1, "moves": ["e2e4"]})["engine"]
    assert engine["line"][0] == engine["san"] and len(engine["line"]) == len(engine["pv"]) > 1


def test_counts_are_consistent_and_board_is_untouched():
    board = chess.Board()
    root = think(model(), board, 50)
    assert board == chess.Board() and not board.move_stack
    assert root.visits == 51 and sum(c.visits for c in root.children.values()) == 50
    assert all(-1 <= c.value <= 1 for c in root.children.values())
    for move in best_line(root):
        assert move in board.legal_moves
        board.push(move)


def test_agent_think_mode_returns_white_relative_score(tmp_path):
    save_checkpoint(tmp_path / "m.pt", model(), {"dataset_sha256": "test-only", "metrics": {}})
    agent = TransformerPolicy(tmp_path / "m.pt", mode="think")
    board = chess.Board("6k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1")
    assert agent.choose(board, 2).score > 9000 and agent.choose(board.mirror(), 2).score < -9000
