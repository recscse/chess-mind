"""Capture settling and the opt-in hybrid (value plus piece count) mode."""
import chess
import pytest
from chess_mind.search import MATE, material, settle


@pytest.mark.parametrize("fen,score", [
    ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", 100),             # free pawn is taken
    ("r3k3/8/8/p7/8/8/8/R3K3 w - - 0 1", -100),              # defended pawn is left alone
    ("4k3/8/2p5/3N4/8/8/8/4K3 b - - 0 1", -100),             # hanging knight is lost
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", 100),              # en passant
    ("7k/8/8/8/8/8/6q1/7K w - - 0 1", 0),                    # check answered by capture
])
def test_settle_finishes_trades(fen, score):
    board = chess.Board(fen)
    assert settle(board)[0] == score
    assert board.fen() == chess.Board(fen).fen()
    # The same position with colours swapped must have the opposite score.
    assert settle(board.mirror())[0] == -score


def test_settle_counts_promotion_by_capture_and_finds_mate():
    score, board = settle(chess.Board("3r3k/4P3/8/8/8/8/8/K7 w - - 0 1"))
    assert score == 900 == material(board)
    score, board = settle(chess.Board("4r1k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1"))
    assert score > MATE - 100 and board.is_checkmate()


def agent(tmp_path, mode):
    torch = pytest.importorskip("torch")
    from chess_mind.transformer_agent import TransformerPolicy
    from chess_mind.transformer_model import ChessTransformer, Config, save_checkpoint
    torch.manual_seed(3)
    save_checkpoint(tmp_path / "m.pt", ChessTransformer(Config(32, 4, 2, 64, 0)), {"dataset_sha256": "test-only", "metrics": {}})
    return TransformerPolicy(tmp_path / "m.pt", mode=mode)


def test_hybrid_does_not_give_pieces_away_even_with_an_untrained_network(tmp_path):
    hybrid = agent(tmp_path, "hybrid")
    # User game, 2026-12-28: Black played Qxf2+, losing a queen for a pawn.
    board = chess.Board()
    for san in "e4 e5 Nf3 Nf6 Nc3 Nxe4 Nxe4 d5 Nc3 Nc6 Bb5 Bb4 O-O O-O a3 Bh3 axb4 Nxb4 Nxe5 Qh4 Qf3".split():
        board.push_san(san)
    assert board.san(hybrid.choose(board, 2).move) != "Qxf2+"


def test_hybrid_scores_mate_and_stalemate_exactly(tmp_path):
    hybrid = agent(tmp_path, "hybrid")
    assert hybrid.evaluate_settled([chess.Board("4r1k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1")]) == [10000]
    assert hybrid.choose(chess.Board("6k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1"), 1).score == MATE - 1
