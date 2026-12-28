import chess
import pytest
torch=pytest.importorskip("torch")
from chess_mind.transformer_action_v4 import rank_moves, compare_position, reply_distribution

def test_ranking_covers_all_legal_moves_and_preserves_board():
    b=chess.Board(); before=b.fen()
    moves=rank_moves(b,lambda b,m: float(m.to_square))
    assert set(moves)==set(b.legal_moves)
    assert b.fen()==before

def test_ties_are_not_counted_as_wrong():
    b=chess.Board()
    result=compare_position(b,lambda b,m:0.,lambda b,m:0.,{m:1. for m in b.legal_moves})
    assert result["model_a_top1"]==1
    assert result["model_b_top1"]==1

def test_reply_distribution_is_normalized_and_restores_board():
    b=chess.Board();before=b.fen()
    replies=reply_distribution(b,chess.Move.from_uci("e2e4"),lambda b,m:float(m.to_square),temperature=.5)
    assert len(replies)==20
    assert sum(replies.values())==pytest.approx(1.)
    assert b.fen()==before

def test_invalid_scores_rejected():
    b=chess.Board()
    with pytest.raises(ValueError,match="finite"):
        rank_moves(b,lambda b,m:float("nan"))
