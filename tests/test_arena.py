import chess.pgn
from chess_mind.arena import tournament

def test_arena_color_swap_and_unfinished():
    games, score = tournament(2, 1, 1, 42, 4)
    assert score == 0
    assert all(g.headers["Result"] == "*" for g in games)
    assert games[0].headers["White"] == games[1].headers["Black"]
    assert len(games[0].end().board().move_stack) == 4
