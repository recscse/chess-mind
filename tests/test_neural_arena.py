import chess
from chess_mind.neural_arena import fit, opening, play, run

def test_opening_reproducible():
    assert opening(42).fen() == opening(42).fen()
    assert opening(42).fen() != opening(43).fen()

def test_neural_arena_smoke():
    model, meta = fit(seed=7, games=2, plies=2, epochs=2, hidden=4)
    assert meta["positions"] == 4
    games, report = run(model, games=2, seed=42, depth=1, max_plies=2)
    assert len(games) == 2
    assert games[0].headers["White"] == "Neural"
    assert games[1].headers["Black"] == "Neural"
    assert report["wins"]+report["draws"]+report["losses"]+report["unfinished"] == 2
    for game in games:
        b=chess.Board()
        for move in game.mainline_moves():
            assert move in b.legal_moves
            b.push(move)
