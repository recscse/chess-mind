"""Reproducible local fixed-depth engine arena with PGN output."""
import argparse
import random
import chess
import chess.pgn
from .search import search

def play(depth_white=1, depth_black=2, seed=42, max_plies=200):
    rng = random.Random(seed)
    board = chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = "Chess Mind internal arena"
    game.headers["White"] = f"Chess Mind depth {depth_white}"
    game.headers["Black"] = f"Chess Mind depth {depth_black}"
    game.headers["Seed"] = str(seed)
    node = game
    for _ in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break
        depth = depth_white if board.turn == chess.WHITE else depth_black
        # Seeded two-ply opening supplies reproducible variation across matches.
        if len(board.move_stack) < 2:
            move = rng.choice(sorted(board.legal_moves, key=lambda m: m.uci()))
        else:
            result = search(board, depth)
            move = result.move
        if move not in board.legal_moves:
            raise RuntimeError("engine returned illegal move")
        board.push(move)
        node = node.add_variation(move)
    result = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "*"
    game.headers["Result"] = result
    return game

def tournament(games=4, depth_a=1, depth_b=2, seed=42, max_plies=200):
    if games < 1 or min(depth_a, depth_b, max_plies) < 1:
        raise ValueError("positive games, depths and plies required")
    records = []
    score = 0.0
    for i in range(games):
        a_white = i % 2 == 0
        game = play(depth_a if a_white else depth_b, depth_b if a_white else depth_a, seed+i//2, max_plies)
        result = game.headers["Result"]
        if result != "*":
            score += 0.5 if result == "1/2-1/2" else float((result == "1-0") == a_white)
        records.append(game)
    return records, score

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--depth-a", type=int, default=1)
    p.add_argument("--depth-b", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-plies", type=int, default=200)
    p.add_argument("--output", default="arena.pgn")
    args = p.parse_args()
    games, score = tournament(args.games, args.depth_a, args.depth_b, args.seed, args.max_plies)
    with open(args.output, "w", encoding="utf-8") as out:
        for game in games:
            print(game, file=out, end="\n\n")
    finished = sum(g.headers["Result"] != "*" for g in games)
    print(f"A score: {score}/{finished} completed games; unfinished: {len(games)-finished}; PGN: {args.output}")

if __name__ == "__main__":
    main()
