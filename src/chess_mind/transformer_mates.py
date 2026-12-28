"""TM-013: can a network calculate further than it was trained to?

Forced mates from Lichess puzzles have answers fixed by the rules. Train on mate
in 1 to 3 and test on unseen positions, including the longer mates in 4 and 5.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import chess

from .transformer_data import SCHEMA, canonical_fen, iter_jsonl, position_hash, split_for


def puzzle(row):
    """(mate length, game, position, solution) for a mate puzzle, else None."""
    found = re.search(r"\bmateIn([1-5])\b", row["Themes"])
    if not found:
        return None
    line = row["Moves"].split()
    board = chess.Board(row["FEN"])
    board.push_uci(line[0])  # the opponent's move that sets the puzzle
    if chess.Move.from_uci(line[1]) not in board.legal_moves:
        raise ValueError("illegal puzzle solution")
    # Match the training contract: no clocks, no history.
    game = re.sub(r"[/#].*", "", row["GameUrl"].split("lichess.org/")[-1])
    return int(found[1]), game, chess.Board(canonical_fen(board) + " 0 1"), line[1]


def prepare(source, output, train=20000, test=1000, train_lengths=(1, 2, 3), lengths=(1, 2, 3, 4, 5)):
    """Balanced mates; no position or game appears in both training and test."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fitted, held, seen = {n: [] for n in train_lengths}, {n: [] for n in lengths}, set()
    with open(source, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            item = puzzle(row)
            if item is None:
                continue
            n, game, board, best = item
            key = position_hash(board)
            if key in seen or n not in held:
                continue
            seen.add(key)
            # Splitting by game keeps a long mate's own later positions out of training.
            split = split_for(game)
            pool, limit = (fitted.get(n), train) if split == "train" and split_for(key) == "train" else (held[n], test) if split == "test" else (None, 0)
            if pool is None or len(pool) >= limit:
                continue
            pool.append({"schema": SCHEMA, "fen": canonical_fen(board), "position_hash": key, "source": f"lichess_mate_in_{n}",
                         "group": game, "split": split, "mate_in": n, "policy": [best],
                         "wdl": [1., 0., 0.] if board.turn else [0., 0., 1.], "wdl_source": "forced mate"})
    for name, pools in (("train", fitted), ("test", held)):
        with (output / f"mates-{name}.jsonl").open("w", encoding="utf-8") as f:
            for rows in pools.values():
                f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    counts = {"train": {n: len(r) for n, r in fitted.items()}, "test": {n: len(r) for n, r in held.items()}}
    if any(len(r) < train for r in fitted.values()) or any(not r for r in held.values()):
        raise ValueError(f"not enough mates: {counts}")
    return counts


def evaluate(checkpoint, mates, output, loops=(1, 2, 4, 8)):
    """Share of mates whose first move is found by one look, without search."""
    from .transformer_model import load_checkpoint
    from .transformer_think import judge
    model, _ = load_checkpoint(checkpoint)
    rows = list(iter_jsonl(mates))
    boards = [chess.Board(r["fen"]) for r in rows]
    result = {"checkpoint": str(checkpoint), "configured_loops": model.config.loops, "solved": {}}
    for count in loops if model.config.loops else (1,):
        model.loops = count if model.config.loops else 0
        solved = {}
        for start in range(0, len(rows), 128):
            for r, b, (moves, policy, _) in zip(rows[start:start + 128], boards[start:start + 128], judge(model, boards[start:start + 128])):
                move = moves[max(range(len(moves)), key=policy.__getitem__)]
                b.push(move)
                solved.setdefault(r["mate_in"], []).append(move.uci() == r["policy"][0] or b.is_checkmate())
                b.pop()
        result["solved"][count] = {n: sum(v) / len(v) for n, v in sorted(solved.items())}
        result["positions"] = {n: len(v) for n, v in sorted(solved.items())}
    Path(output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--source", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--train", type=int, default=20000)
    a.add_argument("--test", type=int, default=1000)
    b = sub.add_parser("evaluate")
    b.add_argument("--checkpoint", required=True)
    b.add_argument("--mates", required=True)
    b.add_argument("--output", required=True)
    b.add_argument("--loops", type=int, nargs="+", default=[1, 2, 4, 8])
    args = vars(p.parse_args())
    print(json.dumps({"prepare": prepare, "evaluate": evaluate}[args.pop("command")](**args), indent=2))


if __name__ == "__main__":
    main()
