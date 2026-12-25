"""Deterministic, replayable legal-game datasets (JSONL schema v1)."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import random
import chess
from .search import search

SCHEMA = 1

@dataclass(frozen=True)
class Config:
    seed: int = 42
    games: int = 10
    max_plies: int = 100
    label_depth: int | None = None
    train_percent: int = 80
    validation_percent: int = 10

    def __post_init__(self):
        if self.games < 1 or self.max_plies < 1:
            raise ValueError("games and max_plies must be positive")
        if self.label_depth is not None and self.label_depth < 1:
            raise ValueError("label_depth must be positive")
        if not 0 < self.train_percent < 100 or not 0 < self.validation_percent or self.train_percent + self.validation_percent >= 100:
            raise ValueError("split percentages must leave nonempty intervals")

def split_for(game_id, config):
    digest = hashlib.sha256(f"{config.seed}:{game_id}".encode()).digest()
    bucket = int.from_bytes(digest, "big") * 100 // (1 << 256)
    if bucket < config.train_percent:
        return "train"
    if bucket < config.train_percent + config.validation_percent:
        return "validation"
    return "test"

def fen(board):
    return board.fen(en_passant="fen")

def generate(config, initial_fen=chess.STARTING_FEN):
    """Yield game records. Random policy is data exploration, not a strong teacher."""
    for index in range(config.games):
        game_id = f"g{index:08d}"
        rng = random.Random(f"{config.seed}:{game_id}")
        board = chess.Board(initial_fen)
        if not board.is_valid():
            raise ValueError("invalid initial board")
        root = fen(board)
        positions, moves = [], []
        while len(moves) < config.max_plies and board.outcome(claim_draw=False) is None:
            history = [m.uci() for m in board.move_stack]
            label = None
            if config.label_depth is not None:
                result = search(board, config.label_depth)
                label = {"depth": config.label_depth, "score_white_cp": result.score,
                         "pv_uci": [m.uci() for m in result.pv], "nodes": result.nodes,
                         "kind": "material_alpha_beta_estimate_or_terminal"}
            positions.append({"ply": len(moves), "fen": fen(board), "history_uci": history,
                              "halfmove_clock": board.halfmove_clock,
                              "fullmove_number": board.fullmove_number, "label": label})
            move = rng.choice(sorted(board.legal_moves, key=lambda m: m.uci()))
            moves.append(move.uci())
            board.push(move)
        outcome = board.outcome(claim_draw=False)
        yield {"schema": SCHEMA, "game_id": game_id, "split": split_for(game_id, config),
               "initial_fen": root, "moves_uci": moves, "positions": positions,
               "final_fen": fen(board),
               "termination": outcome.termination.name if outcome else "MAX_PLIES",
               "result": outcome.result() if outcome else None}

def write_jsonl(path, config, initial_fen=chess.STARTING_FEN):
    """One complete game per line. No wall-clock values, so output is byte stable."""
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        for record in generate(config, initial_fen):
            stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--max-plies", type=int, default=100)
    parser.add_argument("--label-depth", type=int)
    parser.add_argument("--train-percent", type=int, default=80)
    parser.add_argument("--validation-percent", type=int, default=10)
    parser.add_argument("--initial-fen", default=chess.STARTING_FEN)
    args = parser.parse_args(argv)
    config = Config(args.seed, args.games, args.max_plies, args.label_depth,
                    args.train_percent, args.validation_percent)
    write_jsonl(args.output, config, args.initial_fen)

if __name__ == "__main__":
    main()
