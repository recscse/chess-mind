"""TM-011: teach the value head positions that look-ahead actually visits.

Teacher positions come from sensible play, so the network rarely sees a piece
that was just given away. Look-ahead judges thousands of them. This module makes
such positions from training roots, labels them with Stockfish, and compares
checkpoints by the moves their two-ply look-ahead chooses on test roots.
"""
import argparse
import hashlib
import json
import math
import random
import shutil
import statistics
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import chess
import chess.engine

from .search import MATE, material, rule_draw, settle
from .transformer_data import SCHEMA, SPLITS, canonical_fen, iter_jsonl, position_hash, score_wdl

METHODS = ("policy", "search", "settled_network", "hybrid")
CONTROL = "piece_count"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finished(board):
    return board.is_game_over(claim_draw=False)


def descendant(fen, rng):
    """A position two plies later, half the time with pending captures played out."""
    board = chess.Board(fen + " 0 1")
    for ply in range(2):
        moves = sorted(board.legal_moves, key=lambda m: m.uci())
        if not moves:
            return None
        captures = [m for m in moves if board.is_capture(m)]
        board.push(rng.choice(captures if ply and captures and rng.random() < .5 else moves))
    if finished(board):
        return None
    if rng.random() < .5:
        board = settle(board)[1]
    return None if finished(board) or not board.is_valid() else board


def label_chunk(fens, engine_path, nodes):
    """White-relative WDL and Stockfish identity; a new game per position keeps it reproducible."""
    out = []
    with chess.engine.SimpleEngine.popen_uci(engine_path, timeout=60) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        for fen in fens:
            info = engine.analyse(chess.Board(fen + " 0 1"), chess.engine.Limit(nodes=nodes), game=object())
            out.append(score_wdl(info["score"]))
        return out, engine.id.get("name")


def chunks(rows, size=250):
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def run_chunks(task, parts, workers):
    if workers == 1:
        return [task(part) for part in parts]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(task, parts))


def generate(data, output, engine, count, nodes=5000, seed=42, workers=4):
    """Value-only rows descended from training roots; no position already in any split."""
    data = Path(data)
    splits = {s: list(iter_jsonl(data / (s + ".jsonl"))) for s in SPLITS}
    taken = {r["position_hash"] for rows in splits.values() for r in rows}
    roots = [r["fen"] for r in splits["train"]]
    rng = random.Random(seed)
    found = []
    for _ in range(20 * count):
        if len(found) == count:
            break
        root = rng.choice(roots)
        board = descendant(root, rng)
        if board is None or position_hash(board) in taken:
            continue
        taken.add(position_hash(board))
        found.append((canonical_fen(board), root))
    if len(found) < count:
        raise ValueError(f"only {len(found)} of {count} positions generated")
    parts = run_chunks(partial(label_chunk, engine_path=engine, nodes=nodes), chunks([f for f, _ in found]), workers)
    labels = [w for part, _ in parts for w in part]
    with Path(output).open("w", encoding="utf-8") as f:
        for (fen, root), wdl in zip(found, labels):
            f.write(json.dumps({"schema": SCHEMA, "fen": fen, "position_hash": position_hash(chess.Board(fen)),
                                "root_fen": root, "source": "tm011_descendant", "split": "train", "value_only": True,
                                "wdl": wdl, "wdl_source": f"{parts[0][1]} {nodes} nodes, converted_sf16.1"},
                               sort_keys=True) + "\n")
    return {"positions": count, "engine": parts[0][1], "nodes": nodes, "seed": seed, "sha256": file_hash(output)}


def combine(data, extra, output, count=None, keep_policy=False):
    """Add training rows; validation and test files stay byte-identical.

    By default extra rows train only the value head, so arms differ in the kind
    of position they add and not in the amount of policy training.
    """
    data, output = Path(data), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    held = {r["position_hash"] for s in SPLITS for r in iter_jsonl(data / (s + ".jsonl"))}
    rows = [r if keep_policy else {**r, "value_only": True} for r in iter_jsonl(extra) if r["position_hash"] not in held]
    if count is not None:
        if len(rows) < count:
            raise ValueError(f"only {len(rows)} of {count} extra rows")
        rows = rows[:count]
    for s in ("validation", "test"):
        shutil.copyfile(data / (s + ".jsonl"), output / (s + ".jsonl"))
    lines = [json.dumps(r, sort_keys=True) + "\n" for r in rows]
    (output / "train.jsonl").write_bytes((data / "train.jsonl").read_bytes() + "".join(lines).encode())
    manifest = json.loads((data / "manifest.json").read_text())
    manifest.update(base_sha256=manifest["normalized_sha256"], extra_rows=len(rows), extra_policy=keep_policy,
                    extra_sources=sorted({r["source"] for r in rows}),
                    normalized_sha256=file_hash(output / "train.jsonl"))
    manifest["counts"] = {**manifest["counts"], "train": manifest["counts"]["train"] + len(rows)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def score_roots(fens, engine_path, nodes):
    """Mover-relative centipawns of every legal move."""
    out = []
    with chess.engine.SimpleEngine.popen_uci(engine_path, timeout=60) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        for fen in fens:
            board = chess.Board(fen + " 0 1")
            moves = {}
            for move in board.legal_moves:
                child = board.copy(stack=False)
                child.push(move)
                if child.is_checkmate():
                    moves[move.uci()] = MATE
                elif finished(child):
                    moves[move.uci()] = 0
                else:
                    score = engine.analyse(child, chess.engine.Limit(nodes=nodes), game=object())["score"]
                    moves[move.uci()] = score.pov(board.turn).score(mate_score=MATE)
            out.append({"fen": fen, "moves": moves})
    return out


def label_roots(data, output, engine, count, nodes=20000, seed=42, workers=4):
    fens = [r["fen"] for r in iter_jsonl(Path(data) / "test.jsonl")]
    fens = random.Random(seed).sample(fens, min(count, len(fens)))
    parts = run_chunks(partial(score_roots, engine_path=engine, nodes=nodes), chunks(fens, 10), workers)
    rows = [r for part in parts for r in part]
    Path(output).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return {"roots": len(rows), "nodes": nodes, "sha256": file_hash(output)}


def two_ply(board):
    """Every (move, exact White-relative value or None, leaf board or None)."""
    lines = []
    for move in sorted(board.legal_moves, key=lambda m: m.uci()):
        child = board.copy(stack=False)
        child.push(move)
        boards = [child] if finished(child) or rule_draw(child) else []
        if not boards:
            for reply in child.legal_moves:
                leaf = child.copy(stack=False)
                leaf.push(reply)
                boards.append(leaf)
        for b in boards:
            outcome = b.outcome(claim_draw=False)
            if outcome is None and not rule_draw(b):
                lines.append((move.uci(), None, b))
            else:
                winner = outcome.winner if outcome else None
                lines.append((move.uci(), 0. if winner is None else 1. if winner else -1., None))
    return lines


def choose(lines, values, turn):
    """Best move when the opponent answers every move in the worst way for us."""
    sign = 1 if turn else -1
    worst = {}
    values = iter(values)
    for move, exact, _ in lines:
        value = sign * (next(values) if exact is None else exact)
        worst[move] = min(worst.get(move, 2.), value)
    return min(worst, key=lambda m: (-worst[m], m))


def judge_row(row, models, cap):
    from .transformer_future import value_white
    from .transformer_model import predict
    board = chess.Board(row["fen"] + " 0 1")
    lines = two_ply(board)
    leaves = [b for _, exact, b in lines if exact is None]
    settled = [settle(b) for b in leaves]
    # Exact results reached by the captures override every evaluator.
    exact = [math.copysign(1., s) if abs(s) > MATE // 2 else 0. if finished(q) else None for s, q in settled]
    pieces = [math.tanh(s / 400) for s, _ in settled]

    def fixed(values):
        return [v if e is None else e for v, e in zip(values, exact)]
    picks = {CONTROL: choose(lines, fixed(pieces), board.turn)}
    for name, model in models.items():
        moves, policy, _ = predict(model, board)
        network = value_white(model, [q for _, q in settled], batch_size=256)
        picks[name + "/policy"] = moves[int(policy.argmax())].uci()
        picks[name + "/search"] = choose(lines, value_white(model, leaves, batch_size=256), board.turn)
        picks[name + "/settled_network"] = choose(lines, fixed(network), board.turn)
        picks[name + "/hybrid"] = choose(lines, fixed([(a + b) / 2 for a, b in zip(network, pieces)]), board.turn)

    def capped(v):
        return max(-cap, min(cap, v))
    best = max(row["moves"].values())
    return {k: capped(best) - capped(row["moves"][m]) for k, m in picks.items()}


def judge_chunk(rows, paths, cap):
    import torch
    from .transformer_model import load_checkpoint
    torch.set_num_threads(1)
    models = {name: load_checkpoint(path)[0] for name, path in paths.items()}
    return [judge_row(r, models, cap) for r in rows]


def paired(a, b):
    from .transformer_benchmark import bootstrap_delta
    d = [x - y for x, y in zip(a, b)]
    return {"mean": statistics.mean(d), "ci95": bootstrap_delta(d)}


def compare(roots, checkpoints, output, references=(), cap=1000, workers=4):
    """Capped regret per checkpoint and method, paired on identical test roots."""
    from .transformer_eval import queen_odds_sanity
    from .transformer_model import load_checkpoint
    paths = dict(c.split("=", 1) for c in checkpoints)
    if not set(references) <= set(paths):
        raise ValueError("references must be among the checkpoints")
    rows = list(iter_jsonl(roots))
    parts = run_chunks(partial(judge_chunk, paths=paths, cap=cap), chunks(rows, 10), workers)
    regrets = [r for part in parts for r in part]
    columns = {k: [r[k] for r in regrets] for k in regrets[0]}
    result = {"roots": len(rows), "roots_sha256": file_hash(roots), "cap_cp": cap,
              "checkpoints": {n: file_hash(p) for n, p in paths.items()},
              "queen_odds_sanity": {n: queen_odds_sanity(load_checkpoint(p)[0]) for n, p in paths.items()},
              "methods": {}, "regrets": columns}
    for key, values in columns.items():
        entry = {"mean_regret_cp": statistics.mean(values), "median_regret_cp": statistics.median(values),
                 "errors_300cp": sum(v >= 300 for v in values), "minus_piece_count": paired(values, columns[CONTROL])}
        for name in references if "/" in key else ():
            entry["minus_" + name] = paired(values, columns[name + "/" + key.split("/")[1]])
        result["methods"][key] = entry
    Path(output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    r = sub.add_parser("roots")
    for q, nodes in ((g, 5000), (r, 20000)):
        q.add_argument("--data", required=True)
        q.add_argument("--output", required=True)
        q.add_argument("--engine", required=True)
        q.add_argument("--count", type=int, required=True)
        q.add_argument("--nodes", type=int, default=nodes)
        q.add_argument("--seed", type=int, default=42)
        q.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("combine")
    c.add_argument("--data", required=True)
    c.add_argument("--extra", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--count", type=int)
    c.add_argument("--keep-policy", action="store_true")
    m = sub.add_parser("compare")
    m.add_argument("--roots", required=True)
    m.add_argument("--checkpoints", nargs="+", required=True, metavar="NAME=PATH")
    m.add_argument("--references", nargs="*", default=[])
    m.add_argument("--output", required=True)
    m.add_argument("--workers", type=int, default=4)
    args = vars(p.parse_args())
    run = {"generate": generate, "roots": label_roots, "combine": combine, "compare": compare}[args.pop("command")]
    print(json.dumps(run(**args), indent=2))


if __name__ == "__main__":
    main()
