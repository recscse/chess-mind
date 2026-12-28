"""Check WDL labels and predictions against independent Stockfish analysis.

Ordinary held-out metrics reuse the training label pipeline, so they cannot see a
systematic label error. Here Stockfish scores the positions directly.
"""
import argparse
import json
import random
from pathlib import Path

import chess
import chess.engine
import torch

from .transformer_data import encode_state, iter_jsonl, score_wdl
from .transformer_model import load_checkpoint

POINTS = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def sample(path, count, seed=42):
    rows = list(iter_jsonl(path))
    if not rows or count < 1:
        raise ValueError("nonempty rows and a positive count required")
    return random.Random(seed).sample(rows, min(count, len(rows)))


def stockfish_wdl(rows, engine_path, nodes):
    """White-relative [win, draw, loss] from a fresh fixed-node search."""
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        engine.configure({"Threads": 1, "Hash": 64})
        return torch.tensor([score_wdl(engine.analyse(chess.Board(r["fen"]), chess.engine.Limit(nodes=nodes))["score"])
                             for r in rows])


def edge(wdl):
    return wdl[:, 0] - wdl[:, 2]


def label_agreement(rows, truth):
    """Correlation of stored labels with Stockfish, separately by side to move."""
    stored = edge(torch.tensor([r["wdl"] for r in rows]))
    turn = torch.tensor([chess.Board(r["fen"]).turn for r in rows])
    result = {}
    for name, mask in (("white_to_move", turn), ("black_to_move", ~turn)):
        if mask.sum() < 2:
            raise ValueError("need positions for both sides to move")
        result[name] = torch.corrcoef(torch.stack([stored[mask], edge(truth)[mask]]))[0, 1].item()
    return result


def material_features(row):
    board = chess.Board(row["fen"])
    diff = [len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK)) for p in POINTS]
    balance = sum(d * v for d, v in zip(diff, POINTS.values()))
    total = sum(POINTS.get(p.piece_type, 0) for p in board.piece_map().values()) / 78
    return [1., 1. if board.turn else -1., *map(float, diff), abs(balance), total, balance * total]


def material_baseline(train, rows):
    """Piece-counting softmax regression fitted on the same training labels."""
    x = torch.tensor([material_features(r) for r in train])
    y = torch.tensor([r["wdl"] for r in train])
    w = torch.zeros(x.shape[1], 3, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = -(y * (x @ w).log_softmax(-1)).sum(-1).mean() + 1e-4 * w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return (torch.tensor([material_features(r) for r in rows]) @ w.detach()).softmax(-1)


@torch.inference_mode()
def model_wdl(model, rows, batch_size=256):
    model.eval()
    out = []
    for start in range(0, len(rows), batch_size):
        encoded = [encode_state(chess.Board(r["fen"])) for r in rows[start:start + batch_size]]
        x = model.encode(torch.tensor([e[0] for e in encoded]), torch.tensor([e[1] for e in encoded], dtype=torch.float32))
        out.append(model.value(x[:, 0]).softmax(-1))
    return torch.cat(out)


def losses(p, truth):
    return -(truth * p.clamp_min(1e-9).log()).sum(-1)


def metrics(p, truth):
    decisive = truth.argmax(-1) != 1
    wrong = (edge(p) * edge(truth) < 0)[decisive]
    return {"wdl_cross_entropy": losses(p, truth).mean().item(),
            "outcome_agreement": (p.argmax(-1) == truth.argmax(-1)).float().mean().item(),
            "wrong_winner_when_decisive": wrong.float().mean().item() if len(wrong) else None}


def compare(model, train, rows, truth):
    turn = torch.tensor([chess.Board(r["fen"]).turn for r in rows])
    prior = torch.tensor([r["wdl"] for r in train]).mean(0).expand(len(rows), 3)
    predictions = {"transformer": model_wdl(model, rows), "piece_counting": material_baseline(train, rows),
                   "constant_prior": prior}
    result = {name: {"all": metrics(p, truth), "white_to_move": metrics(p[turn], truth[turn]),
                     "black_to_move": metrics(p[~turn], truth[~turn])} for name, p in predictions.items()}
    delta = losses(predictions["transformer"], truth) - losses(predictions["piece_counting"], truth)
    half = 1.96 * delta.std().item() / len(delta) ** .5
    mean = delta.mean().item()
    result["transformer_minus_piece_counting"] = {"mean": mean, "ci95": [mean - half, mean + half],
                                                   "transformer_better": mean + half < 0}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("labels", "model"))
    p.add_argument("--data", required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--positions", type=int, default=1000)
    p.add_argument("--nodes", type=int, default=20000)
    p.add_argument("--train-positions", type=int, default=20000)
    p.add_argument("--min-correlation", type=float, default=.5)
    a = p.parse_args()
    if a.command == "model" and not a.checkpoint:
        p.error("model requires --checkpoint")
    rows = sample(Path(a.data) / "test.jsonl", a.positions)
    truth = stockfish_wdl(rows, a.engine, a.nodes)
    agreement = label_agreement(rows, truth)
    result = {"positions": len(rows), "stockfish_nodes": a.nodes, "label_correlation": agreement,
              "scope": "agreement with Stockfish estimates, not human game outcomes"}
    if a.command == "model":
        train = sample(Path(a.data) / "train.jsonl", a.train_positions)
        result.update(compare(load_checkpoint(a.checkpoint)[0], train, rows, truth))
    Path(a.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not all(v >= a.min_correlation for v in agreement.values()):
        raise SystemExit("labels disagree with Stockfish; check the score point of view")


if __name__ == "__main__":
    main()
