"""Can the network tell which pieces are under attack?

A linear probe reads each piece's final token. Its area under the ROC curve is
0.5 for guessing and 1 for perfect. An untrained copy is the baseline: only the
gap above it was learned. A probe measures readable information, not its use.
"""
import argparse
import json
import random
from pathlib import Path

import chess
import torch
import torch.nn.functional as F

from .transformer_data import encode_state, iter_jsonl
from .transformer_model import ChessTransformer, load_checkpoint


def pieces(boards):
    """Position index, square, attacked, attacked and undefended; kings excluded."""
    out = []
    for i, b in enumerate(boards):
        for s, p in sorted(b.piece_map().items()):
            if p.piece_type != chess.KING:
                attacked = bool(b.attackers(not p.color, s))
                out.append((i, s, attacked, attacked and not b.attackers(p.color, s)))
    return torch.tensor(out)


@torch.inference_mode()
def tokens(model, boards, rows, batch_size=256):
    model.eval()
    encoded = [encode_state(b) for b in boards]
    x = [model.encode(torch.tensor([e[0] for e in encoded[i:i + batch_size]]),
                      torch.tensor([e[1] for e in encoded[i:i + batch_size]], dtype=torch.float32))[:, 1:]
         for i in range(0, len(boards), batch_size)]
    return torch.cat(x)[rows[:, 0], rows[:, 1]].clone()


def auc(train_x, train_y, x, y):
    mean, scale = train_x.mean(0), train_x.std(0) + 1e-6

    def prepare(v):
        return F.pad((v - mean) / scale, (0, 1), value=1.)
    a, w = prepare(train_x), torch.zeros(train_x.shape[1] + 1, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a @ w, train_y.float()) + 1e-3 * w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    y = y.bool()
    rank = (prepare(x) @ w.detach()).double().argsort().argsort().double() + 1
    n, k = y.sum().item(), (~y).sum().item()
    if not n or not k:
        raise ValueError("both classes required")
    return (rank[y].sum().item() - n * (n + 1) / 2) / (n * k)


def probe(model, fit, test):
    a, b = pieces(fit), pieces(test)
    x, z = tokens(model, fit, a), tokens(model, test, b)
    return {"attacked": auc(x, a[:, 2], z, b[:, 2]), "attacked_undefended": auc(x, a[:, 3], z, b[:, 3])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--positions", type=int, default=2000)
    a = p.parse_args()

    def boards(split):
        rows = list(iter_jsonl(Path(a.data) / (split + ".jsonl")))
        return [chess.Board(r["fen"]) for r in random.Random(42).sample(rows, min(a.positions, len(rows)))]
    fit, test = boards("validation"), boards("test")
    model = load_checkpoint(a.checkpoint)[0]
    torch.manual_seed(42)
    result = {"trained": probe(model, fit, test), "untrained": probe(ChessTransformer(model.config), fit, test),
              "positions": len(test)}
    Path(a.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
