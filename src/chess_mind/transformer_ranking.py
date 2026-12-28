"""TM-005 all-legal ranking: fixed-node labels and relative Transformer objectives."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import chess
import chess.engine
import torch
import torch.nn.functional as F

from .transformer_action_v3 import atomic_json, digest
from .transformer_action_v4 import stockfish_scores
from .transformer_data import encode_state, iter_jsonl, legal_actions, position_hash
from .transformer_model import load_checkpoint, save_checkpoint


def make_labels(row, engine, nodes):
    """Return one verified, nonterminal position with every legal move scored."""
    board = chess.Board(row["fen"])
    if not board.is_valid() or board.is_game_over(claim_draw=False):
        raise ValueError("invalid or terminal position")
    key = position_hash(board)
    if row["position_hash"] != key:
        raise ValueError("position hash mismatch")
    scores = stockfish_scores(engine, board, nodes)
    if set(scores) != set(board.legal_moves):
        raise ValueError("teacher did not score every legal move")
    return {"schema": 1, "position_hash": key, "fen": board.fen(),
            "moves": {m.uci(): int(scores[m]) for m in sorted(scores, key=lambda m: m.uci())},
            "nodes_per_root_move": nodes, "score_pov": "side_to_move",
            "mate_score": 100000}


def generate(source, output, engine_path, nodes=1000, limit=None):
    if nodes < 1 or (limit is not None and limit < 1):
        raise ValueError("nodes and limit must be positive")
    rows = list(iter_jsonl(source))
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("empty source")
    out = Path(output)
    if out.exists():
        raise FileExistsError(out)
    seen, records = set(), []
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        engine.configure({"Threads": 1, "Hash": 64})
        identity = engine.id
        for row in rows:
            label = make_labels(row, engine, nodes)
            if label["position_hash"] in seen:
                raise ValueError("duplicate position")
            seen.add(label["position_hash"])
            records.append(label)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(out.suffix + ".tmp")
    if temp.exists():
        raise FileExistsError(temp)
    try:
        with temp.open("x", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, sort_keys=True) + "\n")
        temp.replace(out)
    finally:
        if temp.exists():
            temp.unlink()
    return {"positions": len(records), "source_sha256": digest(source),
            "labels_sha256": digest(out), "teacher": identity,
            "nodes_per_root_move": nodes, "threads": 1, "hash_mb": 64}


def load_labels(path):
    rows = list(iter_jsonl(path))
    seen = set()
    for row in rows:
        board = chess.Board(row["fen"])
        key = position_hash(board)
        if not board.is_valid() or board.is_game_over(claim_draw=False):
            raise ValueError("invalid or terminal label position")
        if row["schema"] != 1 or row["score_pov"] != "side_to_move" or row["mate_score"] != 100000 or row["nodes_per_root_move"] < 1:
            raise ValueError("incompatible teacher schema")
        if key != row["position_hash"] or key in seen:
            raise ValueError("position hash mismatch or duplicate")
        seen.add(key)
        if set(row["moves"]) != {m.uci() for m in board.legal_moves}:
            raise ValueError("incomplete legal move labels")
        if any(type(v) is not int or abs(v) > 100000 for v in row["moves"].values()):
            raise ValueError("invalid teacher scores")
    if not rows:
        raise ValueError("empty labels")
    return rows


def targets(scores, mask, temperature=100., cap=1000.):
    if temperature <= 0 or cap <= 0 or not math.isfinite(temperature) or not math.isfinite(cap):
        raise ValueError("temperature and cap must be positive finite")
    if scores.shape != mask.shape or mask.dtype != torch.bool or not mask.any(1).all():
        raise ValueError("invalid legal mask")
    if not torch.isfinite(scores[mask]).all():
        raise ValueError("nonfinite teacher score")
    clipped = scores.clamp(-cap, cap)
    q = (clipped / temperature).masked_fill(~mask, float("-inf")).softmax(-1)
    return clipped, q


def ranking_loss(logits, scores, mask, temperature=100., cap=1000., tie_cp=10., pair_weight=1., list_weight=1.):
    """Tie-aware pairwise softplus and all-legal listwise cross entropy."""
    if not all(math.isfinite(x) and x >= 0 for x in (tie_cp, pair_weight, list_weight)):
        raise ValueError("invalid ranking weights")
    if logits.shape != mask.shape or not torch.isfinite(logits[mask]).all():
        raise ValueError("invalid legal logits")
    clipped, q = targets(scores, mask, temperature, cap)
    safe = logits.masked_fill(~mask, 0.)
    delta = clipped.unsqueeze(2) - clipped.unsqueeze(1)
    pairs = mask.unsqueeze(2) & mask.unsqueeze(1) & (delta > tie_cp)
    diff = safe.unsqueeze(2) - safe.unsqueeze(1)
    pair = F.softplus(-diff[pairs]).mean() if pairs.any() else safe.sum() * 0.
    logp = F.log_softmax(logits.masked_fill(~mask, float("-inf")), -1).masked_fill(~mask, 0.)
    listwise = -(q * logp).sum(-1).mean()
    return pair_weight * pair + list_weight * listwise, pair, listwise


def collate(rows):
    squares, meta, actions, scores = [], [], [], []
    for row in rows:
        b = chess.Board(row["fen"])
        moves, a = legal_actions(b)
        s, g = encode_state(b, history_available=False, clocks_known=True)
        squares.append(s); meta.append(g); actions.append(a)
        scores.append([row["moves"][m.uci()] for m in moves])
    n = max(map(len, actions))
    mask = [[True] * len(a) + [False] * (n - len(a)) for a in actions]
    return (torch.tensor(squares), torch.tensor(meta, dtype=torch.float32),
            torch.tensor([a + [(0, 0, 0)] * (n-len(a)) for a in actions]),
            torch.tensor(mask), torch.tensor([s + [0.] * (n-len(s)) for s in scores], dtype=torch.float32))


@torch.inference_mode()
def metrics(model, rows, device="cpu", batch_size=32, temperature=100., cap=1000.):
    model.eval()
    n = top1 = top3 = regret = 0
    for start in range(0, len(rows), batch_size):
        sq, md, actions, mask, scores = [x.to(device) for x in collate(rows[start:start+batch_size])]
        logits, _ = model(sq, md, actions, mask)
        clipped, _ = targets(scores, mask, temperature, cap)
        order = logits.argsort(-1, descending=True)
        best = scores.masked_fill(~mask, float("-inf")).max(-1).values
        chosen = scores.gather(1, order[:, :1]).squeeze(1)
        top = scores.gather(1, order[:, :3])
        n += len(sq)
        top1 += (chosen == best).sum().item()
        top3 += (top == best[:, None]).any(-1).sum().item()
        regret += (best - chosen).sum().item()
    if not n:
        raise ValueError("empty evaluation")
    return {"positions": n, "top1": top1/n, "top3": top3/n, "mean_regret_cp": regret/n}


def fit(train_path, val_path, initial, best_path, report, epochs=10, batch_size=32,
        lr=3e-4, seed=42, device="cpu", temperature=100., cap=1000., tie_cp=10.,
        pair_weight=1., list_weight=1., value_weight=1.):
    if epochs < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0 or not math.isfinite(value_weight) or value_weight < 0:
        raise ValueError("invalid training configuration")
    if Path(best_path).exists() or Path(report).exists():
        raise FileExistsError("choose fresh checkpoint and report paths")
    train, val = load_labels(train_path), load_labels(val_path)
    if {r["position_hash"] for r in train} & {r["position_hash"] for r in val}:
        raise ValueError("train and validation overlap")
    torch.manual_seed(seed); random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model, parent_meta = load_checkpoint(initial, device)
    parent, _ = load_checkpoint(initial, device)
    parent.eval()
    for parameter in parent.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = random.Random(seed)
    signature = {"parent_sha256": digest(initial), "train_labels_sha256": digest(train_path),
                 "validation_labels_sha256": digest(val_path), "seed": seed, "epochs": epochs,
                 "batch_size": batch_size, "lr": lr, "temperature": temperature, "cap": cap,
                 "tie_cp": tie_cp, "pair_weight": pair_weight, "list_weight": list_weight,
                 "value_weight": value_weight, "device": device, "torch": str(torch.__version__)}
    history, best = [], float("inf")
    for epoch in range(1, epochs+1):
        model.train()
        indices = list(range(len(train))); rng.shuffle(indices)
        total = 0.
        for start in range(0, len(indices), batch_size):
            batch = [train[i] for i in indices[start:start+batch_size]]
            sq, md, actions, mask, scores = [x.to(device) for x in collate(batch)]
            optimizer.zero_grad(set_to_none=True)
            logits, wdl = model(sq, md, actions, mask)
            loss, _, _ = ranking_loss(logits, scores, mask, temperature, cap, tie_cp, pair_weight, list_weight)
            # Preserve the original parent WDL predictions as a detached distillation target.
            # Capture targets from a frozen copy before fine-tuning below.
            with torch.no_grad():
                _, teacher_wdl = parent(sq, md, actions, mask)
            loss = loss + value_weight * F.kl_div(F.log_softmax(wdl, -1), F.softmax(teacher_wdl, -1), reduction="batchmean")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step(); total += loss.item() * len(batch)
        val_metrics = metrics(model, val, device, batch_size, temperature, cap)
        entry = {"epoch": epoch, "train_loss": total/len(train), "validation": val_metrics}
        history.append(entry)
        # Select by held-out mean regret, not training loss.
        if val_metrics["mean_regret_cp"] < best:
            best = val_metrics["mean_regret_cp"]
            save_checkpoint(best_path, model, {"dataset_sha256": signature["train_labels_sha256"],
                "metrics": val_metrics, "epoch": epoch, "seed": seed, "ranking_signature": signature,
                "parent_metadata": parent_meta})
        atomic_json(report, {"signature": signature, "history": history, "best_validation_regret_cp": best})
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    for name in ("source", "output", "engine"):
        g.add_argument("--"+name, required=True)
    g.add_argument("--nodes", type=int, default=1000); g.add_argument("--limit", type=int)
    f = sub.add_parser("fit")
    for name in ("train-path", "val-path", "initial", "best-path", "report"):
        f.add_argument("--"+name, required=True)
    f.add_argument("--epochs", type=int, default=10); f.add_argument("--batch-size", type=int, default=32)
    f.add_argument("--lr", type=float, default=3e-4); f.add_argument("--seed", type=int, default=42)
    f.add_argument("--device", default="cpu")
    args = vars(p.parse_args()); command = args.pop("command")
    print(json.dumps(generate(args["source"], args["output"], args["engine"], args["nodes"], args["limit"]) if command == "generate" else fit(**args)[-1], indent=2))


if __name__ == "__main__":
    main()
