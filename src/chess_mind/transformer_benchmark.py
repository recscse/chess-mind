"""TM-008 paired policy, action-Q and exhaustive two-ply benchmark."""
import argparse
import json
import math
import random
import statistics
import time

import chess
import torch

from .transformer_action_q import load_q
from .transformer_action_v3 import atomic_json, digest
from .transformer_data import encode_state
from .transformer_future import score_moves
from .transformer_model import load_checkpoint
from .transformer_ranking import collate, load_labels

METHODS = ("policy", "action_q", "worst", "soft_worst")


def capped(score, cap):
    return max(-cap, min(cap, score))


def bootstrap_delta(values, seed=42, samples=2000):
    """Paired percentile interval for candidate minus policy."""
    if not values:
        raise ValueError("empty paired sample")
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        means.append(statistics.mean(rng.choice(values) for _ in values))
    means.sort()
    return [means[int(.025 * (samples - 1))], means[int(.975 * (samples - 1))]]


def rank_scores(scores):
    if not scores or any(not math.isfinite(v) for v in scores.values()):
        raise ValueError("finite nonempty move scores required")
    return sorted(scores, key=lambda move: (-scores[move], move.uci()))


def move_metrics(ranked, teacher, cap):
    scores = [teacher[m.uci()] for m in ranked]
    best = max(teacher.values())
    return {
        "move": ranked[0].uci(),
        "top1": int(scores[0] == best),
        "top3": int(best in scores[:3]),
        "raw_regret_cp": best - scores[0],
        "capped_regret_cp": capped(best, cap) - capped(scores[0], cap),
    }


@torch.inference_mode()
def leaf_values(model, boards, device, batch_size):
    """Use same FEN-only metadata contract as ranking training/evaluation."""
    out = []
    for start in range(0, len(boards), batch_size):
        encoded = [encode_state(b, history_available=False, clocks_known=True)
                   for b in boards[start:start + batch_size]]
        sq = torch.tensor([x[0] for x in encoded], device=device)
        md = torch.tensor([x[1] for x in encoded], dtype=torch.float32, device=device)
        logits = model.value(model.encode(sq, md)[:, 0])
        p = logits.softmax(-1)
        out.extend((p[:, 0] - p[:, 2]).cpu().tolist())
    return out


@torch.inference_mode()
def benchmark(labels_path, parent_path, q_path, output, cap=1000., temperature=.25,
              batch_size=64, seed=42, device="cpu", limit=None):
    if not math.isfinite(cap) or cap <= 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("invalid cap or temperature")
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("invalid batch size or limit")
    rows = load_labels(labels_path)
    if limit is not None:
        rows = rows[:limit]
    parent, _ = load_checkpoint(parent_path, device)
    q_model, q_obj = load_q(q_path, device)
    if q_obj["signature"]["parent_sha256"] != digest(parent_path):
        raise ValueError("Q parent mismatch")
    if digest(labels_path) in (q_obj["signature"]["train_sha256"], q_obj["signature"]["validation_sha256"]):
        raise ValueError("test label leakage")
    parent.eval()
    q_model.eval()
    details = []
    for row in rows:
        board = chess.Board(row["fen"])
        sq, md, actions, mask, _ = [x.to(device) for x in collate([row])]
        moves = sorted(board.legal_moves, key=lambda m: m.uci())
        t = time.perf_counter()
        logits, _ = parent(sq, md, actions, mask)
        policy = dict(zip(moves, logits[0].cpu().tolist()))
        policy_time = time.perf_counter() - t
        t = time.perf_counter()
        q_scores = dict(zip(moves, q_model.q_values(sq, md, actions, mask)[0].cpu().tolist()))
        q_time = time.perf_counter() - t
        cache = {}
        def evaluator(leaves):
            if not cache:
                cache["boards"] = len(leaves)
                cache["values"] = leaf_values(parent, leaves, device, batch_size)
            return cache["values"]
        t = time.perf_counter()
        worst = score_moves(board, evaluator, "worst", temperature)
        worst_time = time.perf_counter() - t
        t = time.perf_counter()
        soft = score_moves(board, evaluator, "soft_worst", temperature)
        soft_time = time.perf_counter() - t
        all_scores = dict(zip(METHODS, (policy, q_scores, worst, soft)))
        if any(set(s) != set(moves) for s in all_scores.values()):
            raise ValueError("incomplete legal move scores")
        metrics = {name: move_metrics(rank_scores(scores), row["moves"], cap)
                   for name, scores in all_scores.items()}
        details.append({"position_hash": row["position_hash"], "turn": "white" if board.turn else "black",
                        "legal_moves": len(moves), "nonterminal_leaves": cache.get("boards", 0),
                        "latency_seconds": dict(zip(METHODS, (policy_time, q_time, worst_time, soft_time))),
                        "metrics": metrics})
    summary = {}
    for name in METHODS:
        m = [r["metrics"][name] for r in details]
        delta = [r["metrics"][name]["capped_regret_cp"] - r["metrics"]["policy"]["capped_regret_cp"] for r in details]
        summary[name] = {
            "top1": statistics.mean(x["top1"] for x in m),
            "top3": statistics.mean(x["top3"] for x in m),
            "mean_capped_regret_cp": statistics.mean(x["capped_regret_cp"] for x in m),
            "median_raw_regret_cp": statistics.median(x["raw_regret_cp"] for x in m),
            "mean_latency_seconds": statistics.mean(r["latency_seconds"][name] for r in details),
            "paired_capped_regret_delta_vs_policy": statistics.mean(delta),
            "paired_delta_95ci": bootstrap_delta(delta, seed),
            "by_color": {color: {"positions": len(group), "top1": statistics.mean(r["metrics"][name]["top1"] for r in group),
                         "mean_capped_regret_cp": statistics.mean(r["metrics"][name]["capped_regret_cp"] for r in group)}
                         for color in ("white", "black") if (group := [r for r in details if r["turn"] == color])},
        }
    result = {"positions": len(details), "scope": "paired teacher agreement, not Elo or playing strength",
              "parent_sha256": digest(parent_path), "q_sha256": digest(q_path),
              "labels_sha256": digest(labels_path), "cap_cp": cap, "temperature": temperature,
              "batch_size": batch_size, "seed": seed, "device": device, "torch": str(torch.__version__),
              "metadata": "FEN clocks known; history unavailable for all models",
              "timing_note": "soft_worst reuses cached leaf values but re-enumerates boards; not standalone inference latency",
              "metrics": summary, "positions_detail": details}
    atomic_json(output, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("labels-path", "parent-path", "q-path", "output"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--cap", type=float, default=1000.)
    p.add_argument("--temperature", type=float, default=.25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int)
    result = benchmark(**vars(p.parse_args()))
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
