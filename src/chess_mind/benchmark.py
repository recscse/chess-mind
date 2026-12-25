"""Small reproducible future-ranker smoke benchmark; not a strength claim."""
import argparse
import json
import chess
from .future import FutureRanker, teacher_scores

# Hand-authored smoke positions only. Not a representative chess dataset.
TRAIN = (
    "7k/8/8/8/8/8/r7/Q6K w - - 0 1",
    "q6k/R7/8/8/8/8/8/7K b - - 0 1",
)
EVAL = (
    "7k/8/8/8/8/8/1r6/1Q5K w - - 0 1",
    "1q5k/1R6/8/8/8/8/8/7K b - - 0 1",
)

def agreement(model, positions, depth, adversarial):
    correct = 0
    for fen in positions:
        board = chess.Board(fen)
        moves, scores = teacher_scores(board, depth)
        best = max(scores) if board.turn else min(scores)
        chosen = model.rank(board, adversarial)
        correct += scores[moves.index(chosen)] == best
    return {"correct": correct, "total": len(positions), "fraction": correct / len(positions)}

def run(seed=0, epochs=10, depth=1, adversarial=False):
    if epochs < 0:
        raise ValueError("epochs must be nonnegative")
    model = FutureRanker(seed=seed)
    boards = [chess.Board(fen) for fen in TRAIN]
    initial = agreement(model, EVAL, depth, adversarial)
    losses = []
    for _ in range(epochs):
        losses.append(sum(model.train_group(b, depth=depth, adversarial=adversarial) for b in boards) / len(boards))
    return {"seed": seed, "epochs": epochs, "depth": depth, "adversarial": adversarial,
            "train_positions": len(boards), "eval_positions": len(EVAL),
            "initial_agreement": initial, "final_agreement": agreement(model, EVAL, depth, adversarial),
            "first_epoch_loss": losses[0] if losses else None, "last_epoch_loss": losses[-1] if losses else None}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--adversarial", action="store_true")
    args = p.parse_args()
    print(json.dumps(run(args.seed, args.epochs, args.depth, args.adversarial), indent=2))

if __name__ == "__main__":
    main()
