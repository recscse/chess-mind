"""TM-003: resumable action-value fitting and independent candidate evaluation."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .transformer_action import ActionTransformer
from .transformer_action_train import batch, joined, metrics
from .transformer_model import ENCODING_VERSION, Config, load_checkpoint
from .transformer_train import load_rows


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_action(path, device="cpu"):
    obj = torch.load(path, map_location=device, weights_only=True)
    if obj.get("kind") != "tm003-action-wdl" or obj.get("encoding_version") != ENCODING_VERSION:
        raise ValueError("not a compatible TM-003 action checkpoint")
    model = ActionTransformer(Config(**obj["config"])).to(device)
    model.load_state_dict(obj["state_dict"], strict=True)
    return model.eval(), obj


def fit(data, initial, train_labels, val_labels, best_path, resume_path, report,
        epochs=10, batch_size=64, lr=0.0003, seed=42, device="cpu",
        resume=False, stop_after=None):
    if epochs < 1 or batch_size < 1 or lr <= 0 or (stop_after is not None and stop_after < 1):
        raise ValueError("invalid training configuration")
    random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    rows = load_rows(data)
    trainset = joined(rows["train"], train_labels)
    valset = joined(rows["validation"], val_labels)
    train_ids = {r["position_hash"] for r, _ in trainset}
    val_ids = {r["position_hash"] for r, _ in valset}
    if train_ids & val_ids:
        raise ValueError("train and validation overlap")
    parent, _ = load_checkpoint(initial, device)
    model = ActionTransformer(parent.config).to(device)
    incompatible = model.load_state_dict(parent.state_dict(), strict=False)
    if set(incompatible.missing_keys) != {k for k in model.state_dict() if k.startswith("action_wdl.")} or incompatible.unexpected_keys:
        raise ValueError("unexpected parent architecture mismatch")
    signature = {
        "parent": digest(initial), "train_labels": digest(train_labels),
        "val_labels": digest(val_labels), "train_split": digest(Path(data) / "train.jsonl"),
        "val_split": digest(Path(data) / "validation.jsonl"),
        "test_split": digest(Path(data) / "test.jsonl"),
        "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed,
        "device": device, "torch": str(torch.__version__), "encoding": ENCODING_VERSION,
    }
    generator = torch.Generator().manual_seed(seed)
    tr = DataLoader(trainset, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=batch)
    va = DataLoader(valset, batch_size=batch_size, shuffle=False, collate_fn=batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history, best, start = [], float("inf"), 1
    if resume:
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("resume configuration, inputs, device or torch version changed")
        model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["loader_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        history, best, start = state["history"], state["best"], state["epoch"] + 1
        if not Path(best_path).is_file() or digest(best_path) != state["best_sha256"]:
            raise ValueError("best checkpoint missing or changed; cannot safely resume")
    elif Path(resume_path).exists():
        raise FileExistsError("resume checkpoint exists; use --resume or choose a new path")
    from .transformer_action import action_loss
    end = min(epochs, start + stop_after - 1) if stop_after is not None else epochs
    for epoch in range(start, end + 1):
        model.train()
        seen, total = 0, 0.
        for base, target, mask in tr:
            base = [x.to(device) for x in base]
            target, mask = target.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = action_loss(model, base, target, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            seen += len(target)
            total += loss.item() * len(target)
        scheduler.step()
        val = metrics(model, va, device)
        history.append({"epoch": epoch, "train_loss": total / seen, "validation": val,
                        "lr": optimizer.param_groups[0]["lr"]})
        if val["loss"] < best:
            best = val["loss"]
            atomic_save(best_path, {"kind": "tm003-action-wdl", "encoding_version": ENCODING_VERSION,
                        "config": model.config.__dict__, "state_dict": model.state_dict(),
                        "parent_sha256": signature["parent"], "signature": signature,
                        "epoch": epoch, "validation": val})
        atomic_save(resume_path, {"signature": signature, "epoch": epoch, "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "loader_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.startswith("cuda") else [],
                    "history": history, "best": best, "best_sha256": digest(best_path)})
        atomic_json(report, {"signature": signature, "history": history, "best_validation_loss": best,
                            "train_positions": len(trainset), "validation_positions": len(valset)})
    return history


def test_set(data, labels, checkpoint, output, batch_size=64, device="cpu"):
    rows = load_rows(data)
    selected = joined(rows["test"], labels)
    ids = {r["position_hash"] for r, _ in selected}
    if ids & ({r["position_hash"] for r in rows["train"]} | {r["position_hash"] for r in rows["validation"]}):
        raise ValueError("test overlap")
    model, obj = load_action(checkpoint, device)
    # The selected model must be evaluated against the same prepared split set.
    for split, key in (("train", "train_split"), ("validation", "val_split"), ("test", "test_split")):
        if digest(Path(data) / (split + ".jsonl")) != obj["signature"][key]:
            raise ValueError("test data does not match checkpoint training split set")
    result = metrics(model, DataLoader(selected, batch_size=batch_size, collate_fn=batch), device)
    result.update({"checkpoint_sha256": digest(checkpoint), "test_split_sha256": digest(Path(data) / "test.jsonl"),
                   "test_labels_sha256": digest(labels), "metric_scope": "teacher-labelled candidates only",
                   "all_legal_move_ranking": False})
    atomic_json(output, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    for name in ("data", "initial", "train-labels", "val-labels", "best-path", "resume-path", "report"):
        f.add_argument("--" + name, required=True)
    f.add_argument("--epochs", type=int, default=10)
    f.add_argument("--batch-size", type=int, default=64)
    f.add_argument("--lr", type=float, default=0.0003)
    f.add_argument("--seed", type=int, default=42)
    f.add_argument("--device", default="cpu")
    f.add_argument("--resume", action="store_true")
    f.add_argument("--stop-after", type=int)
    t = sub.add_parser("test")
    for name in ("data", "labels", "checkpoint", "output"):
        t.add_argument("--" + name, required=True)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--device", default="cpu")
    args = vars(p.parse_args())
    command = args.pop("command")
    result = fit(**args) if command == "fit" else test_set(**args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
