"""Train a persistent white-relative NumPy value baseline from dataset v1."""
import argparse
import hashlib
import json
from pathlib import Path
import chess
import numpy as np
from .environment import Game
from .search import MATE, search

FEATURE_VERSION = 1
INPUTS = 1152 + 4
SCALE = 400.0

def features(board):
    """Board planes plus log clocks and two repetition flags; full history is not encoded."""
    planes = Game(board).encode()[0].reshape(-1)
    extra = np.array([np.log1p(board.halfmove_clock) / 5,
                      np.log1p(board.fullmove_number) / 8,
                      float(board.is_repetition(2)), float(board.is_repetition(3))])
    return np.concatenate((planes, extra))

def target(score, depth):
    if abs(score) >= MATE - depth:
        return float(np.sign(score))
    return float(np.tanh(score / SCALE))

class ValueNet:
    def __init__(self, hidden=32, seed=0):
        if hidden < 1:
            raise ValueError("hidden must be positive")
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, .025, (hidden, INPUTS))
        self.b = np.zeros(hidden)
        self.v = rng.normal(0, .025, hidden)
        self.c = np.zeros(1)

    def forward(self, x):
        h = np.tanh(x @ self.w.T + self.b)
        y = np.tanh(h @ self.v + self.c)
        return h, y

    def evaluate(self, board):
        return float(self.forward(features(board)[None])[1][0])

    def evaluate_cp(self, board):
        return int(round(SCALE * np.arctanh(np.clip(self.evaluate(board), -.999, .999))))

    def fit_epoch(self, x, y, lr=.01):
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be finite and positive")
        h, pred = self.forward(x)
        n = len(y)
        if not n:
            raise ValueError("empty training set")
        loss = float(np.mean((pred-y)**2))
        dy = 2*(pred-y)*(1-pred**2)/n
        gv = h.T @ dy
        gc = np.array([dy.sum()])
        dh = np.outer(dy, self.v)*(1-h**2)
        gw, gb = dh.T @ x, dh.sum(axis=0)
        for p, g in zip((self.w,self.b,self.v,self.c),(gw,gb,gv,gc)):
            p -= lr*g
        return loss

    def parameters(self):
        return (self.w,self.b,self.v,self.c)

    def save(self, path, metadata):
        with open(path, "wb") as f:
            np.savez_compressed(f, w=self.w,b=self.b,v=self.v,c=self.c,
                metadata=np.array(json.dumps(metadata, sort_keys=True)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            if meta["feature_version"] != FEATURE_VERSION:
                raise ValueError("incompatible feature version")
            model = cls(int(meta["hidden"]))
            arrays = [z[k] for k in ("w","b","v","c")]
            if [a.shape for a in arrays] != [p.shape for p in (model.w,model.b,model.v,model.c)]:
                raise ValueError("invalid checkpoint shapes")
            if not all(np.isfinite(a).all() for a in arrays):
                raise ValueError("nonfinite checkpoint")
            model.w,model.b,model.v,model.c = arrays
        return model, meta

def load_cnn_class():
    from .cnn import ConvValueNet
    return ConvValueNet

def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
    if meta.get("architecture","dense") == "dense":
        return ValueNet.load(path)
    if meta["architecture"] == "cnn":
        return load_cnn_class().load(path)
    raise ValueError("unknown checkpoint architecture")

def read_dataset(path):
    splits = {s: [] for s in ("train","validation","test")}
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g["schema"] != 1 or g["game_id"] in ids:
                raise ValueError("unsupported schema or duplicate game ID")
            ids.add(g["game_id"])
            if g["split"] not in splits:
                raise ValueError("unknown split")
            b = chess.Board(g["initial_fen"])
            for i,p in enumerate(g["positions"]):
                if p["ply"] != i or p["history_uci"] != g["moves_uci"][:i] or p["fen"] != b.fen(en_passant="fen"):
                    raise ValueError("position replay mismatch")
                label = p["label"]
                if label is not None:
                    splits[g["split"]].append((features(b),target(label["score_white_cp"],label["depth"])))
                b.push_uci(g["moves_uci"][i])
            if len(g["positions"]) != len(g["moves_uci"]) or b.fen(en_passant="fen") != g["final_fen"]:
                raise ValueError("game replay mismatch")
    return splits

def arrays(rows):
    if not rows:
        raise ValueError("split has no labeled positions")
    x,y = zip(*rows)
    return np.stack(x),np.asarray(y)

def mse(model,x,y):
    return float(np.mean((model.forward(x)[1]-y)**2))

def train(path, checkpoint, epochs=20, lr=.01, hidden=32, seed=0, architecture="dense"):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    data = read_dataset(path)
    xt,yt = arrays(data["train"])
    xv,yv = arrays(data["validation"])
    model = ValueNet(hidden,seed) if architecture == "dense" else load_cnn_class()(hidden,seed) if architecture == "cnn" else None
    if model is None:
        raise ValueError("unknown architecture")
    best, best_epoch, best_params = float("inf"),0,None
    for epoch in range(1,epochs+1):
        model.fit_epoch(xt,yt,lr)
        val = mse(model,xv,yv)
        if val < best:
            best,best_epoch = val,epoch
            best_params = [p.copy() for p in model.parameters()]
    for p, best_p in zip(model.parameters(),best_params):
        p[...] = best_p
    report = {"dataset_sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest(),
              "feature_version":FEATURE_VERSION,"hidden":hidden,"seed":seed,"lr":lr,
              "architecture":architecture,
              "epochs":epochs,"selected_epoch":best_epoch,"train_positions":len(yt),
              "validation_positions":len(yv),"test_positions":len(data["test"]),
              "train_mse":mse(model,xt,yt),"validation_mse":best,
              "train_zero_mse":float(np.mean(yt**2)),
              "validation_zero_mse":float(np.mean(yv**2)),
              "label_scale":SCALE,"perspective":"white"}
    if data["test"]:
        xe,ye = arrays(data["test"])
        report["test_mse"] = mse(model,xe,ye)
        report["test_zero_mse"] = float(np.mean(ye**2))
    model.save(checkpoint,report)
    return report

def compare(model, boards, depth=1):
    """Same alpha-beta implementation/depth; report differing actual node counts."""
    if depth < 1:
        raise ValueError("comparison depth must be positive")
    rows=[]
    for board in boards:
        classical = search(board,depth)
        neural = search(board,depth,evaluator=model.evaluate_cp)
        rows.append({"classical_move":classical.move.uci() if classical.move else None,
                     "neural_move":neural.move.uci() if neural.move else None,
                     "classical_nodes":classical.nodes,"neural_nodes":neural.nodes,
                     "classical_seconds":classical.seconds,"neural_seconds":neural.seconds})
    return rows

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("checkpoint")
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--lr",type=float,default=.01)
    p.add_argument("--hidden",type=int,default=32)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--architecture",choices=("dense","cnn"),default="dense")
    a=p.parse_args(argv)
    print(json.dumps(train(a.dataset,a.checkpoint,a.epochs,a.lr,a.hidden,a.seed,a.architecture),sort_keys=True))

if __name__ == "__main__":
    main()
