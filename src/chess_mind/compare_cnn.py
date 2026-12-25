import json
from pathlib import Path
from .experiment import experiment

def main():
    root=Path("comparison")
    dense=experiment(root/"dense",games=60,holdout_games=12,plies=16,depth=2,epochs=30,seed=42,architecture="dense")
    cnn=experiment(root/"cnn",games=60,holdout_games=12,plies=16,depth=2,epochs=30,seed=42,architecture="cnn")
    if dense["training"]["dataset_sha256"]!=cnn["training"]["dataset_sha256"]:
        raise RuntimeError("training data mismatch")
    if (root/"dense"/"holdout.jsonl").read_bytes()!=(root/"cnn"/"holdout.jsonl").read_bytes():
        raise RuntimeError("holdout data mismatch")
    report={"dense":dense,"cnn":cnn,"identical_data_verified":True}
    (root/"comparison.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__": main()
