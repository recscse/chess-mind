"""TM-001 GPU experiment on Modal. Run with: modal run scripts/modal_tm001.py"""
import modal

REVISION = "a2fdf705069869400af1cb2216c757a689500a0f"
SOURCE = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
app = modal.App("chess-mind-tm001")
volume = modal.Volume.from_name("chess-mind-tm001", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        "git clone https://github.com/recscse/chess-mind.git /opt/chess-mind",
        f"cd /opt/chess-mind && git checkout --detach {REVISION}",
        "python -m pip install '/opt/chess-mind[transformer]'",
    )
)

@app.function(image=image, gpu="T4", cpu=4, memory=16384, timeout=21600,
              volumes={"/results": volume})
def train(run_id: str, positions: int = 100000, records: int = 250000,
          epochs: int = 10, batch_size: int = 128):
    import hashlib
    import io
    import json
    import os
    import pathlib
    import re
    import subprocess
    import sys
    import tempfile
    import urllib.request
    import zstandard

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise ValueError("Invalid run ID")
    if not (100 <= positions <= 1000000 and positions <= records <= 5000000):
        raise ValueError("Invalid dataset limits")
    if not (1 <= epochs <= 100 and 1 <= batch_size <= 512):
        raise ValueError("Invalid training parameters")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    output = pathlib.Path("/results") / run_id
    output.mkdir(exist_ok=False)
    volume.commit()
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        source = root / "source.jsonl"
        prepared = root / "prepared"
        digest = hashlib.sha256()
        with urllib.request.urlopen(SOURCE, timeout=120) as response:
            meta = {"url": SOURCE, "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified")}
            with zstandard.ZstdDecompressor().stream_reader(response) as stream, io.TextIOWrapper(stream, encoding="utf-8") as lines, source.open("wb") as dest:
                count = 0
                for line in lines:
                    if count >= records:
                        break
                    json.loads(line)
                    encoded = line.encode("utf-8")
                    dest.write(encoded)
                    digest.update(encoded)
                    count += 1
        if count != records:
            raise RuntimeError(f"Only {count} records available")
        meta.update(records=count, subset_sha256=digest.hexdigest(), revision=REVISION,
                    gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__,
                    positions=positions, epochs=epochs, batch_size=batch_size)
        (output / "source.json").write_text(json.dumps(meta, indent=2))
        volume.commit()
        def run(*args):
            subprocess.run([sys.executable, "-m", *map(str, args)], check=True)
        run("chess_mind.transformer_data", "--source", source, "--output", prepared, "--limit", positions)
        run("chess_mind.tm001_audit", "--data", prepared, "--output", output / "audit.json")
        (output / "dataset-manifest.json").write_bytes((prepared / "manifest.json").read_bytes())
        volume.commit()
        run("chess_mind.transformer_train", "--data", prepared, "--checkpoint", output / "tm001.pt",
            "--report", output / "training.json", "--preset", "tiny", "--epochs", epochs,
            "--batch-size", batch_size, "--lr", "0.0003", "--seed", 42, "--device", "cuda")
        volume.commit()
        run("chess_mind.transformer_eval", "--data", prepared, "--checkpoint", output / "tm001.pt",
            "--output", output / "evaluation.json")
        volume.commit()
        return json.loads((output / "evaluation.json").read_text())

@app.local_entrypoint()
def main(run_id: str, positions: int = 100000, records: int = 250000,
         epochs: int = 10, batch_size: int = 128):
    print(train.remote(run_id, positions, records, epochs, batch_size))
