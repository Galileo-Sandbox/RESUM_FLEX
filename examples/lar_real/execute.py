"""Execute one reproducible real-data pilot stage; invoked by bootstrap.py."""

import json
import subprocess
import sys
import time
from pathlib import Path

import yaml
from legend_optical_map_ml.config import load_optical_config
from legend_optical_map_ml.pipeline import prepare_optical_data

root = Path(sys.argv[1]).resolve()
repo = Path(__file__).resolve().parents[2]
t = time.monotonic()
prepare_optical_data(load_optical_config(root / "data.yaml"), workers=1)
config = yaml.safe_load((repo / "examples/lar_synthetic/training.yaml").read_text())
config["model"]["architecture"]["hidden_dims"] = [32, 32]
config["model"]["last_layer"] = {"prior_precision": 1.0, "draws": 1024, "seed": 0}
config["training"].update(n_steps=1000, eval_every=100, n_events=256, batch_size=8)
config.update(
    data_directory=str(root / "prepared"),
    data_config=str(root / "data.yaml"),
    output_directory=str(root / "model"),
)
(root / "training.yaml").write_text(yaml.safe_dump(config))
score = {
    "run": str(root / "model"),
    "checkpoints": ["best"],
    "sets": ["rate_validation/hf"],
    "donors": "scored",
    "seed": 0,
    "threads": 1,
    "output_directory": str(root / "score"),
}
(root / "score.yaml").write_text(yaml.safe_dump(score))
commands = [
    ["train", str(root / "training.yaml")],
    [
        "predict",
        str(root / "model/checkpoints/best"),
        str(root / "prepared"),
        "rate_unlabeled",
        "--fidelity",
        "lf",
    ],
    ["score", str(root / "score.yaml")],
]
records = []
for args in commands:
    start = time.monotonic()
    cmd = [sys.executable, "-m", "core.surrogates", *args]
    with (root / (args[0] + ".log")).open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=600, cwd=repo)
    records.append(
        {"command": cmd, "seconds": time.monotonic() - start, "exit_code": result.returncode}
    )
    (root / "commands.json").write_text(json.dumps(records, indent=2))
    if result.returncode:
        raise RuntimeError(args)
print("complete", time.monotonic() - t)
