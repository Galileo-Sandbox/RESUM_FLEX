"""Execute one reproducible real-data pilot stage; invoked by bootstrap.py."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

r = Path(sys.argv[1]).resolve()
records = []
for stage in ["train", "score"]:
    c = yaml.safe_load((r / ("training.yaml" if stage == "train" else "score.yaml")).read_text())
    if stage == "train":
        c["output_directory"] = str(r / "replay-model")
    else:
        c.update(run=str(r / "replay-model"), output_directory=str(r / "replay-score"))
    path = r / ("replay-" + stage + ".yaml")
    path.write_text(yaml.safe_dump(c))
    t = time.monotonic()
    with (r / ("replay-" + stage + ".log")).open("w") as log:
        subprocess.run(
            [sys.executable, "-m", "core.surrogates", stage, str(path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=600,
        )
    records.append({"stage": stage, "seconds": time.monotonic() - t})
t = time.monotonic()
with (r / "replay-predict.log").open("w") as log:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "core.surrogates",
            "predict",
            str(r / "replay-model/checkpoints/best"),
            str(r / "prepared"),
            "rate_unlabeled",
            "--fidelity",
            "lf",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
        timeout=600,
    )
records.append({"stage": "predict", "seconds": time.monotonic() - t})
checks = {}
a = np.load(r / "model/inference/best/rate_unlabeled_lf.npz")
b = np.load(r / "replay-model/inference/best/rate_unlabeled_lf.npz")
for k in a.files:
    np.testing.assert_array_equal(a[k], b[k])
    checks["unlabeled_prediction." + k] = "exact equality"
for name in ["prediction", "predictive"]:
    filename = "rate_validation_hf_best_" + name + ".npz"
    a = np.load(r / "score" / filename)
    b = np.load(r / "replay-score" / filename)
    for k in a.files:
        np.testing.assert_array_equal(a[k], b[k])
        checks[name + "." + k] = "exact equality"
(r / "replay-verification.json").write_text(
    json.dumps(
        {
            "commands": records,
            "checks": checks,
            "same_cpu_environment": True,
            "meaning": "One exact same-environment seeded replay; not cross-platform determinism",
        },
        indent=2,
    )
)
print("exact replay verified")
