#!/usr/bin/env python3
"""Render the video plot from saved pilot predictions, in photons per 1,000.

This changes display units only. It does not train, score, or open held-out data.
Only the derived image and file hashes are published, not the source arrays.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.run / "score/rate_validation_hf_best_predictive.npz"
    saved = np.load(source)
    observed = saved["hits"] / saved["target_events"]
    mean, lower, upper = (saved[k] for k in ("mean", "lower_2", "upper_2"))
    report = json.loads((args.run / "verification.json").read_text())
    np.testing.assert_allclose(np.mean(abs(mean - observed)), report["mae"], rtol=1e-10)
    constant = report["constant_training_rate"]
    scale = 1000.0
    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    positions = np.arange(len(observed))
    axes[0].plot(positions, observed * scale, "o", color="#147c7c", label="Observed detections")
    axes[0].errorbar(
        positions,
        mean * scale,
        yerr=np.vstack((mean - lower, upper - mean)) * scale,
        fmt=".",
        color="#6e49a1",
        label="Model: 95.45% predictive interval",
    )
    axes[0].axhline(constant * scale, color="#777777", ls="--", label="Training-set average")
    axes[0].set(
        xlabel="Validation position",
        ylabel="Detected photons per 1,000",
        title="32 validation positions",
    )
    axes[0].legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    axes[1].scatter(observed * scale, mean * scale, color="#147c7c")
    limit = max(observed.max(), mean.max()) * scale * 1.1
    axes[1].plot([0, limit], [0, limit], "--", color="#555555")
    axes[1].set(
        xlabel="Observed photons per 1,000",
        ylabel="Predicted photons per 1,000",
        title="How close are the predictions?",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    metadata = {
        "source_file": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "image_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "transformation": (
            "All observed/predicted rates and saved predictive bounds multiplied by 1000; "
            "canonical tutorial uses 100 for percent."
        ),
        "predictive_interval_nominal_probability": 0.9545,
        "measurements_recomputed": False,
        "validation": (
            "Saved mean absolute error matches the recorded pilot report before unit conversion."
        ),
    }
    args.output.with_suffix(".provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
