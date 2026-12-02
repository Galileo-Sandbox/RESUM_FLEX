"""Read saved LAr evidence without dependencies, installs, training or run writes."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_hashes(root, hashes):
    root = root.resolve()
    require(bool(hashes), "Missing integrity evidence")
    for name, expected in hashes.items():
        path = (root / name).resolve()
        require(
            path.is_relative_to(root) and "reserved" not in path.relative_to(root).parts,
            "Unsafe or reserved artifact path",
        )
        require(sha(path) == expected, f"Artifact changed: {path}")


def load_run(run):
    run = Path(run).resolve()
    r = read(run / "training-report.json")
    require(r.get("status") == "complete", "Run is incomplete; inspect its logs without comparing")
    require(r.get("stage") == "support-model-hf-validation", "Unsupported scientific stage")
    if r.get("diagnostics"):
        require(
            (run / "training-report.sha256").read_text().strip()
            == sha(run / "training-report.json"),
            "Training report changed or lacks completion checksum",
        )
        check_hashes(run, r["completed_artifacts"])
    check_hashes(run, r["artifact_sha256"])
    check_hashes(run, r["config_sha256"])
    source = Path(r["prepared_source"])
    require(
        sha(source / "report.json") == r["preparation_report_sha256"], "Preparation report changed"
    )
    check_hashes(source, r["prepared_fingerprint"])
    check_hashes(source / "inputs", r["development_sha256"])
    notebook = read(run / "lar_synthetic_training.executed.ipynb")
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    require(
        cells
        and all(
            c.get("execution_count") is not None
            and not any(o.get("output_type") == "error" for o in c.get("outputs", []))
            for c in cells
        ),
        "Notebook did not complete",
    )
    require(
        read(run / "model/experiment.json")["test_data"] == "Not loaded", "Test data was loaded"
    )
    return r


def compatibility(run, report):
    require(
        report.get("diagnostics", {}).get("version") == 1,
        "Historical run lacks saved draw diagnostics; inspect it but do not rank it",
    )
    source = Path(report["prepared_source"])
    native = read(Path(run) / "score/score.json")
    row = native["rows"][0]
    generation = read(source / "generation-config.json")
    view = read(Path(run) / "scoring-view/view.json")
    protocol = copy.deepcopy(report["resolved_training"])
    for key in ("data_directory", "output_directory"):
        protocol.pop(key, None)
    for key in ("seed", "n_steps", "learning_rate"):
        protocol["training"].pop(key, None)
    protocol["model"]["architecture"].pop("hidden_dims", None)
    return {
        "volume_and_generation": generation,
        "fixed_training_protocol": protocol,
        "split_and_preparation": {
            "report": report["preparation_report_sha256"],
            "files": report["prepared_fingerprint"],
            "development": report["development_sha256"],
        },
        "scoring_view": report["scoring_selection"]["view_sha256"],
        "ordered_ids_and_counts": [
            (r["file"], r["positive_events"], r["photons"]) for r in report["raw_hf_counts"]
        ],
        "donor_protocol": row["event_inputs"],
        "scoring_protocol": {
            k: v
            for k, v in native["resolved_config"].items()
            if k not in {"run", "output_directory", "data_directory"}
        },
        "count_measure": [row["predictive_distribution"], row["nll_measure"], row["weighting"]],
        "draw_protocol": row["uncertainty"],
        "normalization": view["normalization"],
        "pools": [report[k] for k in ("training_pool", "selection_pool", "scoring_pool")],
        "sources": {
            k: report["identity"]["sources"][k]["observed_commit"]
            for k in ("framework", "application")
        },
        "implementation": report["identity"]["sources"]["example"]["files_sha256"],
        "runtime": report.get("runtime_provenance"),
    }


def diagnose(run):
    r = load_run(run)
    return {
        "run": str(Path(run).resolve()),
        "report_sha256": sha(Path(run) / "training-report.json"),
        "status": r["status"],
        "validation_voxels": len(r["per_voxel"]),
        "verification": r["verification"],
        "diagnostics": r.get(
            "diagnostics", {"evidence_gap": "Historical run has no saved Monte Carlo diagnostics"}
        ),
        "rng": r.get("rng", "unknown"),
        "trial_lineage": r.get("proposal", None),
        "scope": (
            "Synthetic validation only; no test outcomes. No model-quality winner is established."
        ),
    }


def compare(left, right):
    a, b = load_run(left), load_run(right)
    ca, cb = compatibility(left, a), compatibility(right, b)
    mismatch = [key for key in ca if ca[key] != cb[key]]
    require(not mismatch, "Cannot compare: incompatible " + ", ".join(mismatch))
    require(
        len(a["per_voxel"]) >= 16,
        "At least 16 compatible validation voxels required; two-voxel demo cannot rank models",
    )
    flags = [sum(r["diagnostics"]["draw_diagnostics"]["unstable"]) for r in (a, b)]
    return {
        "left": str(Path(left).resolve()),
        "right": str(Path(right).resolve()),
        "compatible": True,
        "validation_voxels": len(a["per_voxel"]),
        "difference_right_minus_left": {
            key: b["verification"][key] - a["verification"][key]
            for key in ("predictive_nll", "plugin_count_nll", "count_nll", "mae", "rmse")
        },
        "unstable_nll_voxels": flags,
        "predictive_nll_conclusion": "withheld: Monte Carlo instability in one or both runs"
        if any(flags)
        else "descriptive difference only; stability checks do not establish convergence",
        "winner": None,
        "interpretation": (
            "All voxels retained. Paired on this validation fixture and donor "
            "assignment only. No significance or generalization claim; validation "
            "used for proposal is not independent confirmation."
        ),
        "regions": {"left": a["diagnostics"]["regions"], "right": b["diagnostics"]["regions"]},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("diagnose", "compare"))
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    try:
        require(
            len(args.runs) == (1 if args.action == "diagnose" else 2),
            "diagnose needs one run; compare needs two",
        )
        result = diagnose(args.runs[0]) if args.action == "diagnose" else compare(*args.runs)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        p.exit(2, f"Study evidence unavailable: {error}\n")


if __name__ == "__main__":
    main()
