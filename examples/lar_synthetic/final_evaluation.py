"""Single-use final test worker, invoked only by explicit finalization."""

from __future__ import annotations

import base64
import csv
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml
from diagnostics import draw_diagnostics
from finalization import validate_selection
from legend_optical_map_ml.config import load_optical_config
from legend_optical_map_ml.pipeline import prepare_optical_data
from legend_optical_map_ml.provider import OpticalDataset
from lifecycle import atomic_json, hashes, inherited_fds, read, sha
from training import independent_scores
from workflow import require, source_identity


def execute(output, command, name):
    with (output / f"{name}.log").open("w") as log:
        subprocess.run(
            [sys.executable, *command],
            cwd=output,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=120,
            pass_fds=inherited_fds(),
        )
    return [sys.executable, *command]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(source):
    selection, development = validate_selection(source)
    run = Path(selection["run"])
    source_identity(run)  # Verify interpreter/import roots before opening reserved labels.
    from core.surrogates.checkpoints import load_surrogate

    model = load_surrogate(run / "model/checkpoints/best")
    require(model.last_layer is not None, "Selected checkpoint lacks fitted BLL")
    output = source / "finalization"
    state = read(output / "attempt.json")
    require(state["status"] == "started", "Final worker requires a fresh started attempt")
    require(state["selection_sha256"] == sha(source / "selection.json"), "Selection changed")
    protocol = selection["test_protocol"]
    # Preparation itself opens test labels. This is strictly after explicit authorization.
    manifest = output / "selected-test.csv"
    write_csv(
        manifest,
        [
            dict(
                stp_file=str(source / "inputs" / row["file"]),
                tier="hf",
                **{
                    f"{a}_mm": value * 1000 for a, value in zip("xyz", row["center_m"], strict=True)
                },
            )
            for row in protocol["selected"]
        ],
    )
    config = yaml.safe_load((source / "data.yaml").read_text())
    for entry in config["source"]["manifests"]:
        entry["path"] = str(source / entry["path"])
    config["source"]["manifests"].append({"path": str(manifest), "role": "rate_test"})
    config.update(
        output_directory=str(output / "prepared"), cache_directory=str(output / "event-cache")
    )
    config["split"]["manifest"] = str(output / "split.json")
    (output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    prepare_optical_data(load_optical_config(output / "data.yaml"), workers=1)
    provider = OpticalDataset(output / "prepared/views/absolute")
    original = OpticalDataset(source / "prepared/views/absolute")
    require(provider.normalization() == original.normalization(), "Final normalization changed")
    require(not any(p == "evt_test" for p, _ in provider.view.available()), "evt_test was prepared")
    actual_ids = provider.theta("rate_test", "hf")[1]
    expected = {str(source / "inputs" / r["file"]) for r in protocol["selected"]}
    require(set(actual_ids) == expected, "Final test IDs differ from frozen selection")
    score = yaml.safe_load((run / "score.yaml").read_text())
    score.update(
        sets=["rate_test/hf"],
        donors="scored",
        seed=protocol["seed"],
        unblind_test=True,
        data_directory=str(output / "prepared/views/absolute"),
        output_directory=str(output / "score"),
    )
    benchmark = yaml.safe_load((run / "benchmark.yaml").read_text())
    benchmark.update(
        title="Selected synthetic model: final held-out HF test",
        partition="rate_test",
        unblind_test=True,
        output_directory=str(output / "benchmark"),
    )
    benchmark["models"][0].update(score=str(output / "score"), note=protocol["limitation"])
    for name, value in (("score", score), ("benchmark", benchmark)):
        (output / f"{name}.yaml").write_text(yaml.safe_dump(value, sort_keys=False))
    commands = [
        execute(output, ["-m", "core.surrogates", "score", str(output / "score.yaml")], "score"),
        execute(
            output,
            ["-m", "legend_optical_map_ml.benchmark", str(output / "benchmark.yaml")],
            "benchmark",
        ),
    ]
    stem = output / "score/rate_test_hf_best"
    with np.load(str(stem) + "_prediction.npz", allow_pickle=False) as z:
        prediction = dict(z)
    with np.load(str(stem) + "_predictive.npz", allow_pickle=False) as z:
        predictive = dict(z)
    ids = prediction["design_point_ids"].tolist()
    require(ids == actual_ids, "Scored test order changed")
    donors = prediction["donor_index"]
    require(
        np.all((donors >= 0) & (donors < len(ids))) and np.all(donors != np.arange(len(ids))),
        "Invalid final donor assignment",
    )
    hits, counts = [], []
    for name in ids:
        require(name in expected, "Unexpected test source")
        with h5py.File(name, "r") as h:
            events, detected = h["vtx/evtid"][:], h["stp/optical/evtid"][:]
            require(
                len(set(events)) == len(events) and set(detected).issubset(set(events)),
                "Invalid raw event identities",
            )
            require(len(events) == int(h["number_of_simulated_events"][()]), "Raw count mismatch")
            hits.append(len(set(detected)))
            counts.append(len(events))
    counts = np.asarray(counts)
    require(np.all(counts == protocol["photons_per_voxel"]), "Frozen photon count mismatch")
    np.testing.assert_array_equal(predictive["hits"], hits)
    np.testing.assert_array_equal(predictive["target_events"], counts)
    metrics = independent_scores(
        hits,
        counts,
        prediction["probability_draws"].astype(float),
        prediction["mean_probability"],
        predictive["mean"],
    )
    native = read(output / "score/score.json")["rows"][0]
    bench = read(output / "benchmark/benchmark.json")["models"][0]["scores"]
    for key in ("predictive_nll", "plugin_count_nll"):
        np.testing.assert_allclose(metrics[key], native[key], atol=1e-9, rtol=0)
    for key in ("count_nll", "mae", "rmse"):
        np.testing.assert_allclose(metrics[key], bench[key], atol=1e-9, rtol=0)
    diagnostics = draw_diagnostics(hits, counts, prediction["probability_draws"])
    rows = [
        dict(
            id=name,
            donor=ids[int(donors[j])],
            photons=int(counts[j]),
            hits=int(hits[j]),
            prediction=float(predictive["mean"][j]),
            lower_2sigma=float(predictive["lower_2"][j]),
            upper_2sigma=float(predictive["upper_2"][j]),
        )
        for j, name in enumerate(ids)
    ]
    write_csv(output / "test-predictions.csv", rows)
    # Export existing unlabeled own-photon predictions: this is a sampled map, not interpolation.
    inference = run / "model/inference/best/rate_unlabeled_lf.npz"
    shutil.copy2(inference, output / "map.npz")
    with np.load(inference, allow_pickle=False) as z:
        xyz, probability = z["coordinates"], z["mean_probability"]
        map_rows = [
            dict(
                id=str(name),
                x_m=float(x[0]),
                y_m=float(x[1]),
                z_m=float(x[2]),
                probability=float(p),
            )
            for name, x, p in zip(z["design_point_ids"], xyz, probability, strict=True)
        ]
    write_csv(output / "map.csv", map_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    points = axes[0].scatter(
        xyz[:, 0] * 1000, xyz[:, 1] * 1000, c=probability, cmap="viridis", s=100, vmin=0, vmax=1
    )
    fig.colorbar(points, ax=axes[0], label="Trained-weight probability")
    axes[0].set(xlabel="x (mm)", ylabel="y (mm)", title="Unlabeled sampled map (x-y projection)")
    x = np.arange(len(rows))
    axes[1].scatter(x, np.asarray(hits) / counts, marker="x", label="Observed HF fraction")
    axes[1].errorbar(
        x,
        predictive["mean"],
        yerr=[
            predictive["mean"] - predictive["lower_2"],
            predictive["upper_2"] - predictive["mean"],
        ],
        fmt="o",
        capsize=4,
        label="Prediction / conditional 95.45% interval",
    )
    axes[1].set(
        xlabel="Selected test voxel",
        ylabel="Detection fraction",
        ylim=(0, 1),
        title=f"Final HF test: {len(rows)} × {protocol['photons_per_voxel']} photons",
    )
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    fig.savefig(output / "map-and-test.png", dpi=150)
    plt.close(fig)
    validate_selection(
        source
    )  # Final read-only check: model/development evidence stayed unchanged.
    report = {
        "status": "verified; completion authority is attempt.json",
        "selection": selection,
        "sources": development["identity"],
        "configs": {
            name: (output / f"{name}.yaml").read_text() for name in ("data", "score", "benchmark")
        },
        "training_config": (run / "train.yaml").read_text(),
        "commands": commands,
        "verification": metrics,
        "draw_diagnostics": diagnostics,
        "test_rows": rows,
        "test_sha256": {name: sha(name) for name in ids},
        "map_rows": len(map_rows),
        "map_source": str(inference),
        "map_source_sha256": sha(inference),
        "scope": "Synthetic LF support model; not a detector qualification or fair comparison "
        "to LF2+HF rate models. Test results never guide this study's exploration.",
        "uncertainty": "Conditional last-layer plus binomial noise; excludes donor Monte Carlo "
        "error, non-final weights, training variability and misspecification.",
    }
    atomic_json(output / "final-report.json", report)
    warning = (
        "Mixed count NLL is draw-sensitive; do not infer convergence or a winner. "
        f"Flagged test voxels: {sum(diagnostics['unstable'])}/{len(rows)}."
    )
    md = (
        "# Final synthetic study report\n\n"
        + report["scope"]
        + "\n\n"
        + warning
        + "\n\n"
        + protocol["limitation"]
        + f" {len(protocol['excluded'])} test voxels outside the equal-count cohort are excluded. "
        "evt_test remains reserved and unused.\n\n" + report["uncertainty"] + "\n\n"
        f"The map contains {len(map_rows)} unlabeled positions, projected into x-y; it is not a "
        "continuous detector map. CSV coordinates are metres.\n\n"
        "![Map and final test](map-and-test.png)\n\n"
        f"Selected run: `{run}`; checkpoint best, step {selection['best_step']}.\n\n"
        f"Development rationale: {selection['reason']}\n\n"
        "```json\n" + json.dumps(metrics, indent=2) + "\n```\n\n"
        "Open map.csv/map.npz, test-predictions.csv and final-report.json for exact IDs, "
        "source paths, configs, revisions, donor assignments and independent arithmetic. "
        "attempt.json is the completion authority.\n"
    )
    (output / "report.md").write_text(md)
    encoded = base64.b64encode((output / "map-and-test.png").read_bytes()).decode()
    (output / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Final synthetic study</title>'
        "<style>body{font:17px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px;"
        "color:#302c47;background:#fcfaf6}pre{white-space:pre-wrap;overflow-wrap:anywhere;"
        "background:white;padding:20px}img{max-width:100%}</style>"
        "<h1>Final synthetic study</h1><p>"
        + html.escape(report["scope"])
        + "</p><p>"
        + html.escape(warning + " " + protocol["limitation"])
        + "</p>"
        + f'<img alt="Sampled map and final HF test" src="data:image/png;base64,{encoded}">'
        + "<h2>Reproducibility record</h2><pre>"
        + html.escape(json.dumps(report, indent=2))
        + "</pre>"
    )
    # The journal is last. No failed worker may make a partial report discoverably complete.
    state.update(
        status="complete",
        artifacts={
            name: sha(output / name)
            for name in (
                "report.html",
                "report.md",
                "final-report.json",
                "map.csv",
                "map.npz",
                "test-predictions.csv",
                "map-and-test.png",
                "data.yaml",
                "score.yaml",
                "benchmark.yaml",
                "score.log",
                "benchmark.log",
                "selected-test.csv",
                "split.json",
            )
        },
    )
    state["artifacts"].update(hashes(output, output / "score"))
    state["artifacts"].update(hashes(output, output / "benchmark"))
    require(
        read(output / "attempt.json")["status"] == "started",
        "Attempt was stopped before publication",
    )
    atomic_json(output / "attempt.json", state)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
