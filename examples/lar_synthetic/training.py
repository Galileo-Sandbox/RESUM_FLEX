"""Run the pinned scientific commands; independently check their saved count evidence."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from tempfile import mkdtemp

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml
from legend_optical_map_ml.provider import OpticalDataset
from lifecycle import atomic_json, hashes, inherited_fds, verify, verify_identity
from synthetic import assert_roles, defaults, development_hashes, generate, write_json
from workflow import prepare_and_inspect, recount_provider, require, source_identity

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepared_fingerprint(source):
    """Only development artifacts; never traverse reserved outcome files."""
    paths = [
        source / name
        for name in (
            "report.json",
            "runtime.json",
            "input-index.json",
            "generation-config.json",
            "role-audit.json",
            "data.yaml",
        )
    ]
    for directory in (source / "prepared", source / "event-cache"):
        paths.extend(p for p in directory.rglob("*") if p.is_file())
    return {str(p.relative_to(source)): digest(p) for p in sorted(paths)}


def validate_prepared(source, *, internal=False):
    report = read_json(source / "report.json")
    require(
        report["status"] == ("prepared-for-training" if internal else "complete"),
        "Prepared source is incomplete; supply a completed lar-demo run",
    )
    require(report["stage"] == "prepared-development-only", "Wrong preparation stage")
    runtime = read_json(source / "runtime.json")
    for name, spec in defaults()["sources"].items():
        if name == "framework" and runtime[name].get("mode") == "integrated":
            from bootstrap import integrated_source

            require(
                integrated_source(Path(runtime[name]["path"])) == runtime[name],
                "Prepared integrated framework source changed",
            )
            continue
        require(
            runtime[name]["observed_commit"] == spec["commit"],
            f"Prepared source uses a different {name} revision",
        )
    rows = read_json(source / "input-index.json")
    assert_roles(rows, read_json(source / "generation-config.json")["volume"]["voxel_half_width"])
    for row in rows:
        expected = source / "inputs" / ("reserved" if row["reserved"] else "development")
        require(
            (source / "inputs" / row["file"]).resolve().is_relative_to(expected.resolve()),
            "Input path escapes its declared development/reserved boundary",
        )
    require(
        development_hashes(source, rows) == report["development_sha256"],
        "Development input contents changed since preparation",
    )
    require(
        digest(source / "data.yaml") == report["data_config_sha256"], "Preparation config changed"
    )
    # Check cached labels and features against raw development evidence before training.
    recounts, _ = recount_provider(source, rows)
    require(len(recounts) == report["prepared_files"], "Prepared file count changed")
    return report, rows


def scoring_view(source, output, rows):
    """A row subset of the pinned view format; features/cache/normalization stay identical."""
    provider = OpticalDataset(source / "prepared/views/absolute")
    candidates = [r for r in rows if r["role"] == "rate_validation" and r["fidelity"] == "hf"]
    require(bool(candidates), "No HF validation inputs")
    # Choose by counts only, before model outcomes; ties prefer the larger photon count.
    counts = {r["photons"] for r in candidates}
    count = max(counts, key=lambda n: (sum(r["photons"] == n for r in candidates), n))
    selected = [
        (source / "inputs" / r["file"]).resolve() for r in candidates if r["photons"] == count
    ]
    require(len(selected) >= 2, "Donor scoring needs at least two equal-count HF voxels")
    view = provider.view
    require(
        all(not p.endswith("test") for p, _ in view.available()),
        "Reserved test rows reached the prepared view",
    )
    mask = np.array(
        [
            view.partitions[int(row["partition"])] != "rate_validation" or Path(path) in selected
            for row, path in zip(view.rows, view.paths(view.rows), strict=True)
        ]
    )
    folder = output / "scoring-view"
    folder.mkdir()
    np.save(folder / "view.npy", view.rows[mask])
    meta = copy.deepcopy(view.meta)
    write_json(folder / "view.json", meta)
    derived = OpticalDataset(folder)
    batch, _ = derived.load("rate_validation", "hf")
    require(
        np.all(batch.events_per_design_point == count), "Scoring view has unequal photon counts"
    )
    require(derived.normalization() == provider.normalization(), "Normalization changed")
    return {
        "rule": "largest group with equal declared photon counts; tie: larger photon count",
        "photons_per_voxel": count,
        "selected": derived.theta("rate_validation", "hf")[1],
        "excluded": [
            str((source / "inputs" / r["file"]).resolve())
            for r in candidates
            if r["photons"] != count
        ],
        "view_sha256": {name: digest(folder / name) for name in ("view.json", "view.npy")},
        "limitation": "Two voxels prove arithmetic and lifecycle only; correlation and coverage "
        "are not meaningful quality estimates."
        if len(selected) == 2
        else "Small synthetic demonstration; not detector qualification.",
    }


def prepare_training(output):
    if (output / "training-report.json").exists():
        verify_identity(output)
        report = read_json(output / "training-report.json")
        require(report["status"] != "complete", "Completed runs are immutable")
        return report
    identity = source_identity(output)
    requested = read_json(output / "request.json")["prepared_run"]
    internal = requested is None
    source = Path(requested) if requested else output / "preparation"
    if internal:
        source.mkdir()
        shutil.copy2(output / "runtime.json", source / "runtime.json")
        rows = generate(source)
        prep = prepare_and_inspect(source, rows)
        prep["status"] = "prepared-for-training"
        prep["paths"].pop("notebook", None)
        write_json(source / "report.json", prep)
    require(
        not (source / "selection.json").exists(),
        "This preparation has a frozen selection; further training requires a new study",
    )
    prep, rows = validate_prepared(source, internal=internal)
    before = prepared_fingerprint(source)
    selection = scoring_view(source, output, rows)
    report = {
        "stage": "support-model-hf-validation",
        "status": "pending",
        "identity": identity,
        "prepared_source": str(source),
        "prepared_internal": internal,
        "preparation_report_sha256": digest(source / "report.json"),
        "preparation_identity": prep["identity"],
        "generation_seed": prep["seed"],
        "development_sha256": prep["development_sha256"],
        "prepared_fingerprint": before,
        "scoring_selection": selection,
        "training_pool": "evt_train/lf only; support-model demonstration",
        "selection_pool": "evt_validation/lf",
        "scoring_pool": "rate_validation/hf subset",
        "test_outcome_policy": (
            "reserved outcome files never loaded, hashed or scored; "
            "empty test-report placeholders are fingerprinted"
        ),
        "donor_monte_carlo_error": "not quantified and not included in last-layer uncertainty",
        "commands": [],
    }
    config = yaml.safe_load((HERE / "training.yaml").read_text())
    request = read_json(output / "request.json")
    report["profile"] = request.get("profile", "demo")
    if report["profile"] == "research":
        profile = tomllib.loads((HERE / "research.toml").read_text())
        config["model"]["last_layer"].update(profile["posterior"])
        require(
            len(selection["selected"]) >= 16,
            "Research comparison needs at least 16 validation voxels",
        )
    config.update(
        data_directory=str(source / "prepared/views/absolute"),
        output_directory=str(output / "model"),
    )
    score = dict(
        run=str(output / "model"),
        checkpoints=["best"],
        sets=["rate_validation/hf"],
        donors="scored",
        seed=0,
        threads=1,
        unblind_test=False,
        data_directory=str(output / "scoring-view"),
        output_directory=str(output / "score"),
    )
    benchmark = dict(
        title="Synthetic support-model demonstration",
        partition="rate_validation",
        fidelity="hf",
        unblind_test=False,
        rate_unit=1.0,
        output_directory=str(output / "benchmark"),
        models=[
            dict(
                label="Small LF support MLP",
                kind="event_model",
                run=str(output / "model"),
                score=str(output / "score"),
                event_inputs="donors",
                note=selection["limitation"],
            )
        ],
    )
    if request.get("proposal"):
        from trials import apply_diff, validate_proposal

        proposal = validate_proposal(output / "proposal.json")
        parent = Path(proposal["baseline"])
        config = apply_diff(
            read_json(parent / "training-report.json")["resolved_training"], proposal["config_diff"]
        )
        config.update(
            data_directory=str(source / "prepared/views/absolute"),
            output_directory=str(output / "model"),
        )
        score = yaml.safe_load((parent / "score.yaml").read_text())
        score.update(
            run=str(output / "model"),
            data_directory=str(output / "scoring-view"),
            output_directory=str(output / "score"),
        )
        benchmark = yaml.safe_load((parent / "benchmark.yaml").read_text())
        benchmark["output_directory"] = str(output / "benchmark")
        benchmark["models"][0].update(run=str(output / "model"), score=str(output / "score"))
        report["proposal"] = {
            "path": request["proposal"],
            "sha256": digest(output / "proposal.json"),
            "baseline": proposal["baseline"],
            "baseline_sha256": proposal["baseline_sha256"],
            "config_diff": proposal["config_diff"],
            "validation_use": proposal["validation_use"],
        }
    benchmark["models"][0]["label"] = f"Small LF support {config['model']['kind']} / BLL"
    for name, value in (("train", config), ("score", score), ("benchmark", benchmark)):
        path = output / f"{name}.yaml"
        path.write_text(yaml.safe_dump(value, sort_keys=False))
    report["config_sha256"] = {
        f"{n}.yaml": digest(output / f"{n}.yaml") for n in ("train", "score", "benchmark")
    }
    atomic_json(output / "training-report.json", report)
    return report


def run_stage(output, stage):
    report_path = output / "training-report.json"
    report = read_json(report_path)
    source = Path(report["prepared_source"])
    commands = {
        "train": ["-m", "core.surrogates", "train", str(output / "train.yaml")],
        "predict": [
            "-m",
            "core.surrogates",
            "predict",
            str(output / "model/checkpoints/best"),
            str(source / "prepared/views/absolute"),
            "rate_unlabeled",
            "--fidelity",
            "lf",
        ],
        "score": ["-m", "core.surrogates", "score", str(output / "score.yaml")],
        "benchmark": ["-m", "legend_optical_map_ml.benchmark", str(output / "benchmark.yaml")],
    }
    require(report["status"] != "complete", "Completed runs are immutable; start a new run")
    verify_identity(output)
    order = ["train", "predict", "score", "benchmark"]
    previous = [r for r in report["commands"] if r["stage"] == stage]
    if previous and previous[-1]["status"] == "finished":
        verify(output, previous[-1]["artifacts"])
        print(f"{stage}: reusing verified completed stage (no execution)")
        return
    require(
        stage != "train" or not (source / "selection.json").exists(),
        "Study selection is frozen; no unfinished training may start",
    )
    require(
        all(
            any(r["stage"] == prior and r["status"] == "finished" for r in report["commands"])
            for prior in order[: order.index(stage)]
        ),
        "Earlier stages have not completed",
    )
    folder = (
        output
        / {
            "train": "model",
            "score": "score",
            "benchmark": "benchmark",
            "predict": "model/inference",
        }[stage]
    )
    if previous or folder.exists():
        require(
            stage != "train",
            "Interrupted training has no successful receipt. Partial "
            "optimizer/RNG resume is unsupported; no training was restarted. Preserve "
            "this run and explicitly start a new run if needed.",
        )
        attempts = output / "attempts"
        attempts.mkdir(exist_ok=True)
        require(
            len(list(attempts.glob(f"{stage}-*"))) < 3,
            f"{stage} recovery retry limit reached (three archived attempts)",
        )
        archive = Path(mkdtemp(prefix=f"{stage}-", dir=attempts))
        if folder.exists():
            folder.rename(archive / "partial-output")
        log_path = output / f"{stage}.log"
        if log_path.exists():
            log_path.rename(archive / log_path.name)
        report.setdefault("attempts", []).extend(
            [{**entry, "archive": str(archive)} for entry in previous]
        )
        report["commands"] = [r for r in report["commands"] if r["stage"] != stage]

    command = [sys.executable, *commands[stage]]
    entry = dict(stage=stage, command=command, status="running")
    report["commands"].append(entry)
    report["status"] = f"running {stage}"
    atomic_json(report_path, report)
    started = time.monotonic()
    with (output / f"{stage}.log").open("w") as log:
        result = subprocess.run(
            command,
            cwd=output,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=120,
            check=False,
            pass_fds=inherited_fds(),
        )
    entry.update(
        returncode=result.returncode,
        wall_seconds=time.monotonic() - started,
        status="finished" if result.returncode == 0 else "failed",
    )
    if result.returncode == 0:
        entry["artifacts"] = hashes(output, folder)
    report["status"] = (
        f"{stage} finished; verification pending" if result.returncode == 0 else "failed"
    )
    atomic_json(report_path, report)
    require(result.returncode == 0, f"{stage} failed: inspect {output / (stage + '.log')}")
    if os.environ.get("RESUM_STOP_AFTER") == stage:
        raise RuntimeError(
            f"Stopped after durable {stage} receipt. Recover this same run with --resume."
        )
    print(f"{stage}: finished in {entry['wall_seconds']:.1f} s; {output / (stage + '.log')}")


def log_binomial(k, n, p):
    """Independent scalar log mass oracle (no production scorer or scipy.stats)."""
    require(0 <= k <= n and n > 0 and 0 < p < 1, "Invalid count/probability")
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def independent_scores(hits, trials, draws, plugin, fraction_mean):
    mixtures, trained, benchmark = [], [], []
    for j, (k, n) in enumerate(zip(hits, trials, strict=True)):
        masses = [log_binomial(int(k), int(n), float(p)) for p in draws[:, j]]
        peak = max(masses)
        mixtures.append(-(peak + math.log(sum(math.exp(v - peak) for v in masses) / len(masses))))
        trained.append(-log_binomial(int(k), int(n), float(plugin[j])))
        benchmark.append(-log_binomial(int(k), int(n), float(fraction_mean[j])))
    residual = np.asarray(fraction_mean) - np.asarray(hits) / trials
    return dict(
        predictive_nll=float(np.mean(mixtures)),
        plugin_count_nll=float(np.mean(trained)),
        count_nll=float(np.mean(benchmark)),
        mae=float(np.abs(residual).mean()),
        rmse=float(np.sqrt(np.mean(residual**2))),
        per_voxel_mixture_nll=mixtures,
    )


def verify_training(output):
    report = read_json(output / "training-report.json")
    if report["status"] == "verified; notebook completion pending":
        verify_identity(output)
        verify(output, report["artifact_sha256"])
        plot_diagnostics_recovered(output, report)
        return report
    require(
        report["status"] == "benchmark finished; verification pending",
        "Already verified or incomplete; completed results are immutable",
    )
    require(
        [r["stage"] for r in report["commands"]] == ["train", "predict", "score", "benchmark"],
        "Lifecycle stages missing or out of order",
    )
    require(all(r.get("returncode") == 0 for r in report["commands"]), "Incomplete stage")
    source = Path(report["prepared_source"])
    require(
        prepared_fingerprint(source) == report["prepared_fingerprint"],
        "Prepared artifacts changed during training",
    )
    rows = read_json(source / "input-index.json")
    require(
        development_hashes(source, rows) == report["development_sha256"],
        "Development inputs changed during training",
    )
    for name, expected in report["config_sha256"].items():
        require(digest(output / name) == expected, "Run configuration changed")
    for name, expected in report["scoring_selection"]["view_sha256"].items():
        require(digest(output / "scoring-view" / name) == expected, "Scoring view changed")
    experiment = read_json(output / "model/experiment.json")
    require(experiment["test_data"] == "Not loaded", "Training loaded test data")
    stem = "rate_validation_hf_best"
    with np.load(output / "score" / f"{stem}_prediction.npz", allow_pickle=False) as saved:
        prediction = {k: saved[k] for k in saved.files}
    with np.load(output / "score" / f"{stem}_predictive.npz", allow_pickle=False) as saved:
        predictive = {k: saved[k] for k in saved.files}
    ids = prediction["design_point_ids"].tolist()
    require(ids == report["scoring_selection"]["selected"], "Scored IDs/order mismatch")
    donors = prediction["donor_index"]
    require(
        np.all((donors >= 0) & (donors < len(ids))) and np.all(donors != np.arange(len(ids))),
        "Invalid donor or self-donor",
    )
    hits, trials, raw = [], [], []
    for name in ids:
        require(str(Path(name).resolve()) in report["scoring_selection"]["selected"], "Unknown ID")
        with h5py.File(name, "r") as h:
            events = h["vtx/evtid"][:]
            records = h["stp/optical/evtid"][:]
            require(len(set(events)) == len(events), "Duplicate emitted event ID")
            require(set(records).issubset(set(events)), "Detection has unknown event ID")
            n, k = len(events), len(set(records))
            require(n == int(h["number_of_simulated_events"][()]), "Raw photon count mismatch")
        hits.append(k)
        trials.append(n)
        raw.append(dict(file=name, photons=n, positive_events=k, hit_records=len(records)))
    hits, trials = np.array(hits), np.array(trials)
    require(np.all(trials == trials[donors]), "Unequal donor photon counts")
    np.testing.assert_array_equal(predictive["hits"], hits)
    np.testing.assert_array_equal(predictive["target_events"], trials)
    draws = prediction["probability_draws"].astype(float)
    verified = independent_scores(
        hits, trials, draws, prediction["mean_probability"], predictive["mean"]
    )
    native = read_json(output / "score/score.json")["rows"][0]
    benchmark = read_json(output / "benchmark/benchmark.json")["models"][0]["scores"]
    for key in ("predictive_nll", "plugin_count_nll"):
        np.testing.assert_allclose(verified[key], native[key], atol=1e-9, rtol=0)
    for key in ("count_nll", "mae", "rmse"):
        np.testing.assert_allclose(verified[key], benchmark[key], atol=1e-9, rtol=0)
    # Validate saved own-photon unlabeled predictions, which have no observed outcomes.
    inference = output / "model/inference/best/rate_unlabeled_lf.npz"
    with np.load(inference, allow_pickle=False) as saved:
        provider = OpticalDataset(source / "prepared/views/absolute")
        require(
            saved["design_point_ids"].tolist() == provider.theta("rate_unlabeled", "lf")[1],
            "Unlabeled prediction IDs mismatch",
        )
        p = saved["mean_probability"]
        require(np.all(np.isfinite(p) & (p > 0) & (p < 1)), "Invalid unlabeled predictions")
        inference_count = len(p)
    report.update(
        status="verified; notebook completion pending",
        verification=verified,
        raw_hf_counts=raw,
        donor_index=donors.tolist(),
        best_step=native["step"],
        unlabeled_predictions=inference_count,
        history=read_json(output / "model/history.json"),
        per_voxel=[
            dict(
                **r,
                donor=ids[int(donors[j])],
                trained_weight_probability=float(prediction["mean_probability"][j]),
                posterior_probability_mean=float(draws[:, j].mean()),
                predictive_fraction_mean=float(predictive["mean"][j]),
                predictive_fraction_sd=float(predictive["sigma"][j]),
                z=float((hits[j] / trials[j] - predictive["mean"][j]) / predictive["sigma"][j]),
            )
            for j, r in enumerate(raw)
        ],
    )
    report["artifact_sha256"] = {
        str(p.relative_to(output)): digest(p)
        for folder in ("model", "score", "benchmark", "scoring-view")
        for p in sorted((output / folder).rglob("*"))
        if p.is_file()
    }
    from diagnostics import plot_diagnostics, saved_diagnostics

    report["diagnostics"] = saved_diagnostics(report, prediction, predictive)
    report["resolved_training"] = experiment["resolved_config"]
    report["rng"] = {
        "training": experiment["resolved_config"]["training"]["seed"],
        "posterior_and_count": experiment["resolved_config"]["model"]["last_layer"]["seed"],
        "donor": read_json(output / "score/score.json")["resolved_config"]["seed"],
    }
    import platform

    import torch

    report["runtime_provenance"] = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": "cpu",
        "threads": 1,
    }
    atomic_json(output / "training-report.json", report)
    plot_diagnostics(output, report)
    plot_training(output, report)
    return report


def plot_diagnostics_recovered(output, report):
    from diagnostics import plot_diagnostics

    plot_diagnostics(output, report)
    plot_training(output, report)


def plot_training(output, report):
    rows = report["per_voxel"]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    x = np.arange(len(rows))
    ax.scatter(
        x - 0.08,
        [r["positive_events"] / r["photons"] for r in rows],
        label="Observed unique detections / photons",
        color="#176B87",
        s=65,
    )
    ax.errorbar(
        x + 0.08,
        [r["predictive_fraction_mean"] for r in rows],
        yerr=[r["predictive_fraction_sd"] for r in rows],
        fmt="o",
        capsize=6,
        label="Predictive fraction mean ± 1 SD",
        color="#D66A32",
    )
    ax.set(
        xticks=x[:: max(1, len(rows) // 8)],
        xticklabels=[
            f"Voxel {j + 1}\n{rows[j]['positive_events']} / {rows[j]['photons']}"
            for j in range(0, len(rows), max(1, len(rows) // 8))
        ],
        ylabel="Detection fraction",
        ylim=(0, 1),
        title=(
            "HF validation with other-voxel photons\n"
            "Pipeline demonstration, not model qualification"
        ),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9, ncol=2)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "validation.png", dpi=150)
    plt.close(fig)
