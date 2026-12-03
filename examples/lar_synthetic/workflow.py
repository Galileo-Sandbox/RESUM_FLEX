"""Real application preparation, independent recounts and development-only exploration."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from legend_optical_map_ml.config import load_optical_config
from legend_optical_map_ml.pipeline import prepare_optical_data
from legend_optical_map_ml.provider import OpticalDataset
from synthetic import development_hashes, preflight, write_json

COLORS = {
    "evt_train": "#176B87",
    "evt_validation": "#42A5A1",
    "rate_unlabeled": "#8C66B0",
    "rate_train": "#D66A32",
    "rate_validation": "#C29D30",
    "evt_test": "#A5ACB2",
    "rate_test": "#707880",
}


def source_identity(output: Path) -> dict:
    import legend_optical_map_ml

    import core
    import core.surrogates
    import data
    import schemas.data_models

    runtime = json.loads((output / "runtime.json").read_text())
    modules = {
        "application": Path(legend_optical_map_ml.__file__).resolve(),
        "framework": Path(schemas.data_models.__file__).resolve(),
    }
    for name, path in modules.items():
        if not path.is_relative_to(Path(runtime[name]["path"]).resolve()):
            raise RuntimeError(f"Wrong {name} import: {path}")
    for module in (core, core.surrogates, data):
        if (
            not Path(module.__file__)
            .resolve()
            .is_relative_to(Path(runtime["framework"]["path"]).resolve())
        ):
            raise RuntimeError(f"Wrong framework import: {module.__file__}")
    if (
        "environment" in runtime
        and Path(sys.prefix).resolve() != Path(runtime["environment"]["path"]).resolve()
    ):
        raise RuntimeError("Wrong runtime environment prefix")
    return {
        "sources": runtime,
        "module_paths": {
            **{k: str(v) for k, v in modules.items()},
            "core": str(Path(core.__file__).resolve()),
            "surrogates": str(Path(core.surrogates.__file__).resolve()),
            "data": str(Path(data.__file__).resolve()),
        },
        "sys_prefix": sys.prefix,
        "python": sys.executable,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("resum-flex", "legend-optical-map-ml", "numpy", "h5py", "matplotlib")
        },
    }


def region_of(row: dict) -> str:
    return "x_negative" if row["center_m"][0] < 0 else "x_positive"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sampling_summary(rows: list[dict]) -> dict:
    """Count sampled positions and declared photons; never consult outcome labels."""
    result = {}
    for region in ("x_negative", "x_positive"):
        selected = [r for r in rows if not r["reserved"] and region_of(r) == region]
        result[region] = {
            "unique_positions": len({tuple(r["center_m"]) for r in selected}),
            "files": len(selected),
            "photons": sum(r["photons"] for r in selected),
            "lf_photons": sum(r["photons"] for r in selected if r["fidelity"] == "lf"),
            "hf_photons": sum(r["photons"] for r in selected if r["fidelity"] == "hf"),
        }
    return result


def plot_sampling(output: Path, rows: list[dict], summary: dict) -> None:
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(13, 5.5), facecolor="#FAFBFD")
    ax = fig.add_subplot(121, projection="3d")
    for role in COLORS:
        selected = [r for r in rows if r["role"] == role and not r["reserved"]]
        if not selected:
            continue
        xyz = np.asarray([r["center_m"] for r in selected]) * 1000
        ax.scatter(
            *xyz.T,
            color=COLORS[role],
            s=50,
            marker="x" if role == "rate_train" else "o",
            label=role,
        )
    ax.set(
        xlabel="x (mm)",
        ylabel="y (mm)",
        zlabel="z (mm)",
        title="Development positions\nHF crosses share LF input positions",
    )
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(-0.12, 1.0))
    ax.view_init(elev=24, azim=-57)
    grid = fig.add_gridspec(2, 2)
    for index, (key, title) in enumerate(
        [
            ("unique_positions", "Unique sampled positions"),
            ("photons", "Photons: LF + HF, labeled + unlabeled"),
        ]
    ):
        chart = fig.add_subplot(grid[index, 1])
        values = [summary[r][key] for r in ("x_negative", "x_positive")]
        bars = chart.barh(["x < 0", "x > 0"], values, color=["#176B87", "#D66A32"])
        chart.bar_label(bars, labels=[f"{v:,}" for v in values], padding=6)
        chart.set(xlim=(0, max(values) * 1.2), title=title)
        chart.grid(axis="x", alpha=0.15)
        chart.set_axisbelow(True)
    fig.suptitle("Equal-volume halves, unequal sampling", fontsize=18, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.96, top=0.81, bottom=0.12, wspace=0.3, hspace=0.6)
    fig.savefig(output / "sampling.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor="#FAFBFD")
    roles = list(COLORS)
    for row in rows:
        role = row["role"]
        ax.scatter(
            row["center_m"][0] * 1000,
            roles.index(role),
            color=COLORS[role],
            marker="x" if row["reserved"] else "o",
            s=70,
        )
    ax.axvline(0, color="#AAB1B9", linestyle="--")
    ax.axhspan(4.5, 6.5, color="#E5E8EC", alpha=0.7)
    ax.set(
        yticks=range(len(roles)),
        yticklabels=roles,
        xlabel="Voxel centre x (mm)",
        title="Roles are assigned before preparation; grey test rows stay reserved",
    )
    fig.text(
        0.99,
        0.015,
        "Positions only — no test outcomes read",
        ha="right",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output / "roles.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def recount_provider(output: Path, rows: list[dict]) -> tuple[list[dict], dict]:
    """Independently align raw event IDs and compare actual provider batches and features."""
    provider = OpticalDataset(output / "prepared")
    absolute = OpticalDataset(output / "prepared/views/absolute")
    index = {
        (output / "inputs" / row["file"]).resolve(): row for row in rows if not row["reserved"]
    }
    recounts, example = [], {}
    training_phi, training_centers = [], []
    for role, fidelity in sorted(provider.view.available()):
        if role.endswith("test"):
            raise AssertionError("Reserved test role reached provider")
        labeled = role != "rate_unlabeled"
        batch, provenance = provider.load(role, fidelity, labels=labeled)
        absolute_batch, _ = absolute.load(role, fidelity, labels=labeled)
        paths = provider.view.paths(provider.view.select(role, fidelity))
        for b, source in enumerate(paths):
            path = Path(source).resolve()
            row = index[path]  # Fail closed if the provider included an undeclared file.
            with h5py.File(path, "r") as h:
                ids = h["vtx/evtid"][:]
                n = len(ids)
                require(
                    n == int(h["number_of_simulated_events"][()]) == row["photons"],
                    f"Raw photon count mismatch: {path}",
                )
                require(
                    int(batch.events_per_design_point[b]) == n, f"Provider count mismatch: {path}"
                )
                positions = np.column_stack([h[f"vtx/{a}loc"][:] for a in "xyz"])
                particle_ids = h["particles/evtid"][:].tolist()
                lookup = {event: i for i, event in enumerate(particle_ids)}
                order = [lookup[event] for event in ids.tolist()]
                momenta = np.column_stack([h[f"particles/p{a}"][:][order] for a in "xyz"])
                raw = np.column_stack([positions - row["center_m"], momenta])
                raw_absolute = np.column_stack([positions, momenta])
                if role == "evt_train":
                    training_phi.append(raw)
                    training_centers.append(row["center_m"])
                for data, owning_provider, raw_phi in (
                    (batch, provider, raw),
                    (absolute_batch, absolute, raw_absolute),
                ):
                    require(
                        int(data.events_per_design_point[b]) == n, f"View count mismatch: {path}"
                    )
                    norm = owning_provider.normalization()["phi"]
                    recovered = data.phi[b, :n] * np.asarray(norm["scale"]) + norm["offset"]
                    # EventCache deliberately stores float32; tolerance is below 0.1 micrometre.
                    np.testing.assert_allclose(recovered, raw_phi, atol=2e-8, rtol=0)
                hits = h["stp/optical/evtid"][:].tolist() if labeled else None
                positives = len(set(hits)) if labeled else None
                if labeled:
                    detected = set(hits)
                    expected = np.array([int(event in detected) for event in ids])
                    np.testing.assert_array_equal(batch.labels[b, :n], expected)
                    np.testing.assert_array_equal(absolute_batch.labels[b, :n], expected)
                    require(
                        int(batch.labels[b, :n].sum()) == positives,
                        f"Positive count mismatch: {path}",
                    )
                recounts.append(
                    {
                        "file": row["file"],
                        "role": role,
                        "fidelity": fidelity,
                        "photons": n,
                        "hit_records": len(hits) if labeled else None,
                        "positive_events": positives,
                        "provider_photons": int(batch.events_per_design_point[b]),
                        "provider_positive_events": int(batch.labels[b, :n].sum())
                        if labeled
                        else None,
                        "provenance": provenance,
                    }
                )
                if not example and role == "evt_train":
                    example = {
                        "source": str(path),
                        "role": role,
                        "photons": n,
                        "hit_records": len(hits),
                        "positive_events": positives,
                        "rows": [
                            {
                                "event_id": int(ids[j]),
                                "position_m": positions[j].tolist(),
                                "offset_m": raw[j, :3].tolist(),
                                "momentum_mev": momenta[j].tolist(),
                                "normalized_phi": batch.phi[b, j].tolist(),
                                "label": int(batch.labels[b, j]),
                            }
                            for j in range(4)
                        ],
                    }
    require(len(recounts) == len(index), "Provider omitted development files")
    for key, values in (
        ("phi", np.concatenate(training_phi)),
        ("theta", np.asarray(training_centers)),
    ):
        norm = provider.normalization()[key]
        np.testing.assert_allclose(norm["offset"], values.mean(axis=0), atol=2e-8, rtol=2e-5)
        np.testing.assert_allclose(norm["scale"], values.std(axis=0), atol=2e-8, rtol=2e-5)
    require(
        all("evt_train/" in name for name in provider.normalization()["fit_files"]),
        "Normalization includes a non-training role",
    )
    return recounts, example


def prepare_and_inspect(output: Path, rows: list[dict]) -> dict:
    identity = source_identity(output)
    config = load_optical_config(output / "data.yaml")
    inputs = preflight(config)
    preflight_paths = {item.path.resolve() for item in inputs}
    expected_paths = {(output / "inputs" / r["file"]).resolve() for r in rows if not r["reserved"]}
    if preflight_paths != expected_paths:
        raise ValueError("Preparation inputs differ from declared development files")
    before_hashes = development_hashes(output, rows)
    prepare_optical_data(config, workers=1)
    recounts, example = recount_provider(output, rows)
    summary = sampling_summary(rows)
    # Cross-check metadata photon totals against actual loader counts, without reading test files.
    for region in summary:
        names = {r["file"] for r in rows if region_of(r) == region and not r["reserved"]}
        require(
            summary[region]["photons"]
            == sum(r["provider_photons"] for r in recounts if r["file"] in names),
            f"Regional photon count mismatch: {region}",
        )
    plot_sampling(output, rows, summary)
    require(before_hashes == development_hashes(output, rows), "Inputs changed during preparation")
    report = {
        "stage": "prepared-development-only",
        "status": "prepared; notebook completion pending",
        "identity": identity,
        "seed": json.loads((output / "generation-config.json").read_text())["seed"],
        "sampling": summary,
        "role_audit": json.loads((output / "role-audit.json").read_text()),
        "reserved_test_files": sum(r["reserved"] for r in rows),
        "test_outcome_policy": "reserved and unread by this workflow",
        "provider_roles": sorted({r["role"] for r in recounts}),
        "preflight_files": len(inputs),
        "reserved_files_in_data_config": len(preflight_paths - expected_paths),
        "prepared_files": len(recounts),
        "recounts": recounts,
        "sample": example,
        "development_sha256": before_hashes,
        "data_config_sha256": hashlib.sha256((output / "data.yaml").read_bytes()).hexdigest(),
        "paths": {
            name: str(output / relative)
            for name, relative in {
                "report": "report.json",
                "data_config": "data.yaml",
                "input_index": "input-index.json",
                "prepared_view": "prepared/view.json",
                "absolute_view": "prepared/views/absolute/view.json",
                "sampling_figure": "sampling.png",
                "roles_figure": "roles.png",
                "notebook": "lar_synthetic_preparation.executed.ipynb",
            }.items()
        },
    }
    write_json(output / "report.json", report)
    (output / "report.md").write_text(
        "# Where is this synthetic volume sparsely sampled?\n\n"
        "Development sampling contains "
        f"{summary['x_negative']['unique_positions']} unique positions "
        f"and {summary['x_negative']['photons']:,} photons at x < 0; "
        f"{summary['x_positive']['unique_positions']} positions and "
        f"{summary['x_positive']['photons']:,} "
        "photons at x > 0. The two halves have equal volume.\n\n"
        "This is a sampling imbalance, not evidence of lower detection efficiency. "
        "All development files were independently recounted against the actual provider. "
        "Test positions are disjoint and their outcome files were never passed to preparation. "
        "No model was trained or scored.\n\n"
        "![Development sampling](sampling.png)\n\n![Role boundaries](roles.png)\n\n"
        f"Exact counts, source revisions, input hashes and paths: `{output / 'report.json'}`.\n"
    )
    return report
