"""Saved-draw diagnostics; called during verification, never required for inspection."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw_diagnostics(hits, trials, draws):
    """Count-mass concentration and split sensitivity, not a convergence guarantee."""
    k, n, p = np.asarray(hits), np.asarray(trials), np.asarray(draws, float)
    if (
        k.ndim != 1
        or n.shape != k.shape
        or not len(k)
        or not np.isfinite([k, n]).all()
        or np.any(k != np.floor(k))
        or np.any(n != np.floor(n))
        or np.any((k < 0) | (n < 1) | (k > n))
    ):
        raise ValueError("Counts require finite integers 0 <= hits <= trials and trials >= 1")
    if p.ndim != 2 or p.shape[1] != len(k) or len(p) < 4:
        raise ValueError("Need at least four saved draws per validation voxel")
    if not np.isfinite(p).all() or np.any((p <= 0) | (p >= 1)):
        raise ValueError("Invalid saved probability draws")
    log_choose = np.array(
        [
            math.lgamma(b + 1) - math.lgamma(a + 1) - math.lgamma(b - a + 1)
            for a, b in zip(k, n, strict=True)
        ]
    )
    log_mass = log_choose + k * np.log(p) + (n - k) * np.log1p(-p)

    def nll(values):
        peak = values.max(axis=0)
        return -(peak + np.log(np.exp(values - peak).mean(axis=0)))

    weight = np.exp(log_mass - log_mass.max(axis=0))
    share = weight / weight.sum(axis=0)
    ess = 1 / np.square(share).sum(axis=0)
    halves = [nll(x) for x in np.array_split(log_mass, 2)]
    half_gap = np.abs(halves[0] - halves[1])
    unstable = (ess < 10) | (share.max(axis=0) > 0.5) | (half_gap > 0.5)
    return {
        "draws": len(p),
        "nll": nll(log_mass).tolist(),
        "mass_effective_draws": ess.tolist(),
        "largest_mass_share": share.max(axis=0).tolist(),
        "half_nll": [v.tolist() for v in halves],
        "half_gap_nats": half_gap.tolist(),
        "prefix_nll": {
            str(size): nll(log_mass[:size]).tolist()
            for size in sorted({len(p) // 4, len(p) // 2, len(p)})
        },
        "unstable": unstable.tolist(),
        "rule": (
            "Flag if mass effective draws < 10 OR largest share > 0.5 OR half NLL "
            "gap > 0.5 nats; diagnostic only, not proof of convergence"
        ),
    }


def saved_diagnostics(report, prediction, predictive):
    source = Path(report["prepared_source"])
    metadata = json.loads((source / "input-index.json").read_text())
    by_id = {
        str((source / "inputs" / r["file"]).resolve()): r for r in metadata if not r["reserved"]
    }
    ids = prediction["design_point_ids"].tolist()
    rows = [by_id[name] for name in ids]
    for row in rows:
        if row["region"] != ("dense" if row["center_m"][0] < 0 else "sparse"):
            raise ValueError("Recorded validation region disagrees with x coordinate")
    draws = draw_diagnostics(
        predictive["hits"], predictive["target_events"], prediction["probability_draws"]
    )
    np.testing.assert_allclose(
        np.mean(draws["nll"]), report["verification"]["predictive_nll"], atol=1e-9, rtol=0
    )
    residual = predictive["mean"] - predictive["observed"]
    regions = {}
    for region in ("dense", "sparse"):
        mask = np.array([r["region"] == region for r in rows])
        count = int(mask.sum())
        if not count:
            regions[region] = {"voxels": 0, "evidence_gap": "No scored voxels in this region"}
            continue
        inside = (predictive["observed"] >= predictive["lower_2"]) & (
            predictive["observed"] <= predictive["upper_2"]
        )
        regions[region] = {
            "voxels": count,
            "bias": float(residual[mask].mean()),
            "mae": float(np.abs(residual[mask]).mean()),
            "rmse": float(np.sqrt(np.square(residual[mask]).mean())),
            "covered_95": int(inside[mask].sum()),
            "mean_predictive_sd": float(predictive["sigma"][mask].mean()),
            "unstable_nll_voxels": int(np.array(draws["unstable"])[mask].sum()),
        }
    donor = prediction["donor_index"].astype(int)
    return {
        "version": 1,
        "draw_diagnostics": draws,
        "regions": regions,
        "rows": [
            {
                "id": name,
                "region": row["region"],
                "center_m": row["center_m"],
                "donor_region": rows[int(donor[j])]["region"],
                "residual": float(residual[j]),
                "lower_95": float(predictive["lower_2"][j]),
                "upper_95": float(predictive["upper_2"][j]),
            }
            for j, (name, row) in enumerate(zip(ids, rows, strict=True))
        ],
        "donor_reuse": dict(Counter(donor.tolist())),
        "residual_y_correlation": float(
            np.corrcoef(residual, [r["center_m"][1] for r in rows])[0, 1]
        )
        if np.ptp(residual) > 0
        else None,
        "fit_warning": (
            "Positive residuals mean overprediction. Poor fit and narrow conditional "
            "uncertainty can make count likelihood depend on rare tail draws; "
            "more draws alone do not repair model bias."
        ),
        "interpretation": (
            "Conditional last-layer plus binomial predictive uncertainty; excludes "
            "donor Monte Carlo error, non-final weight uncertainty, training seed "
            "variability and misspecification. Coverage is descriptive on this "
            "finite validation fixture; never a detector qualification."
        ),
        "nll_interpretation": (
            "All voxels retained; unstable mixed NLL is descriptive only. Trained- "
            "weight count NLL is a separate fixed-probability measure. Benchmark "
            "count NLL uses the sampled predictive fraction mean and also carries "
            "Monte Carlo noise."
        ),
    }


def plot_diagnostics(output, report):
    rows = report["diagnostics"]["rows"]
    per = report["per_voxel"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for region, color, label in (("dense", "#176B87", "x < 0"), ("sparse", "#D66A32", "x > 0")):
        ix = [j for j, r in enumerate(rows) if r["region"] == region]
        if not ix:
            continue
        x = [rows[j]["center_m"][1] * 1000 for j in ix]
        axes[0].scatter(
            x, [rows[j]["residual"] for j in ix], label=f"{label} (n={len(ix)})", color=color
        )
        mean = np.array([per[j]["predictive_fraction_mean"] for j in ix])
        lo = np.array([rows[j]["lower_95"] for j in ix])
        hi = np.array([rows[j]["upper_95"] for j in ix])
        observed = [per[j]["positive_events"] / per[j]["photons"] for j in ix]
        axes[1].errorbar(
            ix,
            mean,
            yerr=np.stack([mean - lo, hi - mean]),
            fmt="o",
            color=color,
            capsize=3,
            label=f"{region}, {label}, n={len(ix)}: 95% interval",
        )
        axes[1].scatter(ix, observed, color=color, marker="x", label=f"{region}: observed")
    axes[0].axhline(0, color="gray", linewidth=1)
    axes[0].set(
        xlabel="Voxel y (mm)",
        ylabel="Prediction − observed fraction",
        title="Validation residuals by region",
    )
    axes[1].set(
        xlabel="Validation voxel (× = observed)",
        ylabel="Detection fraction",
        title="Conditional predictive uncertainty",
    )
    for ax in axes:
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        ax.grid(alpha=0.2)
    fig.savefig(output / "diagnostics.png", dpi=150)
    plt.close(fig)
