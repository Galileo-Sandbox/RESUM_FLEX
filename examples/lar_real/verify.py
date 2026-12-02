"""Execute one reproducible real-data pilot stage; invoked by bootstrap.py."""

import hashlib
import json
import math
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from legend_optical_map_ml.provider import OpticalDataset

r = Path(sys.argv[1]).resolve()
p = OpticalDataset(r / "prepared")
counts = []
selected = {
    str(Path(x["local"]).resolve()): x
    for x in json.loads((r / "selection.json").read_text())["rows"]
}
for role, fid in p.view.available():
    assert not role.endswith("test")
    if role == "rate_unlabeled":
        continue
    b, _ = p.load(role, fid)
    for i, f in enumerate(p.view.paths(p.view.select(role, fid))):
        with h5py.File(f) as h:
            ids = h["vtx/evtid"][:]
            hits = np.isin(ids, np.unique(h["stp/optical/evtid"][:])).sum()
            n = len(ids)
        assert n == selected[str(Path(f).resolve())]["n_primaries"]
        assert role == selected[str(Path(f).resolve())]["role"]
        assert n == int(b.events_per_design_point[i])
        assert hits == int(np.asarray(b.labels[i]).sum())
        counts.append(
            {
                "file": f,
                "role": role,
                "n": n,
                "hits": int(hits),
                "sha256": hashlib.sha256(Path(f).read_bytes()).hexdigest(),
            }
        )
a = dict(np.load(r / "score/rate_validation_hf_best_prediction.npz"))
b = dict(np.load(r / "score/rate_validation_hf_best_predictive.npz"))
lookup = {str(Path(x["file"]).resolve()): x for x in counts}
raw = [lookup[str(Path(f).resolve())] for f in a["design_point_ids"]]
k = np.array([x["hits"] for x in raw])
n = np.array([x["n"] for x in raw])
np.testing.assert_array_equal(k, b["hits"])
np.testing.assert_array_equal(n, b["target_events"])
assert np.all(a["donor_index"] != np.arange(32))


def logmass(k, n, p):
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


mixture = []
for j in range(len(k)):
    v = [logmass(int(k[j]), int(n[j]), float(q)) for q in a["probability_draws"][:, j]]
    peak = max(v)
    mixture.append(-peak - math.log(sum(math.exp(x - peak) for x in v) / len(v)))
train = [x for x in counts if x["role"] == "evt_train"]
constant = sum(x["hits"] for x in train) / sum(x["n"] for x in train)
res = {
    "raw_files_recounted": len(counts),
    "hf_voxels": 32,
    "hf_photons": int(n.sum()),
    "hf_hits": int(k.sum()),
    "predictive_nll": float(np.mean(mixture)),
    "mae": float(np.mean(abs(b["mean"] - k / n))),
    "rmse": float(np.sqrt(np.mean((b["mean"] - k / n) ** 2))),
    "constant_training_rate": constant,
    "constant_mae": float(np.mean(abs(constant - k / n))),
    "constant_count_nll": float(
        np.mean([-logmass(int(x), int(y), constant) for x, y in zip(k, n, strict=True)])
    ),
    "reserved_outcomes_read": 0,
}
row = json.loads((r / "score/score.json").read_text())["rows"][0]
for key in ["predictive_nll", "mae", "rmse"]:
    np.testing.assert_allclose(res[key], row[key], rtol=1e-10, atol=1e-10)
(r / "verification.json").write_text(json.dumps(res, indent=2))
(r / "raw-counts.json").write_text(json.dumps(counts, indent=2))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
j = np.arange(32)
ax[0].plot(j, k / n * 100, "o", label="Observed HF rate")
ax[0].errorbar(
    j,
    b["mean"] * 100,
    yerr=np.vstack((b["mean"] - b["lower_2"], b["upper_2"] - b["mean"])) * 100,
    fmt=".",
    label="MLP/BLL: 95.45% predictive interval",
)
ax[0].axhline(
    constant * 100,
    color="gray",
    ls="--",
    label=f"Constant baseline: {sum(x['hits'] for x in train)}/{sum(x['n'] for x in train)}",
)
ax[0].set(
    xlabel="Validation voxel index",
    ylabel="Detection rate (%)",
    title="Real-data development pilot: 32 HF voxels",
)
ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17))
ax[1].scatter(k / n * 100, b["mean"] * 100)
lim = max(max(k / n), max(b["mean"])) * 100 * 1.1
ax[1].plot([0, lim], [0, lim], "k--")
ax[1].set(
    xlabel="Observed HF rate (%)",
    ylabel="Predicted HF rate (%)",
    title="Limited spatial agreement; not a qualified model",
)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(r / "real-data-pilot.png", dpi=180)
print(json.dumps(res, indent=2))
