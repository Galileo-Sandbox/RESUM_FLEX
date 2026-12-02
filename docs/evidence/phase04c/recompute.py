"""Independent raw-count and per-voxel probability-mass verification; no training imports."""

import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

root = Path("/tmp/resum-flex-04c")
results = {}
for label in sys.argv[1:]:
    run = root / "outputs/lar-training" / f"phase04c-{label}"
    report = json.loads((run / "training-report.json").read_text())
    assert report["status"] == "complete"
    with np.load(run / "score/rate_validation_hf_best_prediction.npz") as z:
        p = {k: z[k] for k in z.files}
    with np.load(run / "score/rate_validation_hf_best_predictive.npz") as z:
        q = {k: z[k] for k in z.files}
    ids = p["design_point_ids"].tolist()
    assert len(ids) == 24
    rows = []
    nlls, plugins, benchmarks, errors = [], [], [], []

    def logmass(k, n, v):
        return (
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            + k * math.log(v)
            + (n - k) * math.log1p(-v)
        )

    for i, path in enumerate(ids):
        assert "reserved" not in Path(path).parts
        with h5py.File(path, "r") as f:
            photons = f["vtx/evtid"][:]
            detections = f["stp/optical/evtid"][:]
            assert set(detections) <= set(photons)
            n, k = len(photons), len(set(detections))
            assert len(set(photons)) == n == int(f["number_of_simulated_events"][()]) == 512
        assert k == q["hits"][i] and n == q["target_events"][i]
        logs = [logmass(k, n, float(v)) for v in p["probability_draws"][:, i]]
        peak = max(logs)
        mixture = -(peak + math.log(math.fsum(math.exp(x - peak) for x in logs) / len(logs)))
        nlls.append(mixture)
        plugins.append(-logmass(k, n, float(p["mean_probability"][i])))
        benchmarks.append(-logmass(k, n, float(q["mean"][i])))
        errors.append(float(q["mean"][i]) - k / n)
        assert math.isclose(
            mixture, report["verification"]["per_voxel_mixture_nll"][i], abs_tol=1e-9
        )
        donor = int(p["donor_index"][i])
        assert 0 <= donor < len(ids) and donor != i
        rows.append(dict(id=path, photons=n, hits=k, donor_index=donor, mixture_nll=mixture))
    scores = dict(
        predictive_nll=math.fsum(nlls) / 24,
        plugin_count_nll=math.fsum(plugins) / 24,
        count_nll=math.fsum(benchmarks) / 24,
        mae=math.fsum(abs(x) for x in errors) / 24,
        rmse=math.sqrt(math.fsum(x * x for x in errors) / 24),
    )
    native = json.loads((run / "score/score.json").read_text())["rows"][0]
    bench = json.loads((run / "benchmark/benchmark.json").read_text())["models"][0]
    for key, v in scores.items():
        expected = (
            native[key] if key in ("predictive_nll", "plugin_count_nll") else bench["scores"][key]
        )
        assert math.isclose(v, expected, abs_tol=1e-9, rel_tol=0)
    manifest = json.loads((run / "model/checkpoints/best/model.json").read_text())
    assert manifest["model"] == report["resolved_training"]["model"]
    from core.surrogates.checkpoints import load_surrogate

    model = load_surrogate(run / "model/checkpoints/best")
    assert model.last_layer is not None
    from legend_optical_map_ml.provider import OpticalDataset

    provider = OpticalDataset(Path(report["prepared_source"]) / "prepared/views/absolute")
    theta, _ = provider.theta("evt_train", "lf")
    results[label] = dict(
        scores=scores,
        rows=rows,
        model=manifest["model"],
        native_class=type(model.module).__name__,
        theta_train_ranges=np.ptp(theta, axis=0).tolist(),
        benchmark_label=bench["label"],
        example=report["identity"]["sources"]["example"],
        test_data=json.loads((run / "model/experiment.json").read_text())["test_data"],
    )
    assert results[label]["test_data"] == "Not loaded"
    if label == "field":
        assert type(model.module).__name__ == "BernoulliField"
        assert model.module.decoder.net[0].in_features == 33
        np.testing.assert_array_equal(model.module.fourier.frequencies.numpy(), [0.25, 0.5, 1, 2])
if len(results) == 2:
    a, b = results["baseline"], results["field"]
    assert [(r["id"], r["photons"], r["hits"], r["donor_index"]) for r in a["rows"]] == [
        (r["id"], r["photons"], r["hits"], r["donor_index"]) for r in b["rows"]
    ]
Path("/tmp/resum-04c-evidence/independent-oracle.json").write_text(json.dumps(results, indent=2))
print(
    json.dumps(
        {
            k: {x: v[x] for x in ("scores", "native_class", "theta_train_ranges")}
            for k, v in results.items()
        },
        indent=2,
    )
)
