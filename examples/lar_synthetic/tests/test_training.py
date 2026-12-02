"""Numerical and input-boundary checks; actual CLI lifecycle is a separate real gate."""

import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthetic import defaults, generate, write_json  # noqa: E402
from training import (  # noqa: E402
    independent_scores,
    log_binomial,
    prepared_fingerprint,
    scoring_view,
    validate_prepared,
)
from workflow import prepare_and_inspect  # noqa: E402


def test_scores_from_independent_small_binomial_example():
    result = independent_scores([1], np.array([2]), np.array([[0.25], [0.5]]), [0.5], [0.4])
    assert result["predictive_nll"] == pytest.approx(-math.log((0.375 + 0.5) / 2))
    assert result["plugin_count_nll"] == pytest.approx(-math.log(0.5))
    assert result["count_nll"] == pytest.approx(-math.log(0.48))
    assert result["mae"] == pytest.approx(0.1)
    assert result["rmse"] == pytest.approx(0.1)
    # Deliberately wrong counts must change the oracle, not silently reproduce the score.
    changed = independent_scores([0], np.array([2]), np.array([[0.25], [0.5]]), [0.5], [0.4])
    assert abs(changed["predictive_nll"] - result["predictive_nll"]) > 0.01
    with pytest.raises(ValueError, match="Invalid"):
        log_binomial(3, 2, 0.5)


def test_real_reuse_and_scoring_subset_never_need_reserved_outcomes(tmp_path, monkeypatch):
    import workflow
    from legend_optical_map_ml.provider import OpticalDataset

    source = tmp_path / "preparation"
    source.mkdir()
    rows = generate(source)
    shutil.rmtree(source / "inputs/reserved")
    monkeypatch.setattr(workflow, "source_identity", lambda _: {"test": "provenance gate separate"})
    report = prepare_and_inspect(source, rows)
    report["status"] = "complete"
    write_json(source / "report.json", report)
    write_json(
        source / "runtime.json",
        {k: {"observed_commit": v["commit"]} for k, v in defaults()["sources"].items()},
    )
    before = prepared_fingerprint(source)
    validate_prepared(source)
    output = tmp_path / "training"
    output.mkdir()
    selection = scoring_view(source, output, rows)
    assert len(selection["selected"]) == 2
    assert len(selection["excluded"]) == 1
    assert selection["photons_per_voxel"] == 512
    provider = OpticalDataset(output / "scoring-view")
    assert (
        provider.normalization()
        == OpticalDataset(source / "prepared/views/absolute").normalization()
    )
    assert provider.theta("rate_validation", "hf")[1] == selection["selected"]
    batch, _ = provider.load("rate_validation", "hf")
    np.testing.assert_array_equal(batch.events_per_design_point, [512, 512])
    assert before == prepared_fingerprint(source)
    report["status"] = "pending"
    write_json(source / "report.json", report)
    with pytest.raises(ValueError, match="incomplete"):
        validate_prepared(source)
    report["status"] = "complete"
    write_json(source / "report.json", report)
    (source / "data.yaml").write_text((source / "data.yaml").read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="config changed"):
        validate_prepared(source)


def test_changed_raw_inputs_rejected_before_training(tmp_path):
    # Stop at the hash boundary; no provider or model can consume this changed file.
    source = tmp_path
    rows = generate(source)
    from synthetic import development_hashes

    hashes = development_hashes(source, rows)
    write_json(
        source / "runtime.json",
        {k: {"observed_commit": v["commit"]} for k, v in defaults()["sources"].items()},
    )
    write_json(
        source / "report.json",
        dict(status="complete", stage="prepared-development-only", development_sha256=hashes),
    )
    path = source / "inputs" / next(r["file"] for r in rows if not r["reserved"])
    path.write_bytes(b"changed input")
    with pytest.raises(ValueError, match="contents changed"):
        validate_prepared(source)


def test_completed_verification_cannot_rewrite_report(tmp_path):
    from training import verify_training

    report = tmp_path / "training-report.json"
    write_json(report, {"status": "complete"})
    before = report.read_bytes()
    with pytest.raises(ValueError, match="immutable"):
        verify_training(tmp_path)
    assert report.read_bytes() == before
    assert not (tmp_path / "validation.png").exists()
