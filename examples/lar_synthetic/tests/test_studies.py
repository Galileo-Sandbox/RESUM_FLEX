"""Deterministic count diagnostics and saved-evidence compatibility boundaries."""

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnostics import draw_diagnostics  # noqa: E402
from synthetic import defaults, generate, research_config  # noqa: E402


def test_mass_diagnostics_use_mixture_not_mean_log():
    draws = np.array([[0.25], [0.5], [0.25], [0.5]])
    d = draw_diagnostics([1], [2], draws)
    assert d["nll"][0] == pytest.approx(-math.log(0.4375))
    assert d["mass_effective_draws"][0] == pytest.approx(3.92)
    assert d["half_gap_nats"][0] == pytest.approx(0)
    assert d["unstable"] == [True]  # Too few effective mass draws, despite identical halves.
    assert abs(d["nll"][0] - (-math.log(0.375) - math.log(0.5)) / 2) > 0.01


def test_research_fixture_keeps_preparation_defaults(tmp_path):
    before = copy.deepcopy(defaults())
    rows = generate(tmp_path, research_config())
    selected = [r for r in rows if r["role"] == "rate_validation"]
    assert len(selected) == 24
    assert {r["photons"] for r in selected} == {512}
    assert sum(r["region"] == "sparse" for r in selected) == 8
    assert defaults() == before
    assert before["roles"]["rate_validation"] == {"fidelity": "hf", "dense": 2, "sparse": 1}


def test_hash_boundaries_and_incomplete_run(tmp_path):
    import json

    from studies import check_hashes, load_run, sha

    p = tmp_path / "a.json"
    p.write_text("{}")
    check_hashes(tmp_path, {p.name: sha(p)})
    with pytest.raises(ValueError, match="changed"):
        check_hashes(tmp_path, {p.name: "bad"})
    for name in ("../outside", "inputs/reserved/test.lh5"):
        with pytest.raises(ValueError, match="Unsafe"):
            check_hashes(tmp_path, {name: "bad"})
    (tmp_path / "training-report.json").write_text(json.dumps({"status": "pending"}))
    with pytest.raises(ValueError, match="incomplete"):
        load_run(tmp_path)


def test_compare_refuses_each_incompatible_contract(monkeypatch):
    import studies

    report = {"per_voxel": [None] * 24}
    monkeypatch.setattr(studies, "load_run", lambda _: report)
    keys = (
        "volume_and_generation",
        "split_and_preparation",
        "donor_protocol",
        "draw_protocol",
        "fixed_training_protocol",
    )
    for key in keys:
        monkeypatch.setattr(studies, "compatibility", lambda run, report, key=key: {key: run})
        with pytest.raises(ValueError, match=key):
            studies.compare("left", "right")
    monkeypatch.setattr(studies, "compatibility", lambda *a: {})
    report["per_voxel"] = [None] * 2
    with pytest.raises(ValueError, match="16"):
        studies.compare("left", "right")


def test_historical_protocol_missing_is_not_ranked():
    from studies import compatibility

    with pytest.raises(ValueError, match="Historical"):
        compatibility(Path("unused"), {})


@pytest.mark.parametrize("hits,trials", [([-1], [2]), ([3], [2]), ([0.5], [2]), ([0], [0])])
def test_invalid_counts_rejected(hits, trials):
    with pytest.raises(ValueError, match="Counts"):
        draw_diagnostics(hits, trials, np.full((4, 1), 0.5))


@pytest.fixture
def saved_record(tmp_path):
    # A parser fixture, not evidence of an actual training lifecycle.
    import json

    from studies import sha

    def put(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    run = tmp_path / "run"
    source = tmp_path / "preparation"
    put(run / "model/experiment.json", {"test_data": "Not loaded"})
    put(run / "train.yaml", {})
    put(source / "report.json", {})
    put(source / "inputs/development/a", {})
    put(
        run / "lar_synthetic_training.executed.ipynb",
        {"cells": [{"cell_type": "code", "execution_count": 1, "outputs": []}]},
    )
    r = {
        "status": "complete",
        "stage": "support-model-hf-validation",
        "artifact_sha256": {"model/experiment.json": sha(run / "model/experiment.json")},
        "config_sha256": {"train.yaml": sha(run / "train.yaml")},
        "prepared_source": str(source),
        "preparation_report_sha256": sha(source / "report.json"),
        "prepared_fingerprint": {"report.json": sha(source / "report.json")},
        "development_sha256": {"development/a": sha(source / "inputs/development/a")},
        "per_voxel": [],
        "verification": {},
    }
    put(run / "training-report.json", r)
    return run, source, r, put


@pytest.mark.parametrize(
    "which", ["artifact", "config", "preparation", "development", "notebook", "test", "report"]
)
def test_saved_record_fail_closed(saved_record, which):
    from studies import load_run, sha

    run, source, r, put = saved_record
    load_run(run)
    if which == "artifact":
        put(run / "model/experiment.json", {"changed": True})
    elif which == "config":
        put(run / "train.yaml", {"changed": True})
    elif which == "preparation":
        put(source / "report.json", {"changed": True})
    elif which == "development":
        put(source / "inputs/development/a", {"changed": True})
    elif which == "notebook":
        put(
            run / "lar_synthetic_training.executed.ipynb",
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "execution_count": 1,
                        "outputs": [{"output_type": "error"}],
                    }
                ]
            },
        )
    elif which == "test":
        put(run / "model/experiment.json", {"test_data": "loaded"})
        r["artifact_sha256"]["model/experiment.json"] = sha(run / "model/experiment.json")
        put(run / "training-report.json", r)
    else:
        (run / "training-report.sha256").write_text(sha(run / "training-report.json"))
        r["diagnostics"] = {"version": 1}
        put(run / "training-report.json", r)
    with pytest.raises(ValueError):
        load_run(run)


def test_historical_record_inspection_is_supported(saved_record):
    from studies import diagnose

    run, _, _, _ = saved_record
    assert "evidence_gap" in diagnose(run)["diagnostics"]
