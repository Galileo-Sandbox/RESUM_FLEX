"""Deterministic selection contracts; real notebook lifecycle lives in the journey test."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("study_presets", ROOT / "scripts/study_presets.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


@pytest.fixture
def checkout(tmp_path):
    (tmp_path / "study-presets.toml").write_bytes((ROOT / "study-presets.toml").read_bytes())
    return tmp_path


def notebook(root, name, time, *, complete=True, failed=False):
    path = root / "outputs/s1" / name / "minimal_example.executed.ipynb"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "execution_count": 1 if complete else None,
                        "outputs": [{"output_type": "error"}] if failed else [],
                    }
                ]
            }
        )
    )
    os.utime(path, ns=(time, time))
    return path


def test_default_and_unknown_before_run(checkout):
    assert study.resolve_preset(root=checkout)["command"] == ["pixi", "run", "demo"]
    output = checkout / "must-not-exist"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_minimal_example.py"),
            "--preset",
            "missing",
            "--output-dir",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode != 0 and "Unknown study preset" in run.stderr
    assert not output.exists()


def test_latest_skips_newer_partial_failed_and_malformed(checkout):
    old = notebook(checkout, "old", 100)
    newest = notebook(checkout, "new", 200)
    notebook(checkout, "partial", 300, complete=False)
    notebook(checkout, "failed", 400, failed=True)
    malformed = notebook(checkout, "malformed", 500)
    malformed.write_text("not json")
    assert study.select_result(root=checkout) == newest
    # Historical identity wins even when current preset no longer exists.
    assert study.select_result(old, preset="removed", root=checkout) == old
    assert study.select_result(malformed, root=checkout) == malformed


def test_missing_tie_and_explicit_missing(checkout):
    with pytest.raises(ValueError, match="No completed"):
        study.select_result(root=checkout)
    notebook(checkout, "one", 100)
    notebook(checkout, "two", 100)
    with pytest.raises(ValueError, match="Ambiguous"):
        study.select_result(root=checkout)
    with pytest.raises(ValueError, match="not a file"):
        study.select_result(checkout / "absent", root=checkout)


def test_config_owns_defaults(checkout):
    config = checkout / "study-presets.toml"
    config.write_text(config.read_text().replace('default = "s1"', 'default = "missing"'))
    with pytest.raises(ValueError, match="Unknown study preset"):
        study.resolve_preset(root=checkout)


def test_application_preset_does_not_run_general_notebook(checkout):
    preset = study.resolve_preset("lar", root=checkout)
    assert preset["command"] == ["pixi", "run", "lar-demo"]
    output = checkout / "must-not-exist"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_minimal_example.py"),
            "--preset",
            "lar",
            "--output-dir",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode != 0 and "selected preset's public command" in run.stderr
    assert not output.exists()


def test_application_completion_record_required(checkout):
    source = notebook(checkout, "fixture", 100)
    target = checkout / "outputs/lar/run/lar_synthetic_preparation.executed.ipynb"
    target.parent.mkdir(parents=True)
    source.rename(target)
    for payload in (None, '{"status": "prepared; notebook completion pending"}', "broken"):
        if payload is not None:
            (target.parent / "report.json").write_text(payload)
        with pytest.raises(ValueError, match="No completed"):
            study.select_result(preset="lar", root=checkout)
    (target.parent / "report.json").write_text('{"status": "complete"}')
    assert study.select_result(preset="lar", root=checkout) == target


def test_latest_research_skips_newer_demo_profile(checkout):
    paths = []
    for name, time, profile in [("research", 100, "research"), ("demo", 200, "demo")]:
        src = notebook(checkout, name, time)
        target = checkout / "outputs/lar-training" / name / "lar_synthetic_training.executed.ipynb"
        target.parent.mkdir(parents=True)
        src.rename(target)
        (target.parent / "training-report.json").write_text(
            json.dumps({"status": "complete", "profile": profile})
        )
        paths.append(target)
    assert study.select_result(preset="lar-research", root=checkout) == paths[0]
    assert study.select_result(preset="lar-training", root=checkout) == paths[1]


def test_real_pilot_routes_to_its_skill_without_notebook_lookup(checkout):
    preset = study.resolve_preset("lar-real", root=checkout)
    assert preset["command"] == ["pixi", "run", "lar-real-pilot"]
    assert (ROOT / preset["skill"]).is_file()
    with pytest.raises(ValueError, match="explicit run path"):
        study.select_result(preset="lar-real", root=checkout)
