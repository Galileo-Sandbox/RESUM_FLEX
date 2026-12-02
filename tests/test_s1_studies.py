"""S1 proposal integrity and independent read-only comparison rules."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import s1_studies  # noqa: E402


def test_s1_proposal_and_changed_baseline(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    notebook = run / "minimal_example.executed.ipynb"
    notebook.write_text("{}")
    cfg = run / "config.yaml"
    cfg.write_text("training: {seed: 0}\n")
    report = {
        "notebook_sha256": s1_studies.sha(notebook),
        "config_path": str(cfg),
        "config_sha256": s1_studies.sha(cfg),
        "config": {"training": {"seed": 0}},
        "grid_mae": 0.125,
        "source": {"files_sha256": {}},
    }
    artifact = run / "study-result.json"
    artifact.write_text(json.dumps(report))
    monkeypatch.setattr(s1_studies, "ROOT", tmp_path)
    proposal = tmp_path / "proposal.json"
    p = s1_studies.propose(run, 1, "Measure training sampling variability", proposal)
    assert p["config_diff"] == {"training.seed": {"before": 0, "after": 1}}
    assert s1_studies.validate_proposal(proposal) == p
    with pytest.raises(FileExistsError):
        s1_studies.propose(run, 1, "repeat", proposal)
    with pytest.raises(ValueError, match="outside"):
        s1_studies.propose(run, 1, "repeat", run / "proposal.json")
    report["grid_mae"] = 0.001
    artifact.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="lineage"):
        s1_studies.validate_proposal(proposal)
    assert hashlib.sha256(notebook.read_bytes()).hexdigest() == report["notebook_sha256"]


def test_s1_incompatible_grid_is_rejected(monkeypatch):
    left = {
        "config": {"training": {"seed": 0}},
        "comparison_protocol": "grid-v1",
        "grid_axes": [1, 2],
        "packages": {},
        "source": {"files_sha256": {}},
    }
    right = {**left, "grid_axes": [3, 4]}
    monkeypatch.setattr(s1_studies, "load", lambda r: left if r == "a" else right)
    with pytest.raises(ValueError, match="Incompatible"):
        s1_studies.compare("a", "b")


def test_saved_trial_copy_and_cycle_are_rejected(tmp_path):
    run = tmp_path / "trial"
    run.mkdir()
    (run / "minimal_example.executed.ipynb").write_text("{}")
    (run / "config.yaml").write_text("training: {seed: 1}")
    proposal = {"baseline": str(run), "config_diff": {"training.seed": {"before": 0, "after": 1}}}
    (run / "proposal.json").write_text(json.dumps(proposal))
    report = {
        "notebook_sha256": s1_studies.sha(run / "minimal_example.executed.ipynb"),
        "config_path": str(run / "config.yaml"),
        "config_sha256": s1_studies.sha(run / "config.yaml"),
        "proposal": proposal,
        "proposal_sha256": s1_studies.sha(run / "proposal.json"),
    }
    (run / "study-result.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="cycles"):
        s1_studies.load(run)
    (run / "proposal.json").write_text("{}")
    with pytest.raises(ValueError, match="copy changed"):
        s1_studies.load(run)
