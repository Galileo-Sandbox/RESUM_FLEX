"""Metadata cohort and terminal-attempt policy; real scoring is covered by a CPU gate."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import finalization  # noqa: E402
from lifecycle import atomic_json  # noqa: E402


def test_frozen_cohort_never_opens_test_files(tmp_path, monkeypatch):
    rows = [
        dict(
            file=f"reserved/rate_test/{i}.lh5",
            role="rate_test",
            fidelity="hf",
            reserved=True,
            photons=512 if i < 3 else 128,
            center_m=[-0.1 if i < 3 else 0.1, 0, 0],
        )
        for i in range(6)
    ]
    atomic_json(tmp_path / "input-index.json", rows)
    original = Path.open

    def guarded(path, *a, **kw):
        assert "reserved" not in path.parts
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, "open", guarded)
    result = finalization.test_protocol(tmp_path)
    assert len(result["selected"]) == len(result["excluded"]) == 3
    assert result["photons_per_voxel"] == 512
    assert result["donors"] == "scored"
    assert all(r["center_m"][0] > 0 for r in result["excluded"])


@pytest.mark.parametrize("status", ["started", "failed"])
def test_finalization_attempt_cannot_be_retried(tmp_path, monkeypatch, status):
    (tmp_path / "outputs").mkdir()
    run, prep = tmp_path / "run", tmp_path / "preparation"
    run.mkdir()
    (prep / "finalization").mkdir(parents=True)
    atomic_json(prep / "finalization/attempt.json", {"status": status})
    monkeypatch.setattr(finalization, "ROOT", tmp_path)
    monkeypatch.setattr(finalization, "load_run", lambda _: {"prepared_source": str(prep)})
    monkeypatch.setattr(finalization, "validate_selection", lambda _: ({"run": str(run)}, {}))
    monkeypatch.setattr(
        finalization.subprocess, "run", lambda *a, **k: pytest.fail("cannot rescore")
    )
    with pytest.raises(ValueError, match="already consumed"):
        finalization.finalize(run)
    assert finalization.read(prep / "finalization/attempt.json")["status"] == status


def test_selection_corruption_rejected_before_model_or_test_read(tmp_path, monkeypatch):
    atomic_json(tmp_path / "selection.json", {"run": "wrong"})
    (tmp_path / "selection.sha256").write_text("old")
    monkeypatch.setattr(finalization, "load_run", lambda _: pytest.fail("must reject first"))
    with pytest.raises(ValueError, match="selection record changed"):
        finalization.validate_selection(tmp_path)


def final_fixture(tmp_path, monkeypatch):
    run, prep = tmp_path / "run", tmp_path / "preparation"
    run.mkdir()
    prep.mkdir()
    (tmp_path / "outputs").mkdir()
    (run / "installed-requirements.txt").write_bytes(b"fixed environment")
    atomic_json(prep / "selection.json", {"run": str(run)})
    monkeypatch.setattr(finalization, "ROOT", tmp_path)
    monkeypatch.setattr(finalization, "load_run", lambda _: {"prepared_source": str(prep)})
    monkeypatch.setattr(finalization, "validate_selection", lambda _: ({"run": str(run)}, {}))
    return run, prep


def test_complete_retry_verifies_outputs_without_launch(tmp_path, monkeypatch):
    run, prep = final_fixture(tmp_path, monkeypatch)
    out = prep / "finalization"
    out.mkdir()
    (out / "report.html").write_text("verified report")
    atomic_json(
        out / "attempt.json",
        {
            "status": "complete",
            "selection_sha256": finalization.sha(prep / "selection.json"),
            "artifacts": {"report.html": finalization.sha(out / "report.html")},
        },
    )
    monkeypatch.setattr(finalization.subprocess, "run", lambda *a, **k: pytest.fail("rescore"))
    assert finalization.finalize(run) == out / "report.html"
    (out / "report.html").write_text("partially replaced")
    with pytest.raises(ValueError, match="changed"):
        finalization.finalize(run)


def test_worker_failure_cannot_publish_success_or_retry(tmp_path, monkeypatch):
    import bootstrap

    run, prep = final_fixture(tmp_path, monkeypatch)
    environment = tmp_path / "outputs/lar-runtime/environment-integrated"
    python = environment / "bin/python"
    atomic_json(
        run / "runtime.json", {"environment": {"path": str(environment), "python": str(python)}}
    )
    monkeypatch.setattr(bootstrap, "verify_runtime", lambda *a: None)
    monkeypatch.setattr(finalization.subprocess, "check_output", lambda *a: b"fixed environment")

    def fail(*a, **kw):
        assert a[0][0] == str(python)
        out = prep / "finalization"
        assert finalization.read(out / "attempt.json")["status"] == "started"
        (out / "report.html").write_text("partial report")
        raise finalization.subprocess.CalledProcessError(1, "worker")

    monkeypatch.setattr(finalization.subprocess, "run", fail)
    with pytest.raises(finalization.subprocess.CalledProcessError):
        finalization.finalize(run)
    assert finalization.read(prep / "finalization/attempt.json")["status"] == "failed"
    with pytest.raises(ValueError, match="already consumed"):
        finalization.finalize(run)


def test_concurrent_finalization_cannot_enter_worker(tmp_path, monkeypatch):
    run, prep = final_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(finalization.subprocess, "run", lambda *a, **k: pytest.fail("rescore"))
    with finalization.lock(prep / ".selection.lock"):
        with pytest.raises(RuntimeError, match="active"):
            finalization.finalize(run)
    assert not (prep / "finalization").exists()


def test_frozen_checkpoint_and_report_are_verified(tmp_path, monkeypatch):
    run, prep = tmp_path / "run", tmp_path / "preparation"
    run.mkdir()
    prep.mkdir()
    (run / "training-report.json").write_text("saved report")
    (run / "weights").write_text("frozen weights")
    atomic_json(
        prep / "selection.json",
        {
            "run": str(run),
            "report_sha256": finalization.sha(run / "training-report.json"),
            "checkpoint_sha256": {"weights": finalization.sha(run / "weights")},
        },
    )
    (prep / "selection.sha256").write_text(finalization.sha(prep / "selection.json"))
    monkeypatch.setattr(finalization, "load_run", lambda _: {"prepared_source": str(prep)})
    (run / "weights").write_text("stale checkpoint")
    with pytest.raises(ValueError, match="changed"):
        finalization.validate_selection(prep)
    (run / "training-report.json").write_text("stale config report")
    with pytest.raises(ValueError, match="report changed"):
        finalization.validate_selection(prep)


def test_partial_publication_is_terminal(tmp_path, monkeypatch):
    run, prep = final_fixture(tmp_path, monkeypatch)
    (prep / "finalization").mkdir()
    with pytest.raises(ValueError, match="partially published"):
        finalization.finalize(run)


def test_selection_refuses_active_training_and_different_candidate(tmp_path, monkeypatch):
    run, prep = final_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        finalization, "load_run", lambda _: {"prepared_source": str(prep), "profile": "research"}
    )
    with finalization.lock(tmp_path / "outputs/.lar-operation.lock"):
        with pytest.raises(RuntimeError, match="active"):
            finalization.select(run, "development rationale")
    monkeypatch.setattr(
        finalization, "validate_selection", lambda _: ({"run": "other candidate"}, {})
    )
    with pytest.raises(ValueError, match="different frozen selection"):
        finalization.select(run, "development rationale")


def test_frozen_preparation_refuses_proposal_and_unfinished_training(tmp_path, monkeypatch):
    import training
    import trials

    atomic_json(tmp_path / "selection.json", {})
    monkeypatch.setattr(trials, "baseline", lambda _: {"prepared_source": str(tmp_path)})
    with pytest.raises(ValueError, match="frozen"):
        trials.propose(tmp_path, {}, "reason", "diagnostics.regions", tmp_path / "proposal.json")
    atomic_json(
        tmp_path / "training-report.json",
        {
            "prepared_source": str(tmp_path),
            "status": "pending",
            "commands": [],
        },
    )
    monkeypatch.setattr(training, "verify_identity", lambda _: None)
    monkeypatch.setattr(training.subprocess, "run", lambda *a, **k: pytest.fail("must not train"))
    with pytest.raises(ValueError, match="frozen"):
        training.run_stage(tmp_path, "train")
