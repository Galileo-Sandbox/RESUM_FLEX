"""Receipt semantics and real inherited locks; scientific lifecycle has its own gate."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lifecycle import atomic_json, hashes, lock, verify  # noqa: E402


def test_receipt_corruption(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    weight = model / "weights"
    weight.write_bytes(b"original")
    receipt = hashes(tmp_path, model)
    verify(tmp_path, receipt)
    weight.write_bytes(b"stale")
    with pytest.raises(ValueError, match="changed"):
        verify(tmp_path, receipt)
    for path in ("../outside", "inputs/reserved/test"):
        with pytest.raises(ValueError, match="Unsafe"):
            verify(tmp_path, {path: "unused"})
    weight.unlink()
    with pytest.raises(OSError):
        verify(tmp_path, receipt)


def test_failed_publication_retains_pending(tmp_path):
    path = tmp_path / "state.json"
    atomic_json(path, {"status": "pending"})
    with pytest.raises(ValueError):
        atomic_json(path, {"status": "complete", "score": float("nan")})
    assert json.loads(path.read_text()) == {"status": "pending"}


@pytest.mark.skipif(os.name != "posix", reason="POSIX recovery contract")
def test_child_keeps_lock_after_parent_dies(tmp_path):
    source = Path(__file__).resolve().parents[1]
    lockfile = tmp_path / "lock"
    program = """import subprocess,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from lifecycle import lock
f=lock(Path(sys.argv[2]))
p=subprocess.Popen([sys.executable,'-c','import sys; sys.stdin.read()'],
                   stdin=subprocess.PIPE,pass_fds=(f.fileno(),))
print(p.pid,flush=True)
input()
"""
    parent = subprocess.Popen(
        [sys.executable, "-c", program, str(source), str(lockfile)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    pid = int(parent.stdout.readline())
    try:
        with pytest.raises(RuntimeError, match="active"):
            lock(lockfile)
        os.kill(pid, signal.SIGSTOP)
        parent.kill()
        parent.wait(timeout=5)
        with pytest.raises(RuntimeError, match="active"):
            lock(lockfile)
    finally:
        os.kill(pid, signal.SIGKILL)
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)


@pytest.mark.parametrize("completed", [False, True])
def test_training_is_never_implicitly_repeated(tmp_path, monkeypatch, completed):
    import training

    model = tmp_path / "model"
    model.mkdir()
    (model / "weights").write_text("saved")
    entry = {"stage": "train", "status": "finished" if completed else "running"}
    if completed:
        entry["artifacts"] = hashes(tmp_path, model)
    atomic_json(
        tmp_path / "training-report.json",
        {
            "prepared_source": str(tmp_path),
            "status": "pending",
            "commands": [entry],
        },
    )
    monkeypatch.setattr(training, "verify_identity", lambda _: None)
    monkeypatch.setattr(training.subprocess, "run", lambda *a, **k: pytest.fail("must not train"))
    if completed:
        training.run_stage(tmp_path, "train")
        (model / "weights").write_text("different")
        with pytest.raises(ValueError, match="changed"):
            training.run_stage(tmp_path, "train")
    else:
        with pytest.raises(ValueError, match="Partial optimizer/RNG"):
            training.run_stage(tmp_path, "train")
        assert (model / "weights").read_text() == "saved"


def test_archive_crash_does_not_collide_and_retry_is_bounded(tmp_path, monkeypatch):
    import training

    (tmp_path / "model").mkdir()
    (tmp_path / "attempts/predict-old").mkdir(parents=True)
    atomic_json(
        tmp_path / "training-report.json",
        {
            "prepared_source": str(tmp_path),
            "status": "running predict",
            "commands": [
                {"stage": "train", "status": "finished"},
                {"stage": "predict", "status": "running"},
            ],
        },
    )
    monkeypatch.setattr(training, "verify_identity", lambda _: None)

    def stopped(*a, **kw):
        raise RuntimeError("interrupted before launch")

    monkeypatch.setattr(training.subprocess, "run", stopped)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="interrupted"):
            training.run_stage(tmp_path, "predict")
    with pytest.raises(ValueError, match="retry limit"):
        training.run_stage(tmp_path, "predict")
    assert len(list((tmp_path / "attempts").iterdir())) == 3
