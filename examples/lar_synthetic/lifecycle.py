"""Local stage receipts and inherited process locks, not optimizer checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def lock(path):
    """Caller retains the file; pass its descriptor to every surviving descendant."""
    if os.name != "posix":
        raise RuntimeError("Study recovery/finalization currently requires POSIX flock")
    import fcntl

    handle = Path(path).open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f"Another operation is active: {path}") from None
    return handle


def inherited_fds():
    return tuple(int(v) for v in os.environ.get("RESUM_LOCK_FDS", "").split(",") if v)


def hashes(root, folder):
    root, folder = Path(root), Path(folder)
    paths = sorted(folder.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("Symlinked stage outputs are unsupported")
    result = {str(p.relative_to(root)): sha(p) for p in paths if p.is_file()}
    if not result:
        raise ValueError(f"No stage outputs: {folder}")
    return result


def verify(root, expected):
    root = Path(root).resolve()
    if not expected:
        raise ValueError("Missing artifact receipt")
    for name, digest in expected.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or "reserved" in path.relative_to(root).parts:
            raise ValueError("Unsafe receipt path")
        if sha(path) != digest:
            raise ValueError(f"Recorded artifact changed: {path}")


def verify_identity(output):
    output = Path(output)
    runtime = read(output / "runtime.json")
    root = Path(__file__).resolve().parents[2]
    verify(root, runtime["example"]["files_sha256"])
    record = read(output / "recovery.json")
    verify(output, record["request_sha256"])
    if (output / "training-report.json").exists():
        report = read(output / "training-report.json")
        verify(output, report["config_sha256"])
        verify(Path(report["prepared_source"]), report["prepared_fingerprint"])
        verify(Path(report["prepared_source"]) / "inputs", report["development_sha256"])
        for entry in report["commands"]:
            if entry["status"] == "finished":
                verify(output, entry["artifacts"])
    return record
