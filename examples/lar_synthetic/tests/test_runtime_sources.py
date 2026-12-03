"""Integrated source provenance rejects drift without reading scientific outcomes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap  # noqa: E402


def source_repo(tmp_path):
    root = tmp_path / "source"
    (root / "core/surrogates").mkdir(parents=True)
    (root / "core/surrogates/__init__.py").write_text("# toolkit\n")
    (root / "pyproject.toml").write_text('[project]\nname="fixture"\n')
    (root / "uv.lock").write_text("version=1\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    return root


def test_integrated_snapshot_detects_untracked_source_and_changed_revision(tmp_path, monkeypatch):
    root = source_repo(tmp_path)
    recorded = bootstrap.integrated_source(root)
    identity = {"framework": recorded, "application": {"path": str(tmp_path / "app")}}
    monkeypatch.setattr(bootstrap, "checkout", lambda *a: tmp_path / "app")
    bootstrap.verify_runtime(identity, tmp_path)
    injected = root / "core/injected.py"
    injected.write_text("# untracked\n")
    with pytest.raises(ValueError, match="Untracked"):
        bootstrap.integrated_source(root)
    injected.unlink()
    (root / "uv.lock").write_text("version=2\n")
    with pytest.raises(ValueError, match="changed"):
        bootstrap.verify_runtime(identity, tmp_path)
    (root / "uv.lock").write_text("version=1\n")
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-qm",
            "new",
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="changed"):
        bootstrap.verify_runtime(identity, tmp_path)


def test_runtime_path_preserves_historical_fallback_and_rejects_escape(tmp_path):
    assert bootstrap.runtime_python({}, tmp_path) == tmp_path / "environment/bin/python"
    env = tmp_path / "environment-integrated"
    identity = {"environment": {"path": str(env), "python": str(env / "bin/python")}}
    assert bootstrap.runtime_python(identity, tmp_path) == env / "bin/python"
    identity["environment"]["python"] = "/elsewhere/bin/python"
    with pytest.raises(ValueError, match="outside"):
        bootstrap.runtime_python(identity, tmp_path)


def test_source_identity_rejects_split_core_schema_imports(tmp_path, monkeypatch):
    import legend_optical_map_ml
    import workflow

    import core
    import schemas.data_models

    runtime = {
        "framework": {"path": str(Path(schemas.data_models.__file__).resolve().parents[1])},
        "application": {"path": str(Path(legend_optical_map_ml.__file__).resolve().parent)},
    }
    (tmp_path / "runtime.json").write_text(json.dumps(runtime))
    monkeypatch.setattr(core, "__file__", "/elsewhere/core/__init__.py")
    with pytest.raises(RuntimeError, match="Wrong framework import"):
        workflow.source_identity(tmp_path)


def test_source_mode_inherits_and_rejects_substitution(tmp_path, monkeypatch):
    root = source_repo(tmp_path)
    monkeypatch.setattr(bootstrap, "ROOT", root)
    monkeypatch.setattr(bootstrap, "verify_runtime", lambda *a: None)
    assert bootstrap.resolve_mode(None, None, tmp_path) == ("pinned", None)
    (tmp_path / "runtime.json").write_text(json.dumps({"framework": {}}))
    assert bootstrap.resolve_mode(None, tmp_path, tmp_path) == ("pinned", None)
    with pytest.raises(ValueError, match="retain"):
        bootstrap.resolve_mode("integrated", tmp_path, tmp_path)
    recorded = bootstrap.integrated_source(root)
    (tmp_path / "runtime.json").write_text(json.dumps({"framework": recorded}))
    assert bootstrap.resolve_mode(None, tmp_path, tmp_path) == ("integrated", recorded)
    (root / "uv.lock").write_text("version=2\n")
    with pytest.raises(ValueError, match="different integrated"):
        bootstrap.resolve_mode(None, tmp_path, tmp_path)


@pytest.mark.parametrize("record_alias", [False, True])
def test_source_identity_accepts_runtime_alias_but_rejects_other_environment(
    tmp_path, monkeypatch, record_alias
):
    import legend_optical_map_ml
    import workflow

    import schemas.data_models

    environment = tmp_path / "scratch/environment"
    environment.mkdir(parents=True)
    alias = tmp_path / "outputs"
    alias.symlink_to(environment, target_is_directory=True)
    runtime = {
        "framework": {"path": str(Path(schemas.data_models.__file__).resolve().parents[1])},
        "application": {"path": str(Path(legend_optical_map_ml.__file__).resolve().parent)},
        "environment": {"path": str(alias if record_alias else environment)},
    }
    (tmp_path / "runtime.json").write_text(json.dumps(runtime))
    prefix = str(environment if record_alias else alias)
    monkeypatch.setattr(sys, "prefix", prefix)
    assert workflow.source_identity(tmp_path)["sys_prefix"] == prefix

    other = tmp_path / "other-environment"
    other.mkdir()
    monkeypatch.setattr(sys, "prefix", str(other))
    with pytest.raises(RuntimeError, match="Wrong runtime environment prefix"):
        workflow.source_identity(tmp_path)


def test_ignored_python_source_is_also_rejected(tmp_path):
    root = source_repo(tmp_path)
    (root / ".gitignore").write_text("injected.py\n")
    (root / "core/injected.py").write_text("# importable despite ignore\n")
    with pytest.raises(ValueError, match="Untracked"):
        bootstrap.integrated_source(root)
