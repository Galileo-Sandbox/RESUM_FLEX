"""Launch the bundled example with the application's real, pinned dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from lifecycle import atomic_json, inherited_fds, lock, sha, verify_identity

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def run(command: list[str], *, cwd: Path, env: dict | None = None) -> None:
    subprocess.run(command, cwd=cwd, env=env, check=True, pass_fds=inherited_fds())


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def checkout(parent: Path, name: str, source: dict) -> Path:
    target = parent / f"{name}-{source['commit']}"
    if not target.exists():
        # Publish the cache only after a complete checkout; interrupted fetches are retryable.
        with TemporaryDirectory(prefix=f".{name}-", dir=parent) as temporary:
            staging = Path(temporary) / "source"
            staging.mkdir()
            run(["git", "init", "-q", str(staging)], cwd=parent)
            run(["git", "remote", "add", "origin", source["url"]], cwd=staging)
            run(["git", "fetch", "--depth", "1", "origin", source["commit"]], cwd=staging)
            run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=staging)
            if git(staging, "rev-parse", "HEAD") != source["commit"]:
                raise ValueError(f"Fetched revision does not match {source['commit']}")
            staging.rename(target)
    if git(target, "rev-parse", "HEAD") != source["commit"]:
        raise ValueError(f"Wrong pinned revision in {target}; remove that cache and retry")
    if git(target, "remote", "get-url", "origin") != source["url"]:
        raise ValueError(f"Wrong source URL in {target}")
    if git(target, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError(f"Modified pinned checkout: {target}")
    return target


def integrated_source(path: Path) -> dict:
    """Fingerprint only framework source, never application data or saved outcomes."""
    path = path.resolve()
    folders = ("core", "schemas", "data", "viz")
    untracked = git(path, "ls-files", "--others", "--", *folders)
    if any(name.endswith(".py") for name in untracked.splitlines()):
        raise ValueError("Untracked framework Python source; commit it before integrated execution")
    names = git(path, "ls-files", "--", *folders, "pyproject.toml", "uv.lock").splitlines()
    names = [
        name for name in names if name.endswith(".py") or name in ("pyproject.toml", "uv.lock")
    ]
    if not names or not (path / "core/surrogates/__init__.py").is_file():
        raise ValueError("Integrated checkout lacks the generic surrogate toolkit")
    hashes = {name: sha(path / name) for name in sorted(set(names))}
    commit = git(path, "rev-parse", "HEAD")
    return {
        "mode": "integrated",
        "path": str(path),
        "commit": commit,
        "observed_commit": commit,
        "tree": git(path, "rev-parse", "HEAD^{tree}"),
        "dirty": bool(
            git(path, "status", "--porcelain", "--", *folders, "pyproject.toml", "uv.lock")
        ),
        "files_sha256": hashes,
        "source_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
    }


def verify_runtime(identity: dict, cache: Path) -> None:
    """Verify saved source identities without substituting today's configured pins."""
    for name in ("framework", "application"):
        spec = identity[name]
        if spec.get("mode", "pinned") == "integrated":
            if name != "framework" or integrated_source(Path(spec["path"])) != spec:
                raise ValueError("Integrated framework source changed since the recorded run")
        else:
            expected = Path(spec["path"]).resolve()
            if checkout(expected.parent, name, spec).resolve() != expected:
                raise ValueError(f"Recorded {name} source path does not match its revision")


def runtime_python(identity: dict, cache: Path) -> Path:
    """Old receipts use their historical cache; new receipts name the exact environment."""
    if "environment" not in identity:
        return cache / "environment/bin/python"
    record = identity["environment"]
    environment = Path(record["path"])
    python = Path(record["python"])
    if python.parent.parent != environment or not environment.is_relative_to(cache.resolve()):
        raise ValueError("Recorded runtime environment is outside its cache")
    return python


def resolve_mode(requested_mode: str | None, prepared_run: Path | None, cache: Path):
    """Inherit saved source identity; reject an explicit substitution before execution."""
    inherited_runtime = None
    if prepared_run is not None:
        inherited_runtime = json.loads((prepared_run.resolve() / "runtime.json").read_text())
        inherited_mode = inherited_runtime["framework"].get("mode", "pinned")
        if requested_mode is not None and requested_mode != inherited_mode:
            raise ValueError("Prepared runs/trials retain their recorded framework source")
        requested_mode = inherited_mode
        verify_runtime(inherited_runtime, cache)
    mode = requested_mode or "pinned"
    framework_identity = integrated_source(ROOT) if mode == "integrated" else None
    if inherited_runtime is not None and framework_identity is not None:
        if framework_identity != inherited_runtime["framework"]:
            raise ValueError("Prepared run uses a different integrated framework snapshot")
    return mode, framework_identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--framework-source",
        choices=("integrated", "pinned"),
        help="Use this integrated checkout (recommended) or the historical pin; "
        "existing commands default to pinned, saved trials inherit their source",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Recover this run after completed stages; never resume partial training",
    )
    parser.add_argument("--stage", choices=("preparation", "training"), default="preparation")
    parser.add_argument("--prepared-run", type=Path)
    parser.add_argument(
        "--stop-after",
        choices=("train", "predict", "score"),
        help="Stop at a durable stage boundary; recover with --resume",
    )
    parser.add_argument("--preset")
    parser.add_argument("--proposal", type=Path, help="Explicitly execute a saved follow-up")
    parser.add_argument("--profile", choices=("demo", "research"))
    args = parser.parse_args()
    if args.resume is not None:
        if (
            args.output_dir
            or args.proposal
            or args.prepared_run
            or args.profile
            or args.preset
            or args.stop_after
            or args.framework_source
        ):
            parser.error("--resume takes the saved run only; settings cannot be overridden")
        resume_run(args.resume.resolve())
        return
    if args.stop_after and args.stage != "training":
        parser.error("--stop-after requires training")
    if args.stop_after:
        os.environ["RESUM_STOP_AFTER"] = args.stop_after
    else:
        os.environ.pop("RESUM_STOP_AFTER", None)
    proposal = None
    proposal_bytes = None
    if args.proposal is not None:
        from trials import validate_proposal

        if args.stage != "training" or args.prepared_run is not None or args.profile == "demo":
            parser.error("A proposal requires research mode and supplies its own preparation")
        proposal_bytes = args.proposal.read_bytes()
        proposal = validate_proposal(args.proposal, content=proposal_bytes)
        baseline = json.loads((Path(proposal["baseline"]) / "training-report.json").read_text())
        args.prepared_run = Path(baseline["prepared_source"])
        args.profile = "research"
    args.profile = args.profile or "demo"
    expected_preset = (
        "lar"
        if args.stage == "preparation"
        else ("lar-research" if args.profile == "research" else "lar-training")
    )
    if args.preset is not None and args.preset != expected_preset:
        parser.error(f"This task runs preset {expected_preset!r}")
    if args.prepared_run is not None and args.stage != "training":
        parser.error("--prepared-run applies only to lar-train")
    if args.output_dir is not None and args.output_dir.resolve().exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    config = tomllib.loads((HERE / "config.toml").read_text())
    cache = ROOT / config["cache_root"]
    cache.mkdir(parents=True, exist_ok=True)
    mode, framework_identity = resolve_mode(args.framework_source, args.prepared_run, cache)
    sources = {"application": checkout(cache, "application", config["sources"]["application"])}
    sources["framework"] = (
        ROOT
        if mode == "integrated"
        else checkout(cache, "framework", config["sources"]["framework"])
    )
    environment = cache / ("environment-integrated" if mode == "integrated" else "environment")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONOPTIMIZE", None)
    env.update(UV_PROJECT_ENVIRONMENT=str(environment), PYTHONNOUSERSITE="1")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    # The framework owns its lock. The app documents installation into this environment.
    run(
        [
            "uv",
            "sync",
            "--no-active",
            "--frozen",
            "--group",
            "notebook",
            *(["--extra", "gp"] if mode == "integrated" else []),
        ],
        cwd=sources["framework"],
        env=env,
    )
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    constraints = cache / "framework-requirements.txt"
    with constraints.open("w") as stream:
        subprocess.run(
            [
                "uv",
                "export",
                "--frozen",
                "--group",
                "notebook",
                *(["--extra", "gp"] if mode == "integrated" else []),
                "--no-emit-project",
                "--no-hashes",
                "--format",
                "requirements-txt",
            ],
            cwd=sources["framework"],
            env=env,
            stdout=stream,
            check=True,
        )
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--constraint",
            str(constraints),
            "-e",
            str(sources["application"]),
        ],
        cwd=cache,
        env=env,
    )
    if args.output_dir is None:
        runs = ROOT / (
            config["output_root"] if args.stage == "preparation" else "outputs/lar-training"
        )
        runs.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix=datetime.now(UTC).strftime("%Y%m%d-%H%M%SZ-"), dir=runs))
    else:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    identity = {
        name: {
            **config["sources"][name],
            "observed_commit": git(path, "rev-parse", "HEAD"),
            "path": str(path),
        }
        for name, path in sources.items()
    }
    if framework_identity is not None:
        identity["framework"] = framework_identity
    identity["environment"] = {"path": str(environment.resolve()), "python": str(python.absolute())}
    authored = [
        *sorted(HERE.glob("*.py")),
        *sorted(HERE.glob("*.toml")),
        ROOT / "notebooks/lar_synthetic_preparation.ipynb",
        *sorted(HERE.glob("*.yaml")),
        *sorted((ROOT / "notebooks").glob("lar_synthetic_training.ipynb")),
    ]
    identity["example"] = {
        "root": str(ROOT),
        "commit": git(ROOT, "rev-parse", "HEAD"),
        "dirty": bool(git(ROOT, "status", "--porcelain")),
        "files_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in authored
        },
    }
    (output / "runtime.json").write_text(json.dumps(identity, indent=2) + "\n")
    with (output / "installed-requirements.txt").open("w") as stream:
        subprocess.run(
            ["uv", "pip", "freeze", "--python", str(python)], stdout=stream, check=True, env=env
        )
    if proposal is not None:
        expected_environment = Path(proposal["baseline"]) / "installed-requirements.txt"
        if (
            output / "installed-requirements.txt"
        ).read_bytes() != expected_environment.read_bytes():
            raise ValueError("Runtime packages changed since baseline; refusing trial")
    if args.stage == "training" and args.profile == "research" and args.prepared_run is None:
        preparation = output / "preparation"
        preparation.mkdir()
        (preparation / "runtime.json").write_text(json.dumps(identity, indent=2) + "\n")
        (preparation / "request.json").write_text(json.dumps({"profile": "research"}))
        run(
            [str(python), str(HERE / "run_notebook.py"), str(preparation), "preparation"],
            cwd=preparation,
            env=env,
        )
        prepared_report = json.loads((preparation / "report.json").read_text())
        prepared_report["status"] = "complete"
        (preparation / "report.json").write_text(json.dumps(prepared_report, indent=2) + "\n")
        args.prepared_run = preparation
    if proposal is not None:
        (output / "proposal.json").write_bytes(proposal_bytes)
    if args.stage == "training":
        (output / "request.json").write_text(
            json.dumps(
                {
                    "prepared_run": str(args.prepared_run.resolve()) if args.prepared_run else None,
                    "profile": args.profile,
                    "proposal": str(args.proposal.resolve()) if args.proposal else None,
                }
            )
            + "\n"
        )
    if args.stage == "training":
        atomic_json(
            output / "recovery.json",
            {
                "version": 1,
                "run": str(output),
                "stage": "training",
                "request_sha256": {
                    name: sha(output / name)
                    for name in ("runtime.json", "request.json", "installed-requirements.txt")
                    + (("proposal.json",) if proposal else ())
                },
            },
        )
    # Use the fresh output cwd so imports resolve from the recorded installed framework.
    try:
        run(
            [str(python), str(HERE / "run_notebook.py"), str(output), args.stage],
            cwd=output,
            env=env,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Notebook stopped; inspect {output / f'lar_synthetic_{args.stage}.failed.ipynb'}. "
            f"For an initialized training run: pixi run lar-train --resume {output}"
        ) from error
    publish_run(output, args.stage, identity, config, cache, proposal)


def publish_run(output, stage, identity, config, cache, proposal=None):
    verify_runtime(identity, cache)  # Detect source changes during execution too.
    if git(ROOT, "rev-parse", "HEAD") != identity["example"]["commit"]:
        raise ValueError("Example revision changed during execution")
    for name, expected in identity["example"]["files_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Example source changed during execution: {name}")
    if proposal is not None:
        from trials import validate_proposal

        validate_proposal(output / "proposal.json")
    report_path = output / ("report.json" if stage == "preparation" else "training-report.json")
    report = json.loads(report_path.read_text())
    report["status"] = "complete"
    report["source_integrity_after_run"] = "no tracked or non-ignored source changes"
    if stage == "training":
        if (output / "lar_synthetic_training.failed.ipynb").exists():
            report["recovery_note"] = (
                "Earlier failed notebook retained as historical evidence; "
                "superseded by the completed executed notebook."
            )
        report["completed_artifacts"] = {
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in (
                "lar_synthetic_training.executed.ipynb",
                "diagnostics.png",
                "validation.png",
                "installed-requirements.txt",
            )
        }
    atomic_json(report_path, report)
    if stage == "training":
        (output / "training-report.sha256").write_text(
            hashlib.sha256(report_path.read_bytes()).hexdigest() + "\n"
        )


def resume_run(output):
    os.environ.pop("RESUM_STOP_AFTER", None)
    if not (output / "recovery.json").exists():
        raise ValueError(
            "No recovery receipt: interrupted initial preparation is unsupported; "
            "preserve this output and explicitly start a new run"
        )
    record = verify_identity(output)
    if record["run"] != str(output) or record["stage"] != "training":
        raise ValueError("Recovery identity/path mismatch")
    identity = json.loads((output / "runtime.json").read_text())
    if identity["example"].get("root") != str(ROOT):
        raise ValueError("Resume from the original checkout; saved absolute paths must stay valid")
    if git(ROOT, "rev-parse", "HEAD") != identity["example"]["commit"]:
        raise ValueError("Resume requires the original Git revision; no stages executed")
    config = tomllib.loads((HERE / "config.toml").read_text())
    cache = ROOT / config["cache_root"]
    verify_runtime(identity, cache)
    python = runtime_python(identity, cache)
    installed = subprocess.check_output(["uv", "pip", "freeze", "--python", str(python)])
    if installed != (output / "installed-requirements.txt").read_bytes():
        raise ValueError("Installed runtime changed; recovery stopped")
    report_path = output / "training-report.json"
    if report_path.exists() and json.loads(report_path.read_text())["status"] == "complete":
        from studies import load_run

        load_run(output)
        print(f"Already complete; no stages executed: {report_path}")
        return
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    env.update(
        PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    run([str(python), str(HERE / "run_notebook.py"), str(output), "training"], cwd=output, env=env)
    proposal = (
        json.loads((output / "proposal.json").read_text())
        if (output / "proposal.json").exists()
        else None
    )
    publish_run(output, "training", identity, config, cache, proposal)
    print(f"Recovered same run: {report_path}")


if __name__ == "__main__":
    try:
        (ROOT / "outputs").mkdir(exist_ok=True)
        with lock(ROOT / "outputs/.lar-operation.lock") as operation:
            os.environ["RESUM_LOCK_FDS"] = str(operation.fileno())
            main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(
            f"LAr run stopped: {error}. Review the preceding stage error and named path."
        ) from error
