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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def run(command: list[str], *, cwd: Path, env: dict | None = None) -> None:
    subprocess.run(command, cwd=cwd, env=env, check=True)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preset", default="lar")
    args = parser.parse_args()
    if args.preset != "lar":
        parser.error("This task prepares preset 'lar'; use pixi run demo for 's1'")
    if args.output_dir is not None and args.output_dir.resolve().exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    config = tomllib.loads((HERE / "config.toml").read_text())
    cache = ROOT / config["cache_root"]
    cache.mkdir(parents=True, exist_ok=True)
    sources = {name: checkout(cache, name, spec) for name, spec in config["sources"].items()}
    environment = cache / "environment"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONOPTIMIZE", None)
    env.update(UV_PROJECT_ENVIRONMENT=str(environment), PYTHONNOUSERSITE="1")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    # The framework owns its lock. The app documents installation into this environment.
    run(
        ["uv", "sync", "--no-active", "--frozen", "--group", "notebook"],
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
        runs = ROOT / config["output_root"]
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
    authored = [
        *sorted(HERE.glob("*.py")),
        HERE / "config.toml",
        ROOT / "notebooks/lar_synthetic_preparation.ipynb",
    ]
    identity["example"] = {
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
    # This workspace core/schemas must not shadow the pinned fork; use the fresh output cwd.
    try:
        run([str(python), str(HERE / "run_notebook.py"), str(output)], cwd=output, env=env)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Notebook failed; inspect {output / 'lar_synthetic_preparation.failed.ipynb'}"
        ) from error
    for name, spec in config["sources"].items():
        checkout(cache, name, spec)  # Detect source changes made during execution too.
    report_path = output / "report.json"
    report = json.loads(report_path.read_text())
    report["status"] = "complete"
    report["source_integrity_after_run"] = "no tracked or non-ignored source changes"
    report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(
            f"LAr preparation stopped: {error}. Review the preceding stage error and named path."
        ) from error
