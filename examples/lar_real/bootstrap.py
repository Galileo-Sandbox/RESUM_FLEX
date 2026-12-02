"""Run a bounded real LAr pilot with a pinned application and a reusable raw-data cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples/lar_synthetic"))
from bootstrap import checkout, integrated_source  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.toml")
    parser.add_argument("--host", help="SSH login, e.g. yourname@perlmutter.nersc.gov")
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--offline", action="store_true", help="Require a previously downloaded cache"
    )
    parser.add_argument(
        "--runtime", type=Path, help="Reuse an existing scientific Python environment"
    )
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    supported_root = (
        "/global/cfs/cdirs/m2676/users/calgaro/lbnl_secondment/"
        "voxel_sets_x-800-600_y+50+250_z+400+600_5mm"
    )
    if config["remote_root"] != supported_root:
        parser.error("This pilot supports only the pinned negative-x volume; restore remote_root")
    cache = (args.cache_dir or ROOT / config["cache_root"]).resolve()
    output = (
        args.output_dir
        or ROOT / config["output_root"] / datetime.now(UTC).strftime("%Y%m%d-%H%M%SZ")
    ).resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}; use a fresh directory")
    cache.mkdir(parents=True, exist_ok=True)
    pins = tomllib.loads((ROOT / "examples/lar_synthetic/config.toml").read_text())
    app = checkout(cache, "application", pins["sources"]["application"])
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
        MPLCONFIGDIR=str(cache / "matplotlib"),
    )
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONOPTIMIZE", None)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(app)])
    python = args.runtime.absolute() if args.runtime else cache / "environment/bin/python"
    if not args.runtime:
        env["UV_PROJECT_ENVIRONMENT"] = str(cache / "environment")
        subprocess.run(
            ["uv", "sync", "--no-active", "--frozen", "--group", "notebook", "--extra", "gp"],
            cwd=ROOT,
            env=env,
            check=True,
        )
        constraints = cache / "framework-requirements.txt"
        with constraints.open("w") as handle:
            subprocess.run(
                [
                    "uv",
                    "export",
                    "--frozen",
                    "--group",
                    "notebook",
                    "--extra",
                    "gp",
                    "--no-emit-project",
                    "--no-hashes",
                    "--format",
                    "requirements-txt",
                ],
                cwd=ROOT,
                env=env,
                stdout=handle,
                check=True,
            )
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--constraint",
                str(constraints),
                "-e",
                str(app),
            ],
            env=env,
            check=True,
        )
    output.mkdir(parents=True)
    records = []

    def call(command, timeout=600):
        records.append(command)
        (output / "actions.json").write_text(json.dumps(records, indent=2))
        subprocess.run(command, check=True, cwd=ROOT, env=env, timeout=timeout)

    manifests = cache / "manifests"
    manifests.mkdir(exist_ok=True)
    host = args.host or config["ssh_host"]
    if host.startswith("-"):
        parser.error("Invalid SSH host")
    identity = (args.identity or Path(config["ssh_identity"])).expanduser()
    ssh = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=20",
        "-i",
        str(identity),
        "-o",
        "IdentitiesOnly=yes",
    ]
    if not args.offline:
        call(
            [
                "scp",
                "-q",
                "-o",
                "BatchMode=yes",
                "-i",
                str(identity),
                "-o",
                "IdentitiesOnly=yes",
                host + ":" + config["remote_root"] + "/voxels_*.csv",
                str(manifests),
            ]
        )
    shutil.copytree(manifests, output / "manifests")
    call([str(python), str(HERE / "select_inputs.py"), str(output), str(app), str(cache)])
    if not args.offline:
        call(
            [
                "rsync",
                "-a",
                "--files-from=" + str(output / "files.txt"),
                "--relative",
                "-e",
                shlex.join(ssh),
                host + ":/",
                str(cache / "download") + "/",
            ]
        )
    raw = cache / "raw"
    if not raw.exists():
        raw.symlink_to(
            cache / "download" / config["remote_root"].lstrip("/"), target_is_directory=True
        )
    rows = json.loads((output / "selection.json").read_text())["rows"]
    raw_hashes = {
        r["source"]: hashlib.sha256(Path(r["local"]).read_bytes()).hexdigest() for r in rows
    }
    identity_record = {
        "framework": integrated_source(ROOT),
        "application": pins["sources"]["application"],
        "python": str(python),
        "raw_sha256": raw_hashes,
        "config": config,
        "script_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")
        },
        "manifest_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (output / "manifests").glob("*.csv")
        },
    }
    identity_record["selected_sources_sha256"] = hashlib.sha256(
        json.dumps(sorted(raw_hashes), separators=(",", ":")).encode()
    ).hexdigest()
    (output / "identity.json").write_text(json.dumps(identity_record, indent=2))
    with (output / "packages.json").open("w") as f:
        subprocess.run(
            [
                str(python),
                "-c",
                "import importlib.metadata,json; "
                "print(json.dumps({d.metadata['Name']:d.version "
                "for d in importlib.metadata.distributions()},sort_keys=True,indent=2))",
            ],
            env=env,
            check=True,
            stdout=f,
        )
    for stage in ("execute.py", "verify.py", "replay.py"):
        call([str(python), str(HERE / stage), str(output)], timeout=1800)
    print(f"Completed real-data pilot and exact same-environment replay: {output}")
    print(
        "This is a bounded LF-only pilot, not a reproduction of Ann's benchmark. "
        "See verification.json and real-data-pilot.png."
    )


if __name__ == "__main__":
    main()
