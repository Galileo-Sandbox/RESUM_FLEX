"""Execute the S1 tutorial in this interpreter and preserve a fresh notebook."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from study_presets import resolve_preset

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/minimal_example.ipynb"


def source_hashes():
    paths = [
        SOURCE,
        ROOT / "scripts/run_minimal_example.py",
        ROOT / "scripts/s1_studies.py",
        ROOT / "notebooks/config_minimal.yaml",
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
        *sorted((ROOT / "core").glob("*.py")),
        *sorted((ROOT / "schemas").glob("*.py")),
        *sorted((ROOT / "data").glob("*.py")),
    ]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Use a specific new directory instead of an automatic run folder",
    )
    parser.add_argument("--preset", help="Study preset from study-presets.toml")
    parser.add_argument(
        "--training-seed",
        type=int,
        help="CNP training sampling seed; initialization and evaluation seeds stay fixed",
    )
    parser.add_argument("--proposal", type=Path, help="Explicitly execute a saved S1 proposal")
    args = parser.parse_args()
    proposal = None
    proposal_bytes = None
    if args.proposal:
        from s1_studies import validate_proposal

        if args.training_seed is not None:
            parser.error("A proposal supplies its own training seed")
        proposal_bytes = args.proposal.read_bytes()
        proposal = validate_proposal(args.proposal, content=proposal_bytes)
        args.training_seed = proposal["config_diff"]["training.seed"]["after"]
    if args.training_seed is not None and not 0 <= args.training_seed < 2**31:
        parser.error("training seed must be in 0..2^31-1")
    try:
        preset = resolve_preset(args.preset, root=ROOT)
    except ValueError as error:
        parser.error(str(error))
    if preset["name"] != "s1":
        parser.error("This task runs preset 's1'; use the selected preset's public command")
    try:
        import GPy  # noqa: F401
        import nbformat
        from jupyter_client import AsyncKernelManager
        from jupyter_client.kernelspec import KernelSpecManager
        from nbclient import NotebookClient
    except ImportError as error:
        parser.error(f"{error}. Run pixi run demo from the repository root")
    if args.output_dir is None:
        runs = ROOT / preset["output_root"]
        runs.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now(UTC).strftime("%Y%m%d-%H%M%SZ-")
        output = Path(mkdtemp(prefix=prefix, dir=runs))
    else:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    print(f"Running S1 in {output}", flush=True)
    before_source = source_hashes()
    notebook = nbformat.read(SOURCE, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    config_path = output / "config.yaml"
    config_bytes = (ROOT / "notebooks/config_minimal.yaml").read_bytes()
    if args.training_seed is not None:
        import yaml

        config = yaml.safe_load(config_bytes)
        config["training"]["seed"] = args.training_seed
        config_bytes = yaml.safe_dump(config, sort_keys=False).encode()
    config_path.write_bytes(config_bytes)
    notebook.cells.insert(1, nbformat.v4.new_code_cell(f"STUDY_CONFIG_PATH = {str(config_path)!r}"))
    notebook.metadata["tutorial_source_sha256"] = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    # A private kernelspec prevents a user-level python3 kernel selecting another environment.
    with TemporaryDirectory() as directory:
        spec = Path(directory) / "resum-minimal"
        spec.mkdir()
        (spec / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    "display_name": "RESUM minimal example",
                    "language": "python",
                }
            )
        )
        manager = AsyncKernelManager(
            kernel_name="resum-minimal",
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[directory]),
        )
        client = NotebookClient(notebook, km=manager, timeout=600, allow_errors=False)
        try:
            client.execute(cwd=str(ROOT), cleanup_kc=True)
        except Exception:
            nbformat.write(notebook, output / "minimal_example.failed.ipynb")
            raise
    target = output / "minimal_example.executed.ipynb"
    observations = [
        out["data"]["application/json"]
        for cell in notebook.cells
        for out in cell.get("outputs", [])
        if "application/json" in out.get("data", {})
    ]
    if len(observations) != 1:
        raise ValueError("Expected one durable S1 observation")
    result = observations[0]
    result["source"] = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "files_sha256": before_source,
    }
    if source_hashes() != before_source:
        raise ValueError("Source changed during execution; result not completed")
    if proposal:
        validate_proposal(args.proposal, content=proposal_bytes)
    nbformat.write(notebook, target)
    print(target)
    result["notebook_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    result["proposal"] = proposal
    if proposal:
        (output / "proposal.json").write_bytes(proposal_bytes)
        result["proposal_sha256"] = hashlib.sha256(proposal_bytes).hexdigest()
    (output / "study-result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
