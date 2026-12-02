"""Execute the S1 tutorial in this interpreter and preserve a fresh notebook."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from study_presets import resolve_preset

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/minimal_example.ipynb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Use a specific new directory instead of an automatic run folder",
    )
    parser.add_argument("--preset", help="Study preset from study-presets.toml")
    args = parser.parse_args()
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
    notebook = nbformat.read(SOURCE, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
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
    nbformat.write(notebook, target)
    print(target)


if __name__ == "__main__":
    main()
