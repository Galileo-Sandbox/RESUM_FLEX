"""Execute the human tutorial in the pinned interpreter and save only fresh outputs."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "notebooks/lar_synthetic_preparation.ipynb"


def main():
    output = Path(sys.argv[1]).resolve()
    notebook = nbformat.read(SOURCE, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    # This is a recorded runner parameter; the tutorial still runs each scientific step visibly.
    notebook.cells.insert(
        1,
        nbformat.v4.new_code_cell(
            f"# Runner-injected paths; rerun with pixi run lar-demo, not this saved copy.\n"
            f"from pathlib import Path\nimport sys\n"
            f"OUTPUT = Path({str(output)!r})\n"
            f"sys.path.insert(0, {str(HERE)!r})"
        ),
    )
    notebook.metadata["tutorial_source_sha256"] = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    with TemporaryDirectory() as directory:
        spec = Path(directory) / "lar-preparation"
        spec.mkdir()
        (spec / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    "display_name": "Pinned LAr preparation",
                    "language": "python",
                }
            )
        )
        manager = AsyncKernelManager(
            kernel_name="lar-preparation",
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[directory]),
        )
        client = NotebookClient(notebook, km=manager, timeout=300, allow_errors=False)
        try:
            client.execute(cwd=str(output), cleanup_kc=True)
        except Exception:
            nbformat.write(notebook, output / "lar_synthetic_preparation.failed.ipynb")
            raise
    target = output / "lar_synthetic_preparation.executed.ipynb"
    nbformat.write(notebook, target)
    report_path = output / "report.json"
    report = json.loads(report_path.read_text())
    report["status"] = "complete"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Prepared development data. Open: {target}")
    print(f"Machine-readable evidence: {output / 'report.json'}")


if __name__ == "__main__":
    main()
