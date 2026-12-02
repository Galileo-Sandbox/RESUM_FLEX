"""Execute the human tutorial in the pinned interpreter and save only fresh outputs."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from lifecycle import inherited_fds
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent


def main():
    output = Path(sys.argv[1]).resolve()
    stage = sys.argv[2] if len(sys.argv) > 2 else "preparation"
    name = f"lar_synthetic_{stage}"
    source = HERE.parents[1] / "notebooks" / f"{name}.ipynb"
    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    # This is a recorded runner parameter; the tutorial still runs each scientific step visibly.
    notebook.cells.insert(
        1,
        nbformat.v4.new_code_cell(
            f"# Runner-injected paths; rerun the public Pixi task, not this saved copy.\n"
            f"from pathlib import Path\nimport sys\n"
            f"OUTPUT = Path({str(output)!r})\n"
            f"sys.path.insert(0, {str(HERE)!r})"
        ),
    )
    notebook.metadata["tutorial_source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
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
            client.execute(cwd=str(output), cleanup_kc=True, pass_fds=inherited_fds())
        except Exception:
            nbformat.write(notebook, output / f"{name}.failed.ipynb")
            raise
    target = output / f"{name}.executed.ipynb"
    nbformat.write(notebook, target)
    print(f"Completed {stage} notebook. Open: {target}")
    report = "report.json" if stage == "preparation" else "training-report.json"
    print(f"Machine-readable evidence: {output / report}")


if __name__ == "__main__":
    main()
