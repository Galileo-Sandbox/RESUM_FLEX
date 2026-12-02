"""Real CPU notebook journey; requires the locked notebook + GP environment."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/minimal_example.ipynb"


def test_minimal_example_journey(tmp_path):
    pytest.importorskip("nbclient", reason="Use the tutorial's notebook environment")
    pytest.importorskip("GPy", reason="Use the tutorial's GP environment")
    before = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    output = tmp_path / "fresh"
    command = [sys.executable, "scripts/run_minimal_example.py", "--output-dir", str(output)]
    subprocess.run(command, cwd=ROOT, check=True, timeout=600)
    notebook = json.loads((output / "minimal_example.executed.ipynb").read_text())
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert all(c["execution_count"] is not None for c in cells)
    outputs = [o for c in cells for o in c["outputs"]]
    assert not any(o["output_type"] == "error" for o in outputs)
    for heading in ("Where does reconstruction miss", "What changed after acquisition"):
        index = next(
            i for i, cell in enumerate(notebook["cells"]) if heading in "".join(cell["source"])
        )
        figure = notebook["cells"][index + 1]
        assert any("image/png" in out.get("data", {}) for out in figure["outputs"])
    (result,) = [
        o["data"]["application/json"] for o in outputs if "application/json" in o.get("data", {})
    ]
    assert result["scenario"] == "S1"
    assert Path(result["kernel_executable"]).resolve() == Path(sys.executable).resolve()
    assert (
        result["config_sha256"]
        == hashlib.sha256((ROOT / result["config_path"]).read_bytes()).hexdigest()
    )
    assert result["config"]["training"]["n_steps"] == 500
    prediction = result["initial_posterior"]
    assert prediction["stage"] == "before IVR"
    assert prediction["theta"][0] == pytest.approx(-1 + 2 * 50 / 99)
    assert math.isfinite(prediction["mean"])
    assert math.isfinite(prediction["variance"]) and prediction["variance"] >= 0
    acquisition = result["first_acquisition"]
    assert len(acquisition["theta"]) == 1
    assert -1 <= acquisition["theta"][0] <= 1
    (table_cell,) = [c for c in cells if "records = loop.run" in "".join(c["source"])]
    text = "".join("".join(o.get("text", [])) for o in table_cell["outputs"])
    rows = text.split("shrunk?")[-1].strip().splitlines()
    assert len(rows) == 3
    assert int(rows[0].split()[0]) == acquisition["step"]
    assert float(rows[0].split()[1]) == pytest.approx(acquisition["theta"][0], abs=0.0005)
    assert notebook["metadata"]["tutorial_source_sha256"] == before
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == before
    repeat = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=30)
    assert repeat.returncode != 0
    assert b"FileExistsError" in repeat.stderr


def test_stale_outputs_cannot_survive_failed_execution(tmp_path):
    pytest.importorskip("nbclient")
    pytest.importorskip("GPy")
    checkout = tmp_path / "checkout"
    (checkout / "scripts").mkdir(parents=True)
    (checkout / "notebooks").mkdir()
    runner = checkout / "scripts/run_minimal_example.py"
    runner.write_bytes((ROOT / "scripts/run_minimal_example.py").read_bytes())
    (checkout / "scripts/study_presets.py").write_bytes(
        (ROOT / "scripts/study_presets.py").read_bytes()
    )
    (checkout / "study-presets.toml").write_bytes((ROOT / "study-presets.toml").read_bytes())
    for relative in (
        "scripts/s1_studies.py",
        "notebooks/config_minimal.yaml",
        "pyproject.toml",
        "uv.lock",
    ):
        (checkout / relative).write_bytes((ROOT / relative).read_bytes())
    notebook = json.loads(SOURCE.read_text())
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        cell["execution_count"] = 99
        cell["outputs"] = [
            {"output_type": "stream", "name": "stdout", "text": ["STALE_SUCCESS_SENTINEL"]}
        ]
    code_cells[0]["source"] = ['raise RuntimeError("intentional incomplete-run probe")']
    (checkout / "notebooks/minimal_example.ipynb").write_text(json.dumps(notebook))
    output = tmp_path / "incomplete"
    run = subprocess.run(
        [sys.executable, str(runner), "--output-dir", str(output)],
        cwd=checkout,
        capture_output=True,
        timeout=60,
    )
    assert run.returncode != 0
    assert not (output / "minimal_example.executed.ipynb").exists()
    failed = json.loads((output / "minimal_example.failed.ipynb").read_text())
    outputs = [o for c in failed["cells"] for o in c.get("outputs", [])]
    assert "STALE_SUCCESS_SENTINEL" not in json.dumps(outputs)
    assert any(o["output_type"] == "error" for o in outputs)
    assert any(c["execution_count"] is None for c in failed["cells"] if c["cell_type"] == "code")
