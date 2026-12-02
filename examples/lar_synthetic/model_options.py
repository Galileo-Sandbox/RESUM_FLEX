"""Bounded application choices over existing native event models; no model algorithms."""

from __future__ import annotations

import copy
import json
import os
import subprocess
from pathlib import Path

FIELD_ENCODING = {
    "kind": "fourier",
    "columns": "theta",
    "n_frequencies": 4,
    "max_frequency": 2.0,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_model(model):
    """Validate the canonical bounded spec without importing a scientific runtime."""
    kind = model.get("kind")
    require(kind in ("mlp", "field"), "Supported LAr support models: mlp or field with BLL")
    keys = {"kind", "architecture", "last_layer"}
    if kind == "field":
        keys |= {"encoding", "direction"}
        require(model.get("encoding") == FIELD_ENCODING, "Unsupported field encoding")
        require(model.get("direction") is None, "Unsupported field direction")
    require(set(model) == keys, "Model must contain the full canonical supported spec")
    architecture = model["architecture"]
    require(set(architecture) == {"hidden_dims", "dropout"}, "Unsupported architecture")
    widths = architecture["hidden_dims"]
    require(
        isinstance(widths, list)
        and 1 <= len(widths) <= 2
        and all(type(n) is int and 1 <= n <= 64 for n in widths),
        "Unsupported hidden widths",
    )
    require(architecture["dropout"] == 0.0, "Supported study uses zero dropout")
    posterior = model["last_layer"]
    require(
        isinstance(posterior, dict) and set(posterior) == {"prior_precision", "draws", "seed"},
        "A canonical Bayesian last layer is required",
    )
    return model


def switch_model(before, kind):
    validate_model(before)
    require(kind in ("mlp", "field"), "Supported LAr support models: mlp or field with BLL")
    require(before["kind"] != kind, "Model choice must change the family")
    after = {k: copy.deepcopy(before[k]) for k in ("architecture", "last_layer")}
    after["kind"] = kind
    if kind == "field":
        after.update(encoding=copy.deepcopy(FIELD_ENCODING), direction=None)
    return validate_model(after)


def validate_switch(before, after):
    require(after == switch_model(before, after.get("kind")), "Model switch changes fixed settings")


def native_model_check(report, models):
    """Check a switch against its recorded installed schema; no install or model execution."""
    from bootstrap import runtime_python, verify_runtime

    runtime = report["identity"]["sources"]
    cache = Path(runtime["application"]["path"]).parent
    for name in ("framework", "application"):
        spec = runtime[name]
        path = Path(spec["path"])
        require(path.is_dir(), f"Recorded {name} checkout is missing; restore it explicitly")
        if spec.get("mode", "pinned") == "pinned":
            require(path.name == f"{name}-{spec['commit']}", "Recorded checkout path mismatch")
    verify_runtime(runtime, cache)
    python = runtime_python(runtime, cache)
    command = (
        "import json,sys; from pydantic import TypeAdapter; "
        "from schemas.surrogates import ModelSpec; "
        "m=json.load(sys.stdin); "
        "c=[TypeAdapter(ModelSpec).validate_python(x).model_dump(mode='json') for x in m]; "
        "assert c == m, 'Model diff must use full canonical native specs'"
    )
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    try:
        installed = subprocess.check_output(
            ["uv", "pip", "freeze", "--python", str(python)], env=env, timeout=30
        )
        run = Path(report["resolved_training"]["output_directory"]).parent
        require(
            installed == (run / "installed-requirements.txt").read_bytes(),
            "Runtime packages changed since baseline",
        )
        subprocess.run(
            [str(python), "-c", command],
            input=json.dumps(models),
            env=env,
            text=True,
            check=True,
            timeout=30,
            cwd=runtime["framework"]["path"],
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ValueError(
            "Recorded native model validation failed; inspect runtime/schema error"
        ) from error


def model_protocol(model):
    validate_model(model)
    result = copy.deepcopy(model)
    for key in ("kind", "encoding", "direction"):
        result.pop(key, None)
    result["architecture"].pop("hidden_dims", None)
    return result


def preflight_model(run, report):
    """Reject unsupported/mismatched artifacts before any reserved-data preparation."""
    run = Path(run)
    model = validate_model(report["resolved_training"]["model"])
    experiment = json.loads((run / "model/experiment.json").read_text())
    checkpoint = run / "model/checkpoints/best"
    manifest = json.loads((checkpoint / "model.json").read_text())
    require(
        experiment["resolved_config"]["model"] == model == manifest["model"],
        "Selected model identity differs between report, experiment and checkpoint",
    )
    require((checkpoint / "last_layer.npz").is_file(), "Selected model lacks fitted BLL")
    return model
