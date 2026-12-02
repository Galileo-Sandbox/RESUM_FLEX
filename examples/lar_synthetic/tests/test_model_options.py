"""Application family boundaries and an independent representation oracle."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_options import (  # noqa: E402
    model_protocol,
    preflight_model,
    switch_model,
    validate_model,
)
from trials import apply_diff  # noqa: E402


@pytest.fixture
def mlp():
    return {
        "kind": "mlp",
        "architecture": {"hidden_dims": [16, 16], "dropout": 0.0},
        "last_layer": {"prior_precision": 1.0, "draws": 1024, "seed": 0},
    }


def test_canonical_switch_and_historical_hp_diff(mlp):
    field = switch_model(mlp, "field")
    assert field["encoding"] == {
        "kind": "fourier",
        "columns": "theta",
        "n_frequencies": 4,
        "max_frequency": 2.0,
    }
    assert field["direction"] is None
    assert switch_model(field, "mlp") == mlp
    assert model_protocol(field) == model_protocol(mlp)
    config = {"model": mlp, "training": {"seed": 0}}
    assert apply_diff(config, {"model": {"before": mlp, "after": field}})["model"] == field
    assert apply_diff(config, {"training.seed": {"before": 0, "after": 1}}) == {
        "model": mlp,
        "training": {"seed": 1},
    }
    assert config["training"]["seed"] == 0
    with pytest.raises(ValueError, match="both"):
        apply_diff(
            config,
            {
                "model": {"before": mlp, "after": field},
                "model.architecture.hidden_dims": {"before": [16, 16], "after": [8]},
            },
        )
    with pytest.raises(ValueError, match="change"):
        switch_model(field, "field")


@pytest.mark.parametrize(
    "mutation", ["partial", "frequency", "columns", "direction", "width", "dropout", "bll", "kind"]
)
def test_model_switch_cannot_change_protocol(mlp, mutation):
    after = switch_model(mlp, "field")
    if mutation == "partial":
        del after["direction"]
    elif mutation == "frequency":
        after["encoding"]["n_frequencies"] = 8
    elif mutation == "columns":
        after["encoding"]["columns"] = [0, 1, 2]
    elif mutation == "direction":
        after["direction"] = {"phi_columns": [3, 4, 5]}
    elif mutation == "width":
        after["architecture"]["hidden_dims"] = [8]
    elif mutation == "dropout":
        after["architecture"]["dropout"] = 0.1
    elif mutation == "bll":
        after["last_layer"]["draws"] = 2048
    else:
        after["kind"] = "binomial"
    with pytest.raises(ValueError):
        apply_diff({"model": mlp}, {"model": {"before": mlp, "after": after}})


def test_native_field_representation_is_not_raw_mlp(mlp):
    import torch
    from pydantic import TypeAdapter

    from core.surrogates.models import build_surrogate
    from schemas.surrogates import ModelSpec

    field = switch_model(mlp, "field")
    for spec in (mlp, field):
        assert TypeAdapter(ModelSpec).validate_python(spec).model_dump(mode="json") == spec
    model = build_surrogate(field, 3, 6)
    raw = build_surrogate(mlp, 3, 6)
    assert type(model.module).__name__ == "BernoulliField"
    assert model.module.decoder.net[0].in_features == 33
    assert raw.module.decoder.net[0].in_features == 9
    assert model.output_layer() is model.module.decoder.net[-1]
    np.testing.assert_array_equal(model.module.fourier.frequencies.numpy(), [0.25, 0.5, 1, 2])
    x = torch.tensor([[0.0, 0.25, 0.5]])
    encoded = model.module.fourier(x).numpy()
    np.testing.assert_array_equal(encoded[:, :3], x.numpy())
    expected = np.concatenate(
        [
            x.numpy(),
            np.concatenate(
                [
                    np.sin(2 * np.pi * x.numpy()[..., None] * [0.25, 0.5, 1, 2]),
                    np.cos(2 * np.pi * x.numpy()[..., None] * [0.25, 0.5, 1, 2]),
                ],
                axis=-1,
            ).reshape(1, -1),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(encoded, expected, atol=2e-7)


def test_preflight_checks_existing_artifacts_without_reserved_reads(tmp_path, mlp, monkeypatch):
    checkpoint = tmp_path / "model/checkpoints/best"
    checkpoint.mkdir(parents=True)
    experiment = tmp_path / "model/experiment.json"
    experiment.write_text(json.dumps({"resolved_config": {"model": mlp}}))
    (checkpoint / "model.json").write_text(json.dumps({"model": mlp}))
    (checkpoint / "last_layer.npz").touch()
    report = {"resolved_training": {"model": mlp}}
    original = Path.open

    def guard(path, *args, **kwargs):
        assert "reserved" not in path.parts
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    assert preflight_model(tmp_path, report) == mlp
    changed = copy.deepcopy(mlp)
    changed["kind"] = "transformer"
    with pytest.raises(ValueError, match="Supported"):
        validate_model(changed)
    experiment.write_text(json.dumps({"resolved_config": {"model": changed}}))
    with pytest.raises(ValueError, match="identity"):
        preflight_model(tmp_path, report)
    experiment.write_text(json.dumps({"resolved_config": {"model": mlp}}))
    (checkpoint / "last_layer.npz").unlink()
    with pytest.raises(ValueError, match="fitted BLL"):
        preflight_model(tmp_path, report)


def test_worker_rejects_unsupported_family_before_test_preparation(tmp_path, monkeypatch, mlp):
    import final_evaluation
    import finalization

    run = tmp_path / "run"
    run.mkdir()
    (run / "training-report.json").write_text("recorded")
    selection = {
        "run": str(run),
        "report_sha256": finalization.sha(run / "training-report.json"),
        "checkpoint_sha256": {"present": "verified separately"},
        "test_protocol": {},
    }
    (tmp_path / "selection.json").write_text(json.dumps(selection))
    (tmp_path / "selection.sha256").write_text(finalization.sha(tmp_path / "selection.json"))
    unsupported = {**mlp, "kind": "transformer"}
    monkeypatch.setattr(
        finalization,
        "load_run",
        lambda _: {
            "prepared_source": str(tmp_path),
            "resolved_training": {"model": unsupported},
            "identity": {"sources": {"example": {"files_sha256": {"a": "b"}}}},
        },
    )
    monkeypatch.setattr(finalization, "verify", lambda *args: None)
    monkeypatch.setattr(finalization, "test_protocol", lambda _: {})
    monkeypatch.setattr(
        final_evaluation, "prepare_optical_data", lambda *a: pytest.fail("unblinding")
    )
    monkeypatch.setattr(final_evaluation, "write_csv", lambda *a: pytest.fail("test manifest"))
    with pytest.raises(ValueError, match="Supported LAr"):
        final_evaluation.main(tmp_path)
    assert not (tmp_path / "finalization").exists()


def test_native_check_refuses_missing_cache_without_fetch(tmp_path, monkeypatch, mlp):
    import bootstrap
    from model_options import native_model_check

    runtime = {
        "application": {"path": str(tmp_path / "application-pin"), "commit": "pin"},
        "framework": {"path": str(tmp_path / "missing"), "mode": "integrated"},
    }
    monkeypatch.setattr(bootstrap, "verify_runtime", lambda *a: pytest.fail("must not fetch"))
    with pytest.raises(ValueError, match="missing"):
        native_model_check({"identity": {"sources": runtime}}, [mlp])


def test_model_switch_isolates_family_from_training_knobs(mlp):
    with pytest.raises(ValueError, match="not both"):
        apply_diff(
            {"model": mlp, "training": {"seed": 0}},
            {
                "model": {"before": mlp, "after": switch_model(mlp, "field")},
                "training.seed": {"before": 0, "after": 1},
            },
        )
