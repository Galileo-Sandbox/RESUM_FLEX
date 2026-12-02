"""Real provider boundary: reserved outcomes must never be opened during preparation."""

import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthetic import generate, research_config  # noqa: E402
from workflow import prepare_and_inspect  # noqa: E402


@pytest.mark.parametrize("research", [False, True])
def test_real_preparation_never_opens_reserved_files(tmp_path, monkeypatch, research):
    import workflow

    rows = generate(tmp_path, research_config() if research else None)
    # Even an alternative file-opening API cannot read absent reserved outcomes.
    shutil.rmtree(tmp_path / "inputs/reserved")
    original = h5py.File
    opened = []

    original_open = Path.open

    def check_path(path):
        resolved = Path(path).resolve()
        assert "reserved" not in resolved.parts, f"Test outcome opened: {resolved}"
        if resolved.suffix == ".lh5":
            opened.append(resolved)

    def guarded_file(path, *args, **kwargs):
        # The real cache first reads file bytes, then opens an in-memory HDF5 buffer.
        if isinstance(path, (str, Path)):
            check_path(path)
        return original(path, *args, **kwargs)

    def guarded_open(path, *args, **kwargs):
        check_path(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(h5py, "File", guarded_file)
    monkeypatch.setattr(Path, "open", guarded_open)
    # Source provenance is owned by the clean public command gate, not this boundary test.
    monkeypatch.setattr(workflow, "source_identity", lambda _: {"test": "actual provider below"})
    report = prepare_and_inspect(tmp_path, rows)
    assert report["prepared_files"] == (55 if research else 34)
    assert report["reserved_test_files"] == 12
    assert report["sampling"]["x_negative"]["photons"] == (12544 if research else 5376)
    assert report["sampling"]["x_positive"]["photons"] == (4384 if research else 416)
    expected = {(tmp_path / "inputs" / r["file"]).resolve() for r in rows if not r["reserved"]}
    assert set(opened) == expected
    from legend_optical_map_ml.provider import OpticalDataset

    provider = OpticalDataset(tmp_path / "prepared")
    fit_files = provider.normalization()["fit_files"]
    assert len(fit_files) == 14
    assert all("evt_train/" in name for name in fit_files)
    for role, fidelity in provider.view.available():
        assert not role.endswith("test")
        batch, _ = provider.load(role, fidelity, labels=role != "rate_unlabeled")
        assert np.isfinite(batch.phi).all()


def test_sampling_uses_coordinates_not_generator_region():
    from workflow import sampling_summary

    rows = [
        dict(center_m=[-0.01, 0, 0], region="sparse", reserved=False, fidelity="lf", photons=7),
        dict(center_m=[0.01, 0, 0], region="dense", reserved=False, fidelity="hf", photons=3),
    ]
    summary = sampling_summary(rows)
    assert summary["x_negative"]["photons"] == 7
    assert summary["x_positive"]["photons"] == 3
