"""Independent input oracles; run in the pinned application's environment."""

import copy
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthetic import assert_roles, defaults, generate, preflight  # noqa: E402


def test_same_seed_and_role_invariants(tmp_path):
    roots = [tmp_path / name for name in ("a", "b")]
    for root in roots:
        root.mkdir()
    first, second = [generate(root) for root in roots]
    assert first == second
    assert assert_roles(first) == dict(
        files=46, unique_positions=42, nested_lf_hf_positions=4, test_positions_disjoint=True
    )
    for role in defaults()["roles"]:
        if role.endswith("test"):
            continue
        assert (roots[0] / "inputs" / f"{role}.csv").read_bytes() == (
            roots[1] / "inputs" / f"{role}.csv"
        ).read_bytes()
    for row in first:
        if row["reserved"]:
            continue
        with (
            h5py.File(roots[0] / "inputs" / row["file"]) as a,
            h5py.File(roots[1] / "inputs" / row["file"]) as b,
        ):

            def compare(name, obj):
                if isinstance(obj, h5py.Dataset):
                    np.testing.assert_array_equal(obj[()], b[name][()])

            a.visititems(compare)
    broken = copy.deepcopy(first)
    test = next(row for row in broken if row["reserved"])
    test["center_m"] = broken[0]["center_m"]
    with pytest.raises(ValueError, match="Forbidden position overlap"):
        assert_roles(broken)


def test_actual_reader_and_independent_event_counts(tmp_path):
    from legend_optical_map_ml.config import load_optical_config
    from legend_optical_map_ml.reader import read_arrays

    rows = generate(tmp_path)
    inputs = preflight(load_optical_config(tmp_path / "data.yaml"))
    assert len(inputs) == 34
    assert not any(item.role.endswith("test") for item in inputs)
    for row in rows:
        if row["reserved"]:
            continue
        with h5py.File(tmp_path / "inputs" / row["file"], "r") as h:
            actual = read_arrays(h, require_hits=row["role"] != "rate_unlabeled")
            ids = h["vtx/evtid"][:]
            assert len(ids) == row["photons"] == int(h["number_of_simulated_events"][()])
            particle = dict(zip(h["particles/evtid"][:], h["particles/px"][:], strict=True))
            np.testing.assert_array_equal(actual["momenta"][:, 0], [particle[i] for i in ids])
            if row["role"] != "rate_unlabeled":
                hits = h["stp/optical/evtid"][:]
                assert len(set(hits.tolist())) <= len(hits) <= 3 * len(set(hits.tolist()))
                assert set(hits) <= set(ids)
            else:
                assert not actual["labeled"]


@pytest.mark.parametrize("damage", ["missing", "unreadable", "bad_units"])
def test_preflight_fails_before_preparation(tmp_path, damage, monkeypatch):
    import workflow

    monkeypatch.setattr(workflow, "source_identity", lambda _: {"test": "preflight boundary"})

    rows = generate(tmp_path)
    file = tmp_path / "inputs" / rows[0]["file"]
    if damage == "missing":
        file.unlink()
    elif damage == "unreadable":
        file.write_bytes(b"not an HDF5 file")
    else:
        with h5py.File(file, "a") as h:
            h["vtx/xloc"].attrs["units"] = "mm"
    with pytest.raises((ValueError, FileNotFoundError), match=re.escape(file.name)):
        workflow.prepare_and_inspect(tmp_path, rows)
    assert not (tmp_path / "prepared").exists()
    assert not (tmp_path / "event-cache").exists()


@pytest.mark.parametrize("damage", ["near_overlap", "nested_tier", "reserved_flag", "unnested"])
def test_role_policy_rejects_semantic_corruption(tmp_path, damage):
    rows = generate(tmp_path)
    test = next(r for r in rows if r["reserved"])
    hf = next(r for r in rows if r["role"] == "rate_train")
    if damage == "near_overlap":
        test["center_m"] = [v + 0.001 for v in rows[0]["center_m"]]
    elif damage == "nested_tier":
        hf["fidelity"] = "lf"
    elif damage == "reserved_flag":
        test["reserved"] = False
    else:
        hf["center_m"] = [0.5, 0.5, 0.5]
    with pytest.raises(ValueError):
        assert_roles(rows)
