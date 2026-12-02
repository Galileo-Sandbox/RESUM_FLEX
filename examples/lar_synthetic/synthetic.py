"""Seeded optical inputs and metadata-only role checks for the bundled example."""

from __future__ import annotations

import csv
import hashlib
import json
import tomllib
from pathlib import Path

import h5py
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
TEST_ROLES = {"evt_test", "rate_test"}


def defaults() -> dict:
    return tomllib.loads((HERE / "config.toml").read_text())


def research_config() -> dict:
    config = defaults()
    profile = tomllib.loads((HERE / "research.toml").read_text())
    config["seed"] = profile["seed"]
    config["roles"]["rate_validation"].update(profile["validation"])
    return config


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_lh5(path: Path, center: list[float], n: int, rng, volume: dict, *, labeled: bool):
    """One photon per event; repeated detections must collapse to one binary outcome."""
    ids = rng.permutation(n).astype(np.int32)
    positions = np.asarray(center) + rng.uniform(
        -volume["voxel_half_width"], volume["voxel_half_width"], size=(n, 3)
    )
    directions = rng.normal(size=(n, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    momenta = directions * volume["momentum_mev"]
    order = rng.permutation(n)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        h["number_of_simulated_events"] = n

        def ds(key, values, units=None):
            data = h.create_dataset(key, data=values, track_times=False)
            if units:
                data.attrs["units"] = units

        ds("vtx/evtid", ids)
        ds("vtx/n_part", np.ones(n, dtype=np.int32))
        ds("vtx/time", np.zeros(n), "ns")
        ds("particles/evtid", ids[order])
        for axis, index in zip("xyz", range(3), strict=True):
            ds(f"vtx/{axis}loc", positions[:, index], "m")
            ds(f"particles/p{axis}", momenta[order, index], "MeV")
        if labeled:
            probability = volume["hit_probability_floor"] + volume["hit_probability_amplitude"] * (
                positions[:, 1] / (2 * volume["y_extent"]) + 0.5
            )
            hit_ids = ids[rng.random(n) < probability]
            # Variable multiplicity: record count is not the number of detected photons.
            repeated = np.repeat(hit_ids, rng.integers(1, 4, size=len(hit_ids)))
            ds("stp/optical/evtid", repeated)
            ds("stp/optical/det_uid", rng.integers(10, 12, size=len(repeated), dtype=np.int32))
            ds("stp/optical/time", np.full(len(repeated), 1.0), "ns")
            ds("stp/optical/wavelength", np.full(len(repeated), volume["wavelength_nm"]), "nm")


def assert_roles(rows: list[dict], half_width: float = 0.002) -> dict:
    """Check identities/positions from metadata alone, including reserved tests."""
    files = [row["file"] for row in rows]
    if len(files) != len(set(files)):
        raise ValueError("A file occurs in more than one role")
    positions: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["reserved"] != (row["role"] in TEST_ROLES):
            raise ValueError("Test roles must be reserved")
        positions.setdefault(tuple(row["center_m"]), []).append(row)
    nested = 0
    for entries in positions.values():
        roles = {r["role"] for r in entries}
        if len(entries) > 1:
            if len(entries) != 2 or roles != {"rate_train", "rate_unlabeled"}:
                raise ValueError(f"Forbidden position overlap: {roles}")
            tiers = {r["role"]: r["fidelity"] for r in entries}
            if tiers != {"rate_train": "hf", "rate_unlabeled": "lf"}:
                raise ValueError("Nested positions require distinct LF/HF files")
            nested += 1
    centers = list(positions)
    for i, a in enumerate(centers):
        for b in centers[i + 1 :]:
            if np.max(np.abs(np.asarray(a) - b)) < 2 * half_width:
                raise ValueError("Forbidden overlapping voxel volumes")
    hf = sum(r["role"] == "rate_train" for r in rows)
    if nested != hf:
        raise ValueError("Every rate_train position must be nested in rate_unlabeled")
    return {
        "files": len(rows),
        "unique_positions": len(positions),
        "nested_lf_hf_positions": nested,
        "test_positions_disjoint": True,
    }


def generate(output: Path, config: dict | None = None) -> list[dict]:
    using_defaults = config is None
    if using_defaults:
        request = output / "request.json"
        research = request.exists() and json.loads(request.read_text()).get("profile") == "research"
        config = research_config() if research else defaults()
    volume = config["volume"]
    root = output / "inputs"
    root.mkdir(exist_ok=False)
    rows = []
    positions_by_role = {}
    for role, spec in config["roles"].items():
        role_seed = int.from_bytes(hashlib.sha256(role.encode()).digest()[:4], "little")
        rng = np.random.default_rng(np.random.SeedSequence([config["seed"], role_seed]))
        centers = []
        for region in ("dense", "sparse"):
            if "nested_from" in spec:
                if spec["nested_from"] not in positions_by_role:
                    raise ValueError("Declare the LF source role before its nested HF role")
                selected = [
                    (c, r) for c, r in positions_by_role[spec["nested_from"]] if r == region
                ]
                if len(selected) < spec[region]:
                    raise ValueError("Not enough LF positions for the requested nested HF count")
                centers.extend(selected[: spec[region]])
            else:
                sign = -1 if region == "dense" else 1
                for _ in range(spec[region]):
                    occupied = [r["center_m"] for r in rows] + [c for c, _ in centers]
                    for _attempt in range(10000):
                        c = np.round(
                            [
                                sign * rng.uniform(0.01, volume["x_extent"] - 0.005),
                                rng.uniform(
                                    -volume["y_extent"] + 0.005, volume["y_extent"] - 0.005
                                ),
                                rng.uniform(
                                    -volume["z_extent"] + 0.005, volume["z_extent"] - 0.005
                                ),
                            ],
                            6,
                        )
                        if all(
                            np.max(np.abs(c - other)) >= 2 * volume["voxel_half_width"]
                            for other in occupied
                        ):
                            centers.append((c.tolist(), region))
                            break
                    else:
                        raise ValueError("Cannot place disjoint voxels in the configured volume")
        positions_by_role[role] = centers
        reserved = spec.get("reserved", False)
        manifest_rows = []
        for index, (center, region) in enumerate(centers):
            n = spec.get("photons", volume[f"{spec['fidelity']}_photons"])
            if region == "sparse" and "photons" not in spec:
                n //= volume["sparse_photon_divisor"]
            x, y, z = center
            name = f"run{index:04}_x{x:+.6f}_y{y:+.6f}_z{z:+.6f}.stp.lh5"
            relative = Path("reserved" if reserved else "development") / role / name
            write_lh5(root / relative, center, n, rng, volume, labeled=role != "rate_unlabeled")
            row = dict(
                file=relative.as_posix(),
                role=role,
                fidelity=spec["fidelity"],
                center_m=center,
                region=region,
                photons=n,
                reserved=reserved,
            )
            rows.append(row)
            manifest_rows.append(
                dict(
                    stp_file=(
                        relative.relative_to("reserved") if reserved else relative
                    ).as_posix(),
                    tier=spec["fidelity"],
                    **{f"{a}_mm": round(c * 1000, 3) for a, c in zip("xyz", center, strict=True)},
                )
            )
        manifest = root / "reserved" / f"{role}.csv" if reserved else root / f"{role}.csv"
        with manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["stp_file", "tier", "x_mm", "y_mm", "z_mm"])
            writer.writeheader()
            writer.writerows(manifest_rows)
    policy = assert_roles(rows, volume["voxel_half_width"])
    write_json(output / "input-index.json", rows)
    write_json(output / "role-audit.json", policy)
    data = {
        **config["preparation"],
        "source": {
            "manifests": [
                {"path": f"inputs/{role}.csv", "role": role}
                for role in config["roles"]
                if role not in TEST_ROLES
            ],
            "exclude_files": [],
        },
        "output_directory": "prepared",
        "cache_directory": "event-cache",
        "split": {"seed": config["seed"], "manifest": "split.json"},
    }
    (output / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    if using_defaults:
        (output / "example-config.toml").write_bytes((HERE / "config.toml").read_bytes())
    write_json(output / "generation-config.json", config)
    return rows


def preflight(config) -> list:
    """Open/validate every required development input before creating a provider cache."""
    from legend_optical_map_ml.reader import list_source_files, read_arrays

    inputs = list_source_files(config.source)
    for item in inputs:
        if item.role in TEST_ROLES or item.role is None:
            raise ValueError("This demo accepts explicit development roles only")
        try:
            with h5py.File(item.path, "r") as handle:
                read_arrays(handle, require_hits=item.role != "rate_unlabeled")
        except (OSError, KeyError, ValueError) as error:
            raise ValueError(
                f"Required optical input is unreadable or invalid: {item.path}: {error}"
            ) from error
    return inputs


def development_hashes(output: Path, rows: list[dict]) -> dict:
    # Reserved outcomes are never reopened, even for content hashing.
    return {
        row["file"]: hashlib.sha256((output / "inputs" / row["file"]).read_bytes()).hexdigest()
        for row in rows
        if not row["reserved"]
    }
