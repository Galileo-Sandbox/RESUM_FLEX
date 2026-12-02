"""Execute one reproducible real-data pilot stage; invoked by bootstrap.py."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from legend_optical_map_ml.config import load_optical_config
from legend_optical_map_ml.split import _manifest_assignments

root = Path(sys.argv[1]).resolve()
app = Path(sys.argv[2]).resolve()
cfgpath = app / "configs/voxel_sets_x-800-600_y+50+250_z+400+600_5mm/data.yaml"
config = load_optical_config(cfgpath)
rows = []
runs = []
for i, m in enumerate(config.source.manifests):
    for r in csv.DictReader((root / "manifests" / m.path.name).open()):
        relative = Path(r["stp_file"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Expected a relative raw-file path within the configured volume")
        r["_source"] = i
        r["_file"] = str(m.path.parent / r["stp_file"])
        rows.append(r)
        runs.append(
            SimpleNamespace(
                file=r["_file"],
                nominal_center=np.array([float(r[a + "_mm"]) / 1000 for a in "xyz"]),
                source=i,
                role=m.role,
            )
        )
assign = _manifest_assignments(runs, config)
reserved = {tuple(r.nominal_center) for r in runs if assign[r.file] == "rate_test"}
selection = []
for role, n in [
    ("evt_train", 64),
    ("evt_validation", 16),
    ("rate_unlabeled", 8),
    ("rate_validation", 32),
]:
    candidates = [
        r
        for r in rows
        if assign[r["_file"]] == role
        and tuple(float(r[a + "_mm"]) / 1000 for a in "xyz") not in reserved
    ]
    candidates = sorted(candidates, key=lambda r: r["_file"])
    if len(candidates) < n:
        raise ValueError(f"{role}: requires {n} development voxels, found {len(candidates)}")
    rng = np.random.default_rng(20261202)
    chosen = [candidates[i] for i in sorted(rng.choice(len(candidates), n, replace=False))]
    fields = [k for k in chosen[0] if not k.startswith("_")]
    with (root / (role + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in chosen:
            selection.append(
                {
                    "source": r["_file"],
                    "local": str(Path(sys.argv[3]).resolve() / "raw" / r["stp_file"]),
                    "role": role,
                    "voxel_id": r["voxel_id"],
                    "n_primaries": int(r["n_primaries"]),
                }
            )
            row = {k: r[k] for k in fields}
            row["stp_file"] = str(Path(sys.argv[3]).resolve() / "raw" / r["stp_file"])
            w.writerow(row)
(root / "selection.json").write_text(
    json.dumps(
        {
            "selection_seed": 20261202,
            "original_split_seed": 42,
            "reserved_positions_excluded": len(reserved),
            "original_role_counts": {
                role: list(assign.values()).count(role) for role in sorted(set(assign.values()))
            },
            "selected_reserved_overlap": 0,
            "rows": selection,
        },
        indent=2,
    )
)
(root / "files.txt").write_text("\n".join(r["source"] for r in selection) + "\n")
data = yaml.safe_load(cfgpath.read_text())
data["source"]["manifests"] = [
    {"path": str(root / (r + ".csv")), "role": r}
    for r in ("evt_train", "evt_validation", "rate_unlabeled", "rate_validation")
]
data["output_directory"] = str(root / "prepared")
data["cache_directory"] = str(Path(sys.argv[3]).resolve() / "event-cache")
data["split"]["manifest"] = str(root / "prepared/splits/voxel_split.json")
data.pop("views", None)
(root / "data.yaml").write_text(yaml.safe_dump(data))
print({r: sum(x["role"] == r for x in selection) for r in set(x["role"] for x in selection)})
