"""Resolve checkout study defaults and select saved results without executing them."""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve_preset(name: str | None = None, *, root: Path = ROOT) -> dict:
    with (root / "study-presets.toml").open("rb") as stream:
        config = tomllib.load(stream)
    name = config["default"] if name is None else name
    if name not in config["presets"]:
        raise ValueError(
            f"Unknown study preset {name!r}; available: {', '.join(config['presets'])}"
        )
    return {"name": name, **config["presets"][name]}


def is_completed(
    path: Path, *, completion_record: str | None = None, completion_fields: dict | None = None
) -> bool:
    """A successful filename alone cannot establish a fully executed notebook."""
    try:
        if completion_record is not None:
            record = json.loads((path.parent / completion_record).read_text())
            if record.get("status") != "complete" or any(
                record.get(k) != v for k, v in (completion_fields or {}).items()
            ):
                return False
        notebook = json.loads(path.read_text())
        cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        return bool(cells) and all(
            cell.get("execution_count") is not None
            and not any(out.get("output_type") == "error" for out in cell.get("outputs", []))
            for cell in cells
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def select_result(
    artifact: Path | None = None, *, preset: str | None = None, root: Path = ROOT
) -> Path:
    if artifact is not None:
        # Explicit evidence (including failed/partial runs) is authoritative.
        path = artifact.resolve()
        if not path.is_file():
            raise ValueError(f"Artifact is not a file: {path}")
        return path
    config = resolve_preset(preset, root=root)
    if "completed_notebook" not in config:
        raise ValueError(
            f"Preset {config['name']!r} does not use notebook-based latest selection; "
            f"follow {config.get('skill', 'its application workflow')} with an explicit run path"
        )
    candidates = [
        path
        for path in (root / config["output_root"]).glob(f"*/{config['completed_notebook']}")
        if is_completed(
            path,
            completion_record=config.get("completion_record"),
            completion_fields=config.get("completion_fields"),
        )
    ]
    if not candidates:
        raise ValueError("No completed study result found; supply an explicit artifact path")
    times = {path: path.stat().st_mtime_ns for path in candidates}
    latest = [path for path, time in times.items() if time == max(times.values())]
    if len(latest) != 1:
        raise ValueError(
            "Ambiguous latest result (equal completion mtimes); supply an artifact path"
        )
    return latest[0].resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("resolve", "latest"))
    parser.add_argument("--preset")
    parser.add_argument(
        "--artifact", type=Path, help="Explicit file takes precedence over defaults"
    )
    args = parser.parse_args()
    try:
        if args.action == "resolve":
            if args.artifact is not None:
                parser.error("--artifact applies only to latest")
            print(json.dumps(resolve_preset(args.preset), indent=2))
        else:
            print(select_result(args.artifact, preset=args.preset))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
