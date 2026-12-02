"""Export verified saved study evidence to a new readable report; never run a model."""

from __future__ import annotations

import argparse
import base64
import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def export_s1(run, output):
    from s1_studies import load

    r = load(run)
    notebook = json.loads((run / "minimal_example.executed.ipynb").read_text())
    images = [
        o["data"]["image/png"]
        for c in notebook["cells"]
        for o in c.get("outputs", [])
        if "image/png" in o.get("data", {})
    ]
    output.mkdir(parents=True, exist_ok=False)
    pictures = []
    for i, encoded in enumerate(images, 1):
        encoded = "".join(encoded) if isinstance(encoded, list) else encoded
        name = f"figure-{i}.png"
        (output / name).write_bytes(base64.b64decode(encoded))
        pictures.append(
            f'<img alt="Actual S1 notebook figure {i}" src="data:image/png;base64,{encoded}">'
        )
    for name in ("study-result.json", "config.yaml", "minimal_example.executed.ipynb"):
        shutil.copy2(run / name, output / name)
    text = (
        "S1 synthetic study: CNP reconstruction, multi-fidelity GP and IVR. "
        "Analytical-grid error is exploratory; this is not a final detector test. "
        "No LAr application, retraining or new measurements are used by this export."
    )
    body = json.dumps(r, indent=2)
    (output / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>S1 study report</title>'
        "<style>body{font:17px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px;"
        "color:#302c47;background:#fcfaf6}img{max-width:100%}pre{white-space:pre-wrap;"
        "overflow-wrap:anywhere;background:white;padding:20px}</style><h1>S1 study report</h1><p>"
        + text
        + "</p>"
        + "".join(pictures)
        + "<h2>Recorded config, sources and results</h2><pre>"
        + html.escape(body)
        + "</pre>"
    )
    (output / "report.md").write_text(
        "# S1 study report\n\n"
        + text
        + "\n\n"
        + "\n\n".join(
            f"![Actual notebook figure {i}](figure-{i}.png)" for i in range(1, len(images) + 1)
        )
        + "\n\n```json\n"
        + body
        + "\n```\n"
    )
    return output / "report.html"


def export_lar(run, output):
    sys.path.insert(0, str(ROOT / "examples/lar_synthetic"))
    from lifecycle import read, sha, verify
    from studies import load_run, require

    r = load_run(run)
    final = Path(r["prepared_source"]) / "finalization"
    state = read(final / "attempt.json")
    require(
        state["status"] == "complete" and state["run"] == str(run),
        "Only this selected model's completed final evidence can be exported",
    )
    require(
        state["selection_sha256"] == sha(final.parent / "selection.json"),
        "Export selection record changed",
    )
    verify(final, state["artifacts"])
    output.mkdir(parents=True, exist_ok=False)
    for name in state["artifacts"]:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(final / name, target)
    shutil.copy2(final / "attempt.json", output / "attempt.json")
    return output / "report.html"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("application", choices=("s1", "lar"))
    p.add_argument("run", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    try:
        print(
            (export_s1 if args.application == "s1" else export_lar)(
                args.run.resolve(), args.output_dir.resolve()
            )
        )
    except (OSError, ValueError, KeyError) as error:
        p.exit(2, f"Export stopped: {error}\n")


if __name__ == "__main__":
    main()
