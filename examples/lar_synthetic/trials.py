"""Save and validate a bounded LAr follow-up proposal; never train on proposal creation."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from studies import compatibility, load_run, read, require, sha

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = {
    "model",
    "training.seed",
    "training.n_steps",
    "training.learning_rate",
    "model.architecture.hidden_dims",
}


def value_at(config, key):
    for part in key.split("."):
        config = config[part]
    return config


def apply_diff(config, diff):
    result = copy.deepcopy(config)
    require(bool(diff) and set(diff) <= ALLOWED, "Allowed changes: " + ", ".join(sorted(ALLOWED)))
    require(
        not ("model" in diff and len(diff) != 1),
        "Choose model or hyperparameters in one proposal, not both",
    )
    for key, item in diff.items():
        require(set(item) == {"before", "after"}, "Diff requires before and after")
        require(value_at(config, key) == item["before"], f"Baseline value changed: {key}")
        require(item["before"] != item["after"], f"No change requested: {key}")
        v = item["after"]
        if key == "model":
            from model_options import validate_switch

            validate_switch(item["before"], v)
            ok = True
        elif key == "training.seed":
            ok = type(v) is int and 0 <= v < 2**31
        elif key == "training.n_steps":
            ok = type(v) is int and 10 <= v <= 300 and v % config["training"]["eval_every"] == 0
        elif key == "training.learning_rate":
            ok = type(v) in (float, int) and 0.0001 <= v <= 0.01
        else:
            ok = (
                isinstance(v, list)
                and 1 <= len(v) <= 2
                and all(type(n) is int and 1 <= n <= 64 for n in v)
            )
        require(ok, f"Out-of-budget or invalid override: {key}={v}")
        parent = result
        parts = key.split(".")
        for part in parts[:-1]:
            parent = parent[part]
        parent[parts[-1]] = v
    return result


def baseline(run):
    report = load_run(run)
    require(
        not report.get("proposal"),
        "Choose a baseline, not a trial; automatic tuning chains are unsupported",
    )
    require(report.get("profile") == "research", "Use an explicit research baseline")
    compatibility(run, report)
    return report


def propose(run, changes, rationale, field, output):
    run = Path(run).resolve()
    r = baseline(run)
    require(
        not (Path(r["prepared_source"]) / "selection.json").exists(),
        "Study selection is frozen; document a new study before further exploration",
    )
    require(bool(rationale.strip()), "Explain the development evidence and question")
    require(
        field.startswith("diagnostics.") or field.startswith("verification."),
        "Cite a saved validation diagnostic field",
    )
    evidence_value = value_at(r, field)
    diff = {
        key: {"before": value_at(r["resolved_training"], key), "after": value}
        for key, value in changes.items()
    }
    apply_diff(r["resolved_training"], diff)
    if "model" in diff:
        from model_options import native_model_check

        native_model_check(r, [diff["model"]["before"], diff["model"]["after"]])
    proposal = {
        "application": "lar-synthetic",
        "baseline": str(run),
        "baseline_sha256": sha(run / "training-report.json"),
        "rationale": rationale,
        "evidence": {
            "path": str(run / "training-report.json"),
            "sha256": sha(run / "training-report.json"),
            "field": field,
            "value": evidence_value,
        },
        "config_diff": diff,
        "validation_use": (
            "Exploratory: validation guided this proposal; child validation is not "
            "independent confirmation"
        ),
        "execution": (
            "Not executed. Requires explicit request; fresh output and fixed data/scoring protocol."
        ),
    }
    output = Path(output).resolve()
    require(
        not output.is_relative_to(run)
        and not output.is_relative_to(Path(r["prepared_source"]).resolve()),
        "Proposal must be outside baseline and preparation",
    )
    require(
        not output.is_relative_to(ROOT / "outputs/lar-training")
        and not output.is_relative_to(ROOT / "outputs/lar"),
        "Use outputs/proposals, outside run directories",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(proposal, stream, indent=2, allow_nan=False)
    return proposal


def validate_proposal(path, *, check_source=True, content=None):
    path = Path(path).resolve()
    p = read(path) if content is None else json.loads(content)
    require(p.get("application") == "lar-synthetic", "Wrong proposal application")
    run = Path(p["baseline"]).resolve()
    r = baseline(run)
    require(
        sha(run / "training-report.json") == p["baseline_sha256"],
        "Baseline report changed since proposal",
    )
    e = p["evidence"]
    require(
        e["path"] == str(run / "training-report.json") and e["sha256"] == p["baseline_sha256"],
        "Evidence must cite this baseline report and hash",
    )
    require(
        e["field"].startswith("diagnostics.") or e["field"].startswith("verification."),
        "Evidence must be development diagnostics",
    )
    require(
        value_at(r, e["field"]) == e["value"] and bool(p["rationale"].strip()),
        "Evidence or rationale invalid",
    )
    apply_diff(r["resolved_training"], p["config_diff"])
    if check_source and "model" in p["config_diff"]:
        from model_options import native_model_check

        item = p["config_diff"]["model"]
        native_model_check(r, [item["before"], item["after"]])
    if check_source:
        require(
            not (Path(r["prepared_source"]) / "selection.json").exists(),
            "Study selection is frozen; further trial execution is closed",
        )
        for name, expected in r["identity"]["sources"]["example"]["files_sha256"].items():
            require((ROOT / name).resolve().is_relative_to(ROOT), "Invalid source path")
            require(sha(ROOT / name) == expected, f"Implementation changed since baseline: {name}")
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument(
        "--change",
        action="append",
        default=[],
        help="Dotted path=JSON value, e.g. training.seed=1",
    )
    parser.add_argument("--model", choices=("mlp", "field"), help="Choose a native support model")
    parser.add_argument("--rationale", required=True)
    parser.add_argument(
        "--field",
        required=True,
        metavar="EVIDENCE_PATH",
        help="Dotted baseline-report validation evidence path",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        changes = {}
        for item in args.change:
            key, separator, value = item.partition("=")
            require(separator and key not in changes, "Use unique key=JSON-value changes")
            changes[key] = json.loads(value)
        if args.model:
            from model_options import switch_model

            require("model" not in changes, "Do not combine --model with a model object override")
            changes["model"] = switch_model(
                baseline(args.baseline)["resolved_training"]["model"], args.model
            )
        result = propose(args.baseline, changes, args.rationale, args.field, args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Proposal rejected: {error}\n")


if __name__ == "__main__":
    main()
