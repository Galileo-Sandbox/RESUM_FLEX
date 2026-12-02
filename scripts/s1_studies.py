"""Inspect, compare and propose S1 sampling-seed repeats using saved JSON evidence."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def load(run):
    run = Path(run).resolve()
    r = read(run / "study-result.json")
    if sha(run / "minimal_example.executed.ipynb") != r["notebook_sha256"]:
        raise ValueError("Saved notebook changed")
    cfg = Path(r["config_path"])
    if not cfg.is_absolute():
        cfg = ROOT / cfg
    if sha(cfg) != r["config_sha256"]:
        raise ValueError("Recorded configuration changed or missing")
    if r.get("proposal"):
        path = run / "proposal.json"
        if sha(path) != r["proposal_sha256"] or read(path) != r["proposal"]:
            raise ValueError("Saved proposal copy changed")
        p = r["proposal"]
        parent_path = Path(p["baseline"]).resolve()
        if parent_path == run or read(parent_path / "study-result.json").get("proposal"):
            raise ValueError("Trial lineage must name a baseline, without cycles or chains")
        if set(p["config_diff"]) != {"training.seed"}:
            raise ValueError("Saved proposal has unsupported settings")
        if sha(Path(p["baseline"]) / "study-result.json") != p["baseline_sha256"]:
            raise ValueError("Saved baseline lineage changed")
        parent = load(parent_path)
        expected = copy.deepcopy(parent["config"])
        expected["training"]["seed"] = p["config_diff"]["training.seed"]["after"]
        if r["config"] != expected:
            raise ValueError("Trial configuration differs from saved proposal")
    return r


def diagnose(run):
    r = load(run)
    return {
        k: r[k]
        for k in ("grid_mae", "comparison_protocol", "rng", "initial_posterior", "ivr_trace")
    }


def compare(a, b):
    left, right = load(a), load(b)
    ca, cb = copy.deepcopy(left["config"]), copy.deepcopy(right["config"])
    for c in (ca, cb):
        c["training"].pop("seed")
    keys = ("comparison_protocol", "grid_axes", "packages")
    if (
        ca != cb
        or any(left[k] != right[k] for k in keys)
        or left["source"]["files_sha256"] != right["source"]["files_sha256"]
    ):
        raise ValueError("Incompatible S1 configuration, evaluation grid, runtime or source")
    return {
        "compatible": True,
        "grid_mae_left": left["grid_mae"],
        "grid_mae_right": right["grid_mae"],
        "difference_right_minus_left": right["grid_mae"] - left["grid_mae"],
        "winner": None,
        "interpretation": (
            "Exploratory synthetic analytical grid; one seed pair cannot establish "
            "generalization. IVR design-point acquisition is distinct from this "
            "model-training follow-up."
        ),
    }


def propose(run, seed, rationale, output):
    r = load(run)
    if r.get("proposal"):
        raise ValueError("Choose a baseline; chained trial campaigns are not supported")
    if type(seed) is not int or not 0 <= seed < 2**31 or seed == r["config"]["training"]["seed"]:
        raise ValueError("Choose a different integer sampling seed in 0..2^31-1")
    if not rationale.strip():
        raise ValueError("A development-evidence rationale is required")
    path = Path(run).resolve() / "study-result.json"
    p = {
        "application": "s1",
        "baseline": str(path.parent),
        "baseline_sha256": sha(path),
        "evidence": {
            "path": str(path),
            "sha256": sha(path),
            "field": "grid_mae",
            "value": r["grid_mae"],
        },
        "rationale": rationale,
        "config_diff": {
            "training.seed": {"before": r["config"]["training"]["seed"], "after": seed}
        },
        "interpretation": (
            "CNP training sampling seed only; initialization and evaluation seeds "
            "fixed. Analytical grid used to guide this trial."
        ),
    }
    output = Path(output).resolve()
    if output.is_relative_to(path.parent) or (ROOT / "outputs/s1") in output.parents:
        raise ValueError("Save proposals outside runs, for example outputs/proposals")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(p, f, indent=2, allow_nan=False)
    return p


def validate_proposal(path, *, content=None):
    p = read(path) if content is None else json.loads(content)
    r = load(p["baseline"])
    if (
        p.get("application") != "s1"
        or r.get("proposal")
        or sha(Path(p["baseline"]) / "study-result.json") != p["baseline_sha256"]
    ):
        raise ValueError("Invalid or changed baseline lineage")
    e = p["evidence"]
    if (
        e["path"] != str(Path(p["baseline"]).resolve() / "study-result.json")
        or e["field"] != "grid_mae"
        or e["sha256"] != p["baseline_sha256"]
        or e["value"] != r["grid_mae"]
    ):
        raise ValueError("Proposal evidence changed")
    if set(p["config_diff"]) != {"training.seed"} or not p["rationale"].strip():
        raise ValueError("S1 supports a sampling-seed repeat only")
    d = p["config_diff"]["training.seed"]
    if (
        d["before"] != r["config"]["training"]["seed"]
        or type(d["after"]) is not int
        or not 0 <= d["after"] < 2**31
        or d["after"] == d["before"]
    ):
        raise ValueError("Invalid seed diff")
    for name, expected in r["source"]["files_sha256"].items():
        if not (ROOT / name).resolve().is_relative_to(ROOT) or sha(ROOT / name) != expected:
            raise ValueError(f"Implementation changed since baseline: {name}")
    return p


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("diagnose", "compare", "propose"):
        cmd = sub.add_parser(name)
        cmd.add_argument("run", type=Path)
        if name == "compare":
            cmd.add_argument("other", type=Path)
        if name == "propose":
            cmd.add_argument("--seed", type=int, required=True)
            cmd.add_argument("--rationale", required=True)
            cmd.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.action == "diagnose":
            result = diagnose(args.run)
        elif args.action == "compare":
            result = compare(args.run, args.other)
        else:
            result = propose(args.run, args.seed, args.rationale, args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        p.exit(2, f"S1 evidence unavailable: {error}\n")


if __name__ == "__main__":
    main()
