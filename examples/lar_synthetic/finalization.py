"""Freeze a development choice, then explicitly consume its final test attempt."""

from __future__ import annotations

import argparse
import os
import subprocess
import tomllib
from pathlib import Path

from lifecycle import atomic_json, inherited_fds, lock, read, sha, verify
from studies import load_run, require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def test_protocol(source):
    """Metadata only: do not open or hash reserved inputs or manifests."""
    rows = [r for r in read(source / "input-index.json") if r["role"] == "rate_test"]
    require(
        rows and all(r["reserved"] and r["fidelity"] == "hf" for r in rows),
        "Expected reserved HF rate_test metadata",
    )
    for row in rows:
        path = (source / "inputs" / row["file"]).resolve()
        require(
            path.is_relative_to((source / "inputs/reserved/rate_test").resolve()),
            "Test path escapes reserved rate_test",
        )
    counts = {r["photons"] for r in rows}
    count = max(counts, key=lambda n: (sum(r["photons"] == n for r in rows), n))
    selected = [r for r in rows if r["photons"] == count]
    require(len(selected) >= 2, "Donor scoring requires two equal-count test voxels")
    return {
        "partition": "rate_test",
        "fidelity": "hf",
        "donors": "scored",
        "seed": 0,
        "rule": "largest group with equal declared photon counts; tie: larger photon count",
        "selected": selected,
        "excluded": [r for r in rows if r["photons"] != count],
        "photons_per_voxel": count,
        "evt_test": "reserved, unused",
        "weighting": "equal per selected voxel; count probability mass NLL in nats",
        "limitation": "Excluded count groups are unmeasured. No sparse-region test claim.",
    }


def validate_selection(source):
    source = Path(source).resolve()
    require(
        (source / "selection.sha256").read_text().strip() == sha(source / "selection.json"),
        "Frozen selection record changed",
    )
    selection = read(source / "selection.json")
    run = Path(selection["run"])
    r = load_run(run)
    require(Path(r["prepared_source"]).resolve() == source, "Selection study identity changed")
    require(
        sha(run / "training-report.json") == selection["report_sha256"],
        "Selected development report changed",
    )
    verify(run, selection["checkpoint_sha256"])
    require(test_protocol(source) == selection["test_protocol"], "Frozen test protocol changed")
    verify(ROOT, r["identity"]["sources"]["example"]["files_sha256"])
    from model_options import preflight_model

    preflight_model(run, r)
    return selection, r


def select(run, reason):
    run = Path(run).resolve()
    r = load_run(run)
    require(r.get("profile") == "research", "Select a completed research run")
    require(bool(reason.strip()), "Record the development-evidence selection rationale")
    source = Path(r["prepared_source"]).resolve()
    with lock(ROOT / "outputs/.lar-operation.lock"), lock(source / ".selection.lock"):
        path = source / "selection.json"
        if path.exists():
            prior, _ = validate_selection(source)
            require(prior["run"] == str(run), "This study already has a different frozen selection")
            return path
        require(not (source / "finalization").exists(), "Finalization already attempted")
        if r.get("proposal"):
            from studies import compare

            compare(r["proposal"]["baseline"], run)
        verify(ROOT, r["identity"]["sources"]["example"]["files_sha256"])
        from model_options import preflight_model

        preflight_model(run, r)
        selection = {
            "version": 1,
            "run": str(run),
            "study": str(source),
            "reason": reason,
            "decision_evidence": "HF validation/development only; never test outcomes",
            "report_sha256": sha(run / "training-report.json"),
            "checkpoint": "best",
            "best_step": r["best_step"],
            "checkpoint_sha256": {
                k: v
                for k, v in r["artifact_sha256"].items()
                if k.startswith("model/checkpoints/best/")
            },
            "test_protocol": test_protocol(source),
            "test_access": "not authorized by selection; explicit finalize required",
            "post_test": "No further exploration of this study. Document a new study and "
            "new independent confirmation data before using test-informed decisions.",
        }
        atomic_json(path, selection)
        (source / "selection.sha256").write_text(sha(path) + "\n")
        return path


def finalize(run):
    run = Path(run).resolve()
    r = load_run(run)
    source = Path(r["prepared_source"]).resolve()
    with lock(ROOT / "outputs/.lar-operation.lock") as runtime_lock:
        with lock(source / ".selection.lock") as study_lock:
            selection, _ = validate_selection(source)
            require(selection["run"] == str(run), "Only the frozen model can be finalized")
            output = source / "finalization"
            if output.exists():
                require(
                    (output / "attempt.json").exists(),
                    "Final output was partially published; this attempt is consumed. "
                    "Keep the directory for diagnosis; scoring will not be retried.",
                )
                state = read(output / "attempt.json")
                require(
                    state.get("status") == "complete",
                    "Final test attempt already consumed; incomplete attempts are terminal. "
                    "Inspect logs; this command will not rescore or retrain.",
                )
                require(
                    state["selection_sha256"] == sha(source / "selection.json"),
                    "Final selection changed",
                )
                verify(output, state["artifacts"])
                return output / "report.html"
            from bootstrap import runtime_python, verify_runtime

            config = tomllib.loads((HERE / "config.toml").read_text())
            cache = ROOT / config["cache_root"]
            identity = read(run / "runtime.json")
            verify_runtime(identity, cache)
            python = runtime_python(identity, cache)
            installed = subprocess.check_output(["uv", "pip", "freeze", "--python", str(python)])
            require(
                installed == (run / "installed-requirements.txt").read_bytes(),
                "Runtime packages changed since selection",
            )
            output.mkdir()
            atomic_json(
                output / "attempt.json",
                {
                    "status": "started",
                    "selection_sha256": sha(source / "selection.json"),
                    "run": str(run),
                    "test_access": "explicit finalize request",
                    "retry": "at most one attempt; interrupted or failed scoring never repeated",
                },
            )
            env = os.environ.copy()
            for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE"):
                env.pop(key, None)
            fds = (*inherited_fds(), runtime_lock.fileno(), study_lock.fileno())
            env.update(
                RESUM_LOCK_FDS=",".join(map(str, fds)),
                PYTHONNOUSERSITE="1",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            try:
                with (output / "finalize.log").open("w") as log:
                    subprocess.run(
                        [str(python), str(HERE / "final_evaluation.py"), str(source)],
                        cwd=output,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        pass_fds=fds,
                        check=True,
                        timeout=540,
                    )
                verify_runtime(identity, cache)
            except BaseException:
                state = read(output / "attempt.json")
                state["status"] = "failed"
                atomic_json(output / "attempt.json", state)
                raise
            state = read(output / "attempt.json")
            require(state.get("status") == "complete", "Final worker did not publish completion")
            verify(output, state["artifacts"])
            return output / "report.html"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "finalize"))
    p.add_argument("run", type=Path)
    p.add_argument("--reason")
    args = p.parse_args()
    try:
        if args.action == "select":
            require(args.reason is not None, "Selection requires --reason")
            print(select(args.run, args.reason))
        else:
            require(args.reason is None, "Finalization uses the frozen selection rationale")
            print(finalize(args.run))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        p.exit(2, f"Study operation stopped: {error}\n")


if __name__ == "__main__":
    main()
