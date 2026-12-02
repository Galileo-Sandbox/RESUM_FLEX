# Run and inspect the general minimal example

From the repository root, use Python 3.12 and uv with the committed `uv.lock`.
No application plugin or optical data is needed. The CPU run uses the unchanged
S1 notebook configuration: 500 CNP steps, three-fidelity GP fitting and three IVR
steps. Allow up to ten minutes; this is a small demonstration, not a guarantee
of scientific accuracy or monotonically improving training loss.

```bash
uv sync --no-active --frozen --extra gp --group numpy2 --group notebook
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --no-active --frozen --extra gp --group numpy2 --group notebook \
  python scripts/run_minimal_example.py --output-dir outputs/s1-first
```

Choose a new output directory for each run. The command refuses an existing
one. It clears copied cell outputs before execution and selects the current
locked Python interpreter through a private Jupyter kernelspec. Missing GP or
notebook dependencies require rerunning the sync command above; kernel startup
errors should be checked against that environment's `python -m ipykernel --version`.
Do not accept an old output or a partially executed notebook as a successful run.
A failed run saves `minimal_example.failed.ipynb` for diagnosis and exits nonzero.

Open `outputs/s1-first/minimal_example.executed.ipynb` in Jupyter. The source
`notebooks/minimal_example.ipynb` is preserved. The **Saved inspection result**
cell contains an `application/json` output with:

- S1, the configuration snapshot and SHA-256, kernel executable and package versions.
- `initial_posterior`: query-grid index 50, its exact theta coordinate, mean and
  variance from the original GP prediction **before IVR**.
- `first_acquisition`: the first actual IVR record, with an unrounded coordinate.
  Compare it to the rounded first row under **Active learning with IVR**.

The final trajectory plot shows a different posterior, after all three steps.
The notebook also contains coverage and CNP diagnostics; those are distinct
quantities. Never estimate an exact numerical prediction from a plotted curve.
The notebook metadata records the source notebook digest. Preserve the executed
copy to inspect it in another session without retraining.

To verify the same public command and inspect its generated artifact:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --no-active --frozen --extra gp --group numpy2 --group notebook \
  pytest tests/test_minimal_example_journey.py
```

The checked-in source may contain outputs saved by an earlier author. They are
not evidence for your new run; the runner discards them before executing.

## Ask Codex to inspect the saved run

Open this checkout in Codex so it can discover
[inspect-study-run](../.agents/skills/inspect-study-run/SKILL.md), then ask:

> Use $inspect-study-run to inspect outputs/s1-first/minimal_example.executed.ipynb.
> What did the GP predict at the recorded query point before IVR, and which point
> did IVR select first? Cite the artifact and output cell or field. Do not rerun it.

The answer should cite **Saved inspection result**, `initial_posterior.theta`,
`mean`, `variance`, and `first_acquisition.theta`, and distinguish the initial
posterior from the final trajectory plot. The first record's `step` is zero-based.
Use the values actually saved in your run; results can vary between environments.

Try a missing-evidence question:

> What held-out ROC AUC did this run achieve?

This notebook does not record ROC AUC. Coverage, CNP MAE and training loss are
not substitutes. A useful answer identifies the gap and asks for a recorded AUC
with its evaluation protocol, or matched held-out labels and prediction scores
plus the split/protocol needed to compute it. Inspection does not produce that
measurement. On an unexecuted or failed notebook, the skill should instead
identify which requested results are unsupported; narrative expectations are
not measured results. It may return supported results and evidence gaps together.

The shared skill accepts a user-supplied artifact, cites precise evidence,
reports unavailable provenance as unknown, and reads without changing the run.
It requires neither this example's JSON layout nor an application plugin.
Host packaging and application discovery beyond this Codex checkout are later work.
