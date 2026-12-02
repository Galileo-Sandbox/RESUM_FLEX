# Where should the simulator run next?

From the repository root, with [Pixi](https://pixi.sh/) installed, run:

```bash
pixi run demo
```

Pixi prepares the locked CPU environment. Each run gets a fresh folder under
`outputs/s1/`. Open the executed notebook at the path printed when it finishes.
You can also [read the illustrated notebook](../notebooks/minimal_example.ipynb)
before running it.

## Read the result

Follow one design coordinate through the example. The first heatmap shows how
event probability depends on both the design and the event conditions. The GP
plot averages over events and shows what the model knows about each design.
The last plot shows where three extra simulations were spent.

For the exact numbers, find **Saved inspection result**. Its
`initial_posterior` records the GP prediction before active learning, with predictive variance including fitted observation noise;
`first_acquisition` identifies the first design selected. The run also saves
its configuration, Python interpreter and package versions.

## Inspect a saved result

> Inspect my latest completed S1 demo in outputs/s1. Which design did IVR pick
> first, and what was the initial GP prediction at θ ≈ 0.0101?
> Cite the notebook and fields you used.

The [inspection skill](../.agents/skills/inspect-study-run/SKILL.md) can answer
from saved outputs. Try asking for ROC AUC as well: the demo records coverage
and prediction error, so a good answer will identify the missing ROC AUC result.

## Run and inspect in either host

Install Pixi and sign in to your chosen host using your existing account. Open
this repository's root as the workspace. No LAr application is needed.

| Host | Project setup |
| --- | --- |
| Codex | Open the checkout; repository skills are discovered in `.agents/skills`. |
| Claude Code | Start `claude` in the checkout; `.claude/skills` links to the same maintained skills. |

Use a Git checkout that preserves symbolic links. If your Git installation
materializes `.claude/skills` as a text file, enable symlinks and check out again
before using Claude Code. No skills need copying into your home directory.

Ask either host:

> Run the general minimal example and explain the initial GP prediction at the
> recorded query point and the first design IVR selected. Cite the saved result.

The host runs the public Pixi task and reads the exact notebook path that run
prints. A follow-up such as “Inspect my latest completed S1 demo and explain
those two quantities again, without running anything” reads saved evidence.
The shared skills are [run-study](../.agents/skills/run-study/SKILL.md) and
[inspect-study-run](../.agents/skills/inspect-study-run/SKILL.md).

## Presets and one-run overrides

[study-presets.toml](../study-presets.toml) declares `s1` as the default, its
public command and successful output location. Scientific settings stay in
`notebooks/config_minimal.yaml`. Unknown preset names fail before execution;
there is no silent fallback or external plugin installation.

For a particular new output location, ask the host to use a fresh directory, or run:

```bash
pixi run demo --preset s1 --output-dir outputs/my-trial
```

The directory must not exist. This changes only this execution's output path,
not the config or previous results. Custom locations are inspected by explicit
path; they are not included in the default `outputs/s1` search.

For latest selection, the read-only helper is
`python3 scripts/study_presets.py latest` (Python 3.11+). It skips failed,
malformed and incomplete notebooks and uses the completed file's modification
time; ties require an explicit path. Copying files may change timestamps, so
supply a path when historical ordering is uncertain. A notebook's execution
counts alone do not prove coherent provenance; inspection checks its outputs.

For historical inspection, provide the exact notebook path. Its recorded
configuration and identity remain authoritative even if today's defaults differ.
Missing historical settings are unknown, not values to borrow from the checkout.

## Diagnose and compare saved runs

For analytical-grid residuals, saved-run comparison and an explicitly requested
CNP training sampling-seed repeat, follow the
[general comparison example](general-study-comparison.md). These operations do
not require the LAr application. Inspection and comparison never launch training.

## Complete the research and delivery journey

To follow a reproducible baseline, proposal and explicit trial, use
[the general comparison tutorial](general-study-comparison.md). The analytical
grid can guide a sampling-seed question; do not use the notebook's held-out
coverage results to choose that follow-up. IVR's new simulation design points
are a separate operation from changing the model-training seed.

These plots come from an actual phase03b development run, not hand-drawn results.
Your executed notebook and JSON are authoritative for your own run.

![Actual CNP reconstruction and residuals](images/s1-reconstruction.png)

![Actual initial GP prediction](images/s1-initial-gp.png)

![Actual three-step IVR acquisition](images/s1-ivr.png)

After the trial, create a readable delivery without new training:

```bash
pixi run study-export s1 outputs/s1/trial --output-dir outputs/s1-delivery
```

Open `outputs/s1-delivery/report.html`. It embeds the actual notebook figures and
records configs, revisions, grid residuals, GP prediction and IVR trace. The
export includes the executed notebook and config as separate files. A new output
directory prevents accidental overwrite. It installs no LAr package.

S1 does not save recoverable notebook/model stages. If interrupted, inspect its
failed notebook, then explicitly start a new output directory if you want a
repeat. It has no LAr-style frozen HF final test; its analytical-grid and coverage
roles remain unchanged. See [operation boundaries](study-plugins.md) and the
[framework overview](media/framework-overview.md) for how both examples share
independent skills while keeping their scientific protocols separate.
