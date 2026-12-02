---
name: run-lar-real-pilot
description: Run the fixed real LAr development pilot with collaborator-data access, or explain an explicitly supplied saved pilot. Does not tune models, finalize a test or reproduce Ann's unavailable reference benchmark.
---

# Run or inspect the real LAr development pilot

Read `docs/lar-real-pilot.md`. The `lar-real` preset delegates here; its public
command is `pixi run lar-real-pilot`. Do not append `--preset`: this command does
not accept that flag and produces JSON records and a plot, not a notebook.

For a requested new run, execute that command from the checkout root. Existing
NERSC SSH configuration is normally sufficient; `--host LOGIN` overrides the
login and `--config PATH` selects saved connection settings. NERSC data permission,
a current SSH certificate, `ssh`, `scp` and `rsync` are prerequisites. Training
runs locally on CPU. An optional `--output-dir PATH` must be fresh; quote each
path as one argument. `--offline` reuses downloaded data, but an absent runtime
may still require package installation. Do not silently change the supported
volume, fixed cohort, model or scoring settings to work around failures.

Use the output directory printed by this execution. An unsuccessful command or
missing replay record is partial evidence; report the failing stage and concrete
prerequisite instead of substituting published numbers. There is no partial-run
resume or synthetic-trial/finalization compatibility for this pilot.

For inspection only, use the explicitly supplied run directory without running
Pixi, downloading inputs, installing packages, retraining or changing artifacts.
No notebook-based `latest` lookup is supported; request an explicit saved pilot
location if it cannot be resolved from the conversation. Follow the read-only
evidence rules in `inspect-study-run` without recursively routing back here.

Read the run's `identity.json`, `commands.json`, `verification.json`,
`score/score.json` and `replay-verification.json` as needed; show
`real-data-pilot.png`. Cite fields and artifact paths. Explain:

- LF training and LF checkpoint selection are separate from HF development scoring;
  no reserved test outcomes are used. The original split is reconstructed from
  the pinned application configuration, not certified against Ann's saved receipt.
- Compare MAE and count NLL with the constant estimated only from LF training.
  Both use count probability masses; the constant includes count noise but omits
  fitted-rate uncertainty. Report poor performance plainly.
- Plot intervals are predictive, including count noise and model uncertainty.
  They are not uncertainty intervals for the underlying rate alone.
- Raw-count and scalar-score checks use separate code paths from the provider and
  scorer. Fresh replay checks saved arrays exactly on the same CPU environment;
  it does not establish cross-platform identity or scientific model quality.
- This bounded LF-only pilot differs from Ann's LF2+HF benchmark exposure and
  configuration. Her completed reference outputs remain unavailable. Do not
  attribute the pilot's scores to her completed study or imply detector qualification.

Missing evidence stays missing. Further model trials, comparisons against other
protocols and final testing require separate supported workflows; this skill does
not authorize or invent them.
