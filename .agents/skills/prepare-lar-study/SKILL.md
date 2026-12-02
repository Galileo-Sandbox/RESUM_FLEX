---
name: prepare-lar-study
description: Generate and prepare the bundled synthetic LAr optical example, or explain its saved sampling and preparation artifacts. Use for LAr sampling exploration and data preparation, not training, scoring or test evaluation.
---

# Prepare or inspect the synthetic optical example

The `lar` preset in `study-presets.toml` points to this bundled application.
Read `docs/lar-synthetic-preparation.md` for its public command and artifact meanings.
Defaults and pinned source commits live in `examples/lar_synthetic/config.toml`.
Do not install a different application revision or move domain defaults into generic skills.

For new runs, recommend the integrated framework with `--framework-source integrated`;
read `docs/framework-integration.md` for source identity and limits. The application
stays pinned. Commands without this flag preserve the historical pinned mode shown
in the overview. A reused preparation or trial inherits its recorded source; never
substitute today's source when recovering or inspecting a historical run.
The bundled LAr baseline uses MLP with a Bayesian last layer. The research trial
and selection paths also support the native Fourier-theta field with a Bayesian
last layer; see `docs/lar-study-comparison.md`. Generic GP/model-family availability
does not expand the supported trial or finalization protocol.

For a request to generate or prepare a new example, run `pixi run lar-demo` from
this checkout's root. Pixi installs the isolated pinned runtime and creates a fresh
output folder. Allow up to ten minutes for first-run setup and notebook execution;
use background execution with status polling if the host tool has a shorter timeout.
If interrupted, report the partial folder as incomplete. Rerun only when requested,
using a fresh output folder rather than reusing the partial one. An explicit fresh output path can be passed as `--output-dir PATH`;
quote it as one argument. Existing output paths fail rather than overwrite.
Use the exact successful notebook/report paths printed by this invocation.
A failed notebook is partial evidence; never substitute a historical success.

For inspection only, do not execute preparation or install dependencies. Use the
explicit report/notebook path. For the latest completed LAr example use
`python3 scripts/study_presets.py latest --preset lar`, then read the adjacent
`report.json`. Check `status`: only `complete` establishes a finished tutorial;
a prepared or missing status is partial evidence. Apply the shared `inspect-study-run` evidence rules. Do not follow
its preset routing back into this skill recursively.

Explain sampling from `report.json` → `sampling`: distinguish unique positions,
files, and photon counts, with units, roles and region boundaries. Nested LF/HF
files share a position. `recounts` compares actual development source counts to
the real provider; `sample` traces a few raw events into prepared features.
Cite the exact artifact and fields. Sparse coverage is not lower detector
response, poor model quality, or evidence from a real detector campaign.

Test LH5 files and CSVs under `inputs/reserved/` are generated but never passed
to the provider or read for outcome analysis. Use `input-index.json` and
`role-audit.json` for test-position metadata only. The pinned provider automatically
computes outcome reports, so extending preparation to test roles would unblind
them. Do not inspect reserved outcomes or run a trial loop. For an authorized training,
prediction or HF validation request, read `../train-lar-study/SKILL.md` and use
its workflow. Preparation inspection alone never authorizes training.

A successful answer identifies the run, actual application/framework revisions,
sampling counts and their meaning. Historical config comes from that run's
records, never today's defaults. Report missing evidence honestly.
