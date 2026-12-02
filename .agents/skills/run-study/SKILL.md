---
name: run-study
description: Run a supported study example from this checkout and explain its saved results. Use when the user requests a new study run, not inspection alone.
---

# Run a study

Read `study-presets.toml` at the checkout root. Resolve the requested preset
against its entries; use its `default` only when none was specified. Report
unknown names and available presets before launching anything. The config owns
study defaults; scientific settings remain in the existing notebook and YAML.
Choose the preset by the requested operation as well as the application;
preparation and training may have separate commands.
If the preset declares `skill`, read that checkout-relative skill and follow its
application workflow, then stop this generic workflow. The delegated skill owns
its flags, scientific boundaries and artifacts; do not append `--preset` or apply
the S1 notebook assumptions below unless that skill explicitly supports them.

From the checkout root, execute the preset's public command (`pixi run demo`
for S1). Use `--preset NAME` for an explicitly selected preset. For an explicit
fresh output directory, append `--output-dir PATH` to that command, quoting the
path as one argument. The directory must not already exist. This override
applies only to this invocation; do not edit defaults or reuse an old run folder.
Pixi prepares the locked environment. See `docs/general-minimal-example.md` for
setup. Report missing prerequisites or execution failures without substituting
a historical result for the requested new run.

Use the exact completed notebook path printed by this execution, rather than
searching for the latest run afterward. A failed notebook is partial evidence,
not successful completion. Read the saved artifact using the adjacent
`inspect-study-run/SKILL.md` instructions and answer the user's question with
artifact and field references. Do not launch another run merely to fill a gap.
