---
name: export-study
description: Export an existing verified study's predictions, plots and reproducibility evidence into a new readable delivery; does not create missing measurements or finalize a test implicitly.
---

# Export a study

Read saved artifacts and validate their recorded completion and identity. Use
the application's export command with a new destination; preserve source runs.
A report export is allowed to write delivery files, but must not train, infer,
score, install scientific dependencies or open reserved test inputs to fill gaps.

For S1 or bundled LAr read `docs/study-finalization.md`, then use
`pixi run study-export s1 RUN --output-dir NEW_DIRECTORY` or the corresponding
`lar` command. S1 exports the real notebook plots/config/grid/GP/IVR evidence.
LAr exports only a completed selected finalization, including its sampled map and
report. Missing finalization is an evidence gap, not permission to execute it.
Other applications supply their own formats and export commands.

Open or inspect the produced HTML/report and machine-readable paths. State units,
recorded revisions, source paths and scientific limitations. Do not call a sampled
map a qualified continuous detector field. Return the actual delivery link.
