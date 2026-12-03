# Connect a study without moving its science into the framework

A checkout preset names a public command, a result location and, when needed, a
specialized skill. The host selects the requested study. The application owns its
scientific defaults, input formats and provider; the generic skills own execution
routing and evidence-based inspection.

![Architecture](figures/architecture.png)

[Editable Graphviz sources and render commands](figures/README.md)

The LAr example is a concrete integration, not a universal plugin API.
`study-presets.toml` declares `lar` for preparation and `lar-training` for
training through HF validation; `lar-research` selects a separate comparison
fixture. Preparation routes to `prepare-lar-study`; the two training presets
route to `train-lar-study`.
`examples/lar_synthetic/config.toml` owns source pins, seed, geometry, roles and
feature settings. Its bootstrap uses ignored checkouts and the external package's
dependency ownership. Core code and schemas import no optical application modules.

To add another supported example, first audit its real command, configuration,
inputs and result artifacts. Add a preset with `command`, `output_root` and
`completed_notebook`; use `skill` only when a specialized workflow is needed.
The optical example also declares `completion_record`: its JSON must have
`status: complete` before latest-result selection can return the notebook.
Optional `completion_fields` matches recorded top-level fields; `lar-research`
requires `profile: research`, so latest research selection skips demo runs.
These fields describe checkout examples with executed-notebook completion; they
are not a general artifact registry. Keep domain instructions in the specialized
skill and defaults in application configuration. Reuse the shared-host link.

A public command must reject unsupported preset names and existing output folders,
record actual imported source identity, and print the exact result path. Test the
command with a new, not-yet-existing output path and ask a real host to use it. A historical
result's settings remain authoritative even when checkout defaults change.

Do not add domain imports to `core/`, `schemas/` or generic skills. Do not add an
application dependency to the general runtime just to make discovery work. The
LAr example demonstrates why boundaries matter: its provider automatically reports
outcomes, so its specialized workflow excludes reserved test manifests entirely.

## Independent operations and evidence

Each row is an entry point. The host can use it alone or combine it with others;
this table is not an execution graph.

| Request | Shared capability | Evidence or output | Side effects |
|---|---|---|---|
| Explain a saved result | inspect-study-run | Explicit report/notebook and field references | Read-only |
| Investigate errors or residuals | diagnose-study | Logs, residuals, region counts, uncertainty limits | Read-only |
| Compare saved runs | compare-study-runs | Compatibility reasons and descriptive differences | Read-only |
| Suggest a model/setting/seed trial | propose-study-trial | Separate proposal with rationale, hashes and config diff | Writes requested proposal outside runs |
| Run this proposal | execute-study-trial | New run, inherited config, proposal lineage | Explicitly authorized training only |

The [LAr example](lar-study-comparison.md) owns counts, donors, region definitions,
score precision and allowed overrides. The [S1 example](general-study-comparison.md)
owns its analytical grid and sampling-seed repeat. Other studies can expose their
existing commands and artifacts without adopting either scientific definition,
a fixed node sequence or a new agent runtime. A proposal is data, not executable
code. Missing evidence produces an explained limitation, never implicit training.

| Request | Shared capability | Evidence or output | Side effects |
|---|---|---|---|
| Recover an interrupted LAr run | recover-study-run | Same run and verified completed stages | Retries incomplete nontraining stages only |
| Choose the final LAr candidate | select-study-model | Frozen checkpoint, rationale, protocol | Closes this preparation to further trials; no test reads |
| Evaluate the frozen candidate | finalize-study | Held-out cohort scores and reproducibility report | One explicit test attempt; failed attempts terminal |
| Deliver saved results | export-study | New HTML/Markdown report and actual plot/data copies | No new training or scoring |

![Framework and study skills](figures/capabilities.png)

![LAr lifecycle](figures/lar-lifecycle.png)

The diagram shows useful optional transitions, not a mandatory agent sequence.
See [the complete LAr tutorial](lar-complete-example.md) for commands and output
paths. S1 exports its saved notebook evidence; the LAr-specific frozen-selection
and held-out-test protocol is not imposed on S1 or arbitrary research files.
