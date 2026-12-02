# Independent capability-contract review

**PASS.** All the material findings from my previous review are fixed. I only read the changed files and ran nothing. I did not run `--check`, so I have not confirmed that the generated reference is byte-identical to the manifest; its header does name the renamed script.

Fixes confirmed:
- **Model support:** `prepare-lar-study/SKILL.md:18-21` and `train-lar-study/SKILL.md:17-20` now say the baseline is MLP/BLL and that the research trial and selection paths also support the Fourier-theta field/BLL. This matches `model_options.py` and the manifest.
- **`PREPARATION` defined:** `study-capabilities.md:76-78` says it is the `prepared_source` path from `training-report.json`. For a fresh `lar-research` baseline that is `BASELINE_RUN/preparation/`; trials reuse it, and `selection.json` lives there.
- **Real pilot and diagnosis:** the table row now says diagnosis is not bound and points to `run-lar-real-pilot` (`:38`). This is consistent with the manifest's integration list.
- **Synthetic LAr prerequisites:** the doc now states the `diagnostics.version: 1` requirement, the full compatibility check, the risk that older research runs are rejected, and the unchanged-runtime requirement (`:165-168`; manifest `:213`).
- **S1 source drift:** the doc explains that editing files in `core/`, `schemas/` or `data/`, or `pyproject.toml`/`uv.lock`, can block execution (`:144-147`).
- **Real pilot output:** the output directory is described as optional with a timestamped default (`:67-69`). The doc now says the pilot's `selection.json` lists input files, not a frozen model, and the manifest lists `actions.json`, `packages.json` and `raw-counts.json` (`:396-398`).
- **Example and fields:** `evidence.value` is clearly a placeholder and the doc says the real value is a number (`:110,121`). The S1 field list now includes `grid_axes` and `proposal` (manifest `:131`). The dangling "table below" now points to `docs/study-capabilities.md` (manifest `:220`).
- **Registration:** `docs/index.md:24-25` lists both new pages. The updated CLAUDE.md documents the doc, the manifest and `build_study_capability_reference.py` with `--check`.
- **Checker limits:** the doc says the hand-written tables are not validated, file-only owners are checked for existence only, and the checks do not prove scientific behaviour (`:234-240`). Graphviz code is gone from the builder.
- **Diagrams removed:** no image links remain in `study-capabilities.md`. Blank lines are left at `:14`, `:57-58` and `:106-107`.

A new addition, the synthetic LAr request-and-result example (`:186-200`), matches the compare helper's output fields.

One trivial leftover, not blocking: the builder's `--check` help text still says "without rendering" (`build_study_capability_reference.py:112`).

## Local verification after review

- The documentation binding check passed, including generated-reference equality.
- Four deliberate drift probes rejected a missing skill, changed preset, missing source symbol and missing delegated integration skill.
- Both corrected skill files passed the skill-creator validator.
- Ruff checks and formatting passed; local Markdown links resolve.
- The repository CLI smoke check passed all enabled stages in 11.0 seconds.
- The review's trivial help-text and whitespace leftovers were corrected.
- New coordinating-worker visual drafts were rejected by the operator and are excluded from this change. No new visual assets are delivered here.
