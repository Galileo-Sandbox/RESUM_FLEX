I'm out of the 240 s budget, so I'm reporting now. This was a read-only review: I ran no tests, launched no agents and wrote no files.

# 04a final review: f1f93cb plus the untracked `docs/evidence/phase04a/`

## Verdict
**Not approvable yet.** The fixes I read in the code are correct, and I found no code blocker in them. Three things still block release: the docs aren't updated for 04a, the 146-failure claim has no committed evidence, and the full NumPy matrix is still running. I did not count any pending result as a pass.

## Fixes checked in the code
| Item | Status | Where |
|---|---|---|
| F1 | **Fixed** | `finalization.py:139-150` uses the recorded `runtime_python` (no hard-coded override remains) and checks the installed packages before writing `attempt.json`. `finalization.py:185` re-checks the runtime after the worker. `final_evaluation.py:52` runs `source_identity(run)` before the reserved labels are opened. |
| I1 | Code fixed | Extracted as `bootstrap.resolve_mode` (`bootstrap.py:106-121`): it inherits the saved mode, rejects a conflicting flag and rejects a different snapshot. I did not read its tests. |
| I2 | **Not verified** | I didn't read `studies.py`. |
| I3 | Fixed | The remedy is documented at `framework-integration.md:70-75`. |
| I4 | Fixed | `uv export` passes the same `--extra gp` as `uv sync` (`bootstrap.py:219`, `:234`). |
| I5 | Fixed | `git ls-files --others` without `--exclude-standard` (`bootstrap.py:56`) also lists ignored files, so ignored `.py` files are rejected. |
| A1 | Fixed | `_UNSET_CNP` (`mfgp_pipeline.py:492-506`): an explicit `None` now means the legacy form in both functions. The legacy branch keeps the half split and the original `abs(y−μ) ≤ kσ` arithmetic and keys. Mixed forms raise. The generator path's half split matches Ann's reference (line 478). |
| A2 | Fixed | Falls back to `beta_bar`/`y_raw` via `getattr` (`optimizer.py:730-733`). |
| A3 | Fixed | Clear error for an unfitted GP (`optimizer.py:624-625`); point-noise GPs are rejected at line 626. |
| A4 | **Not verified** | I didn't read `surrogate_cnp.py`. |

Running with no flag still gives pinned mode (`bootstrap.py:116`, `mode = requested_mode or "pinned"`), and pinned `uv sync` is unchanged. So the overview's no-flag commands are still truthful as the historical route, and the code doesn't force a video change.

`lar-runtime.json` matches a clean integrated run: mode integrated, commit f1f93cb, `dirty: false`, environment `environment-integrated`.

## Blockers and minimal fixes
1. **`docs/release-verification.md` hasn't been updated for 04a.**
   - Line 83 still says "The remaining phase 04a is the upstream merge audit".
   - Neither the scene table nor the rest of the file links `framework-integration.md` or `evidence/phase04a/`, although CLAUDE.md says the artifacts are mapped there.
   - Fix: add a short 04a section stating:
     - scenes 06–11 show the no-flag pinned route deliberately, with unchanged historical evidence;
     - `--framework-source integrated` is recommended for new runs, with links to the integrated training, finalization, delivery and S1 evidence;
     - the paper-parity files;
     - the matrix status, labelled "pending" until it is green.
2. **The 146-failure claim has no committed evidence.**
   - `framework-integration.md:81-86` states that all 146 failures also fail against b185b97, but none of the `phase04a/` files compares the app-suite node IDs.
   - What the ledger supports: the integrated run had 146 failures, Ann had 147, no failure occurs only in the integrated run, and the one Ann-only failure is the archive's missing `.git`. That backs "no failure introduced by the integration", not "every cause is `lr_schedule`/`weight_decay`".
   - Fix: commit a node-ID comparison JSON (both failure lists plus the set difference). Reword to "all 146 failing node IDs also fail on b185b97; the observed causes are unsupported `lr_schedule`/`weight_decay`". Also, "fixed framework schema" can be misread as "repaired"; say "pinned".
   - With those changes the bounded claim is truthful: the bundled study supports only MLP/BLL selection (`framework-integration.md:32-45`), and it explicitly makes no all-model or real-detector claim.
3. **Gates are still pending.** The full NumPy1/2 matrix must finish and be recorded before Milestone C acceptance.
4. **Check how much of the evidence to commit.** `phase04a/delivery/` includes `*.npz` and `*.png`, while CLAUDE.md says not to commit generated outputs. Commit it only if it matches the phase03b delivery precedent; otherwise keep the JSON, Markdown, CSV and HTML and drop the arrays.

## Coverage limits
- **Not read:**
  - `studies.py` (I2), `surrogate_cnp.py` (A4) and the regression tests for F1/I1;
  - `schemas/data_models.py`, i.e. the modality and explicit-`None` handling;
  - lazy GPy exports, `pyproject.toml` and the lock;
  - notebooks and their old public calls;
  - the storyboard text itself, and `training.yaml`, so I didn't confirm that the bundled config avoids the scheduler and weight decay;
  - `final-report.json`, `lar-training.json` and the paper JSONs.
- I didn't confirm that `s1-result.json` came from the integrated environment; the part I read was grid residuals only.
- I accepted the parity and oracle results from the ledger without re-checking them.
