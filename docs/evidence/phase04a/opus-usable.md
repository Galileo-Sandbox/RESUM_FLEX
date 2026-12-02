## Verdict

The core API merge (Milestone A) looks sound. The integrated LAr lifecycle (Milestone B) has **one blocker in finalization**. Fix it before recommending `--framework-source integrated` for a full study. I made no edits and wrote no files.

## Blocker

**F1. Finalization runs the final scoring in the wrong environment.**
- `examples/lar_synthetic/finalization.py:145` sets `python = runtime_python(identity, cache)`, which is the verified, recorded interpreter. Line 173 then overwrites it with the hard-coded path `ROOT / "outputs/lar-runtime/environment/bin/python"`, the historical pinned environment.
- `final_evaluation.py` then runs `sys.executable -m core.surrogates score` (lines 30–39 and 109). That worker never calls `workflow.source_identity`, so nothing checks the module roots or `sys.prefix`.
- For an integrated run there are two outcomes:
  - **No pinned environment exists:** the call fails after `attempt.json` has been written as `started`. The one allowed final HF attempt is then used up and marked terminal.
  - **A no-flag run has created `environment/`:** the reserved cohort is scored by the pinned b185b97 framework, while `runtime.json` says integrated. Nothing reports the substitution.
- This contradicts `docs/framework-integration.md:27-28`, `docs/lar-synthetic-training.md:6` and CLAUDE.md ("must verify it rather than use today's defaults").
- **Why tests miss it:** `test_finalization.py:103-104` writes an empty `runtime.json` and replaces `verify_runtime` with a no-op. The historical fallback path then equals the hard-coded path, which hides the bug.
- **Minimal fix:**
  1. Delete line 173.
  2. In `final_evaluation.py`, check `sys.prefix` and the core/schemas/data module roots against the selected run's `runtime.json` before reading reserved data. Reusing `workflow.source_identity` would do this.
  3. Call `verify_runtime` again after the worker, as `publish_run` does.
  4. Add a test that runs an integrated identity and asserts that `argv[0]` is the recorded environment's Python.

## Important (not blocking)

- **I1. Mode inheritance is untested.** Nothing tests `bootstrap.py:177-189`: a conflicting flag, a snapshot mismatch with an integrated prepared run, or a historical receipt without `mode`. Move that logic into a small `resolve_mode()` helper and unit-test it.
- **I2. Comparability ignores the integrated source hash.** `studies.py:123-126` compares only `observed_commit` and ignores `mode`, `dirty` and `source_sha256`. Trials are covered today by the snapshot-equality check at `bootstrap.py:187`. As a second safeguard, add `mode` and `source_sha256` to the comparison key.
- **I3. One shared integrated environment.** Integrated mode installs ROOT itself into one shared `environment-integrated`. Any commit to ROOT therefore makes every earlier integrated run unrecoverable and unfinalizable until the recorded commit is checked out again. This fails safely, but the docs don't say how to recover. Document the remedy, or name the environment per source tree.
- **I4. App constraints skip the GP extras.** At `bootstrap.py:219-237`, `uv export` omits `--extra gp`, although `uv sync` used it in integrated mode. GPy, emukit and paramz are therefore not lock-constrained when the app is installed. The freeze still records whatever was installed. Pass the same extras to the export.
- **I5. Ignored `.py` files are not rejected.** The untracked-source check uses `--exclude-standard`, so a gitignored `.py` inside core/schemas/data/viz would be importable without being rejected. The current `.gitignore` has no such pattern, so this is latent only.

## API compatibility

- **A1. The two coverage functions detect the legacy form differently.**
  - `evaluate_mfgp_coverage(gp, None, gen)` is an upstream-valid call (upstream discarded `cnp` with `del cnp`). It now takes the new branch (`mfgp_pipeline.py:503`).
  - `evaluate_mfgp_coverage_from_batch(gp, None, batch)` takes the legacy branch (line 408).
  - `y_obs` is the same in both, but the result gains `metrics`, and the 1/2/3σ inclusion uses intervals instead of `|y−μ| ≤ kσ`.
  - Fix: give `cnp` an "unset" sentinel default so an explicit `None` means legacy in both functions.
- **A2. Duck-typed observation providers break.** `optimizer.py:725-728` reads `.model_mean` and `.observed_fraction`. Upstream read `.beta_bar` and `.y_raw`, so a provider returning any object with only those names now raises `AttributeError`.
  - Fix: convert non-`HighFidelityObservation` returns using either set of names.
  - Note in the docs that `dataclasses.fields/asdict/replace` now show the new field names.
- **A3. Unfitted GP error.** At `optimizer.py:624`, an unfitted GP raises `AttributeError` on `.model.Y_metadata` instead of a clear error.
- **A4. Practice-truth silently ignores options.** `cnp_loss` with practice-truth (`surrogate_cnp.py:266`) ignores `focal_gamma` and `stable_logits`. The callers guard against this (`core/training.py:69`, `schemas/surrogates.py:430`), but the public function should reject `focal_gamma > 0` there.

## Checked by reading the code and found correct

- **Loss routing:**
  - `theory_truth_loss` keeps its clamp and the caller's `eps`, and default `cnp_loss` uses it.
  - The stable-logits branch matches Ann's formula; generic `legacy_cnp` (`core/surrogates/training.py:155`) and mixup (`core/training.py:125`) are explicitly stable.
  - The oracle tests cover tails, `eps=0.01`, practice-truth, gradients in float32 and float64, and the 20-step state.
- **Coverage, legacy branch:** split with seed+1, half the events by default, original abs-diff arithmetic and return keys, rectangular-only guard, and mixed call forms rejected.
- **Optimizer constructor:**
  - Positional fields match upstream through `ei_xi`, and the new level fields are keyword-only.
  - Legacy `data` is rebuilt after each step, conflicting duplicate observation values raise, and log-space and point-noise GPs are rejected.
- **Config:** `MFGPConfig` keeps `n_fidelities: Literal[3]`.
- **Bootstrap:**
  - `--resume` rejects every override, and trials and reused preparations inherit their mode or raise on a conflicting flag.
  - Pinned verification uses the recorded spec, `runtime_python` refuses environments outside the cache, and `source_identity` checks import roots and `sys.prefix` during the notebook stages.

## Not covered

- **Not inspected:** schemas/data_models, the RNG order in `data/batch_source`, viz, notebooks, lock files, the phase4/5 scripts, the select/export paths, `run_notebook.py`, `docs/release-verification.md`, and the ragged paths in `core/surrogates`.
- **Not run:** I executed no tests. Numerical parity is inferred from the fixture assertions, not re-run.
- **Time cap:** the review was time-boxed and may have run past the 240-second cap.
- **No plan file or plan-mode exit:** this session had no Write or ExitPlanMode tool, so this report is the only output.
