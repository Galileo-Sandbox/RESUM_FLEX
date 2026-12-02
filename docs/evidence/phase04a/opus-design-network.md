I read the pre-merge sources and the current merge tree, then stopped at the time limit. I ran nothing, edited nothing and launched no agents. I couldn't write the plan file because this session has no Write tool, and ExitPlanMode isn't available, so the findings are below.

# Phase 04a review

**Verdict:** both histories can coexist. There are four blockers. Each needs a narrow fix plus a test, and none is a scientific choice that forces one side to win. One more thing is not a blocker but should be decided: the active-learning refit drops point noise.

## Blockers

### B1. CNP theory-truth: one public name, two contracts that contradict each other at the defaults
- Upstream clamps the probability at `eps` (`core/surrogate_cnp.py:301-303`). Ann's version uses stable logits and ignores `eps` (`:308-309`).
- Ann's test `tests/test_binary_losses.py:42-50` calls `theory_truth_loss(out, ones)` with the default `eps` and needs the gradient at logit −100 to be below −0.1. Upstream gives exactly 0 there.
- The tests at `tests/test_cnp.py:149-159` and `:177-186` only use moderate logits, so they pass either way. Only the tail test tells the two apart.
- **Fix:**
  - Keep `theory_truth_loss(..., eps=1e-6)` exactly as upstream has it.
  - Add a separate stable-logit function (for example `theory_truth_logit_loss`) wrapping `F.binary_cross_entropy_with_logits(resum_binary_logits(out), x)`.
  - Point Ann's tail test at the new function. Record that as a changed call site, not a deleted test.
- **Routing in `cnp_loss` (`:243-281`):**
  - Use the stable-logit path when `focal_gamma > 0` or `weights is not None`. These are new features with no history to preserve.
  - Otherwise use the old clamped path with the caller's `eps`.
  - The generic `legacy_cnp` call at `core/surrogates/training.py:154` must pick the logit path explicitly. Ann's `tests/test_legacy_surrogate.py:181` compares against BCE-with-logits.
- **Constraint from Ann's test:** `tests/test_training.py:115` replaces `cnp_loss` with `recording_loss(out, x_target, *, objective, focal_gamma)`. So `train_cnp` (`core/training.py:120-128`) must pass exactly `objective` and `focal_gamma`, and no new keyword.
- **Mixup:** with `focal_gamma=0`, mixup in `train_cnp` would run on the clamped path. The loss is the same soft BCE except in saturated tails, so Ann's mixup numbers won't match exactly. Decide this explicitly; don't let it happen silently.
- **Parity:** BCE on probabilities and BCE on logits differ at float32 rounding even away from the tails. "Old calls preserve results" only holds bit-for-bit if `train_cnp` really runs the clamped path, which is what `training-upstream.json` freezes.

### B2. Coverage signatures conflict
- `evaluate_mfgp_coverage_from_batch` takes the CNP as the second positional argument upstream (`core/mfgp_pipeline.py:522-530`) and a `StandardBatch` in Ann's version (`:660-665`).
- `n_context=None` means a half split upstream (`:573`) but all events in Ann's version (`:676`).
- The error-message tests conflict: upstream `match="holdout_hf_batch"` (`tests/test_mfgp_pipeline.py:252`) vs Ann `match="holdout_batch"` (`:295`). The pattern `holdout_batch` does not match the string `holdout_hf_batch`.
- **Fix:**
  - One function that decides the form from the type of the second positional argument. It accepts the old keywords (`cnp=`, `holdout_hf_batch=`) and the new ones (`holdout_batch=`, `level=`).
  - The default split follows the form: half for the old form, all events for the new form.
  - Reject `cnp` combined with the new form, and reject both batch names together.
  - Put both names in the error text so both tests still match.
- `evaluate_mfgp_coverage` (`:734-780`) dispatches the same way. Both versions pass `n_test_events // 2` explicitly, so the synthetic numbers line up.
- Inside-band checks: Ann uses `lo<=y<=hi` from `predict_interval`, upstream uses `|y−μ|<=kσ`. In identity mode these agree except at floating-point ties, so freeze the 1/2/3σ fractions against the oracle.
- Ann's form adds a `metrics` key. Compare only the old keys for parity.

### B3. ActiveLearningLoop fields and observations
- The dataclass fields collide. Position 3 is `data` upstream and `X_list` in Ann's version; position 4 is `observation_provider` upstream and `Y_list` in Ann's (`core/optimizer.py:617-625`).
- The callers I grepped (tests, `scripts/phase5_plot_optimizer.py:1053`, `README.md:679`, `docs/gp-api.md:80`) pass these by keyword. I spot-checked rather than proved this.
- **Fix:**
  - Write the `__init__` by hand. Keep upstream's positional order (`mfgp, bounds, data, observation_provider, generator, cnp, …`) and make `X_list`, `Y_list` and `observed_levels` keyword-only.
  - Convert `data` to the three levels `[X_lf, X_hf, X_hf]` / `[Y_lf_cnp, Y_hf_cnp, Y_hf_raw]` with `{1: "model_mean", 2: "observed_fraction"}`. Reject `data` together with `X_list`.
  - Add a read-only `data` property, since the notebook reads `loop.data["X_hf"]` (`notebooks/minimal_example.ipynb:960`). It should raise when the levels aren't the legacy layout.
  - The two step algorithms are the same: same stacking order, same refit lists, same `sampled_theta` (`:745-813`). One implementation covers both.
- **`HighFidelityObservation` (`:494-505`):**
  - Accept either set of names. Store `model_mean`/`observed_fraction` and expose `beta_bar`/`y_raw` as properties.
  - Reject duplicate fields that disagree.
  - `ActiveLearningStep` keeps `observation` and adds `beta_bar_obs`/`y_raw_obs` properties. `tests/test_optimizer.py:351-355` already checks both on one record.

### B4. Schema conflict
- `schemas/config.py:58-61`: keep `n_fidelities: Literal[3]`. Record that this overrides Ann's test that rejected it.
- `schemas/config.py:39-42`: keep `focal_gamma`, which is additive.

## Gap to decide (not a blocker)
- **AL refit drops point noise:** the refit at `core/optimizer.py:776-788` keeps only kernel and ARD. A GP fitted with point noise or initial parameters silently loses them on refit. Ann's code only guards the output transform (`:642`). Either reject point-noise GPs in active learning or carry the settings into the refit, and test whichever you pick.

## Other findings
- **`predict` parity:** in identity mode Ann's `predict` matches upstream. GPy includes the likelihood noise by default (`core/surrogate_mfgp.py:259-277`). Fixed point noise is only in the training metadata, so it is not in the predictive variance unless `noise=` is passed; document this. Ann's `predict`, `predict_interval` and `predict_joint_transformed` (`:279, 301, 321`) lost their type hints.
- **Runtime provenance:**
  - `core/provenance.py:72` ignores untracked files when computing `dirty`. An integrated runtime can import an untracked `core/*.py` and still record `dirty=False`. Integrated mode should fail if any untracked `.py` exists under `core/`, `schemas/`, `data/` or `viz/`.
  - `examples/lar_synthetic/workflow.py:38` only checks where `schemas.data_models` was imported from. A runtime where `schemas` and `core` come from different trees would pass. Check `core`, `core.surrogates` and `data` too.
  - `examples/lar_synthetic/config.toml:8` pins the framework to `b185b97`, which is Ann's head, not the merge. `bootstrap.py:125-146` installs that source, and `training.py:66` requires the observed commit to equal the pin. Integrated mode needs its own runtime record (mode, commit, dirty, tree hash, `sys.prefix`, lock hash). Publish, resume and finalize should compare against that recorded runtime, not re-read the current config.
- **Model selection:** in the LAr study the only selectable model is MLP with the Bayesian last layer. `score_stage` requires `last_layer`, and `trials.ALLOWED` has four keys. README, docs and video must not suggest that binomial, MFGP, cnp, field, transformer or bdt can be selected there. CLAUDE.md's HEAD side still marks mixup as deferred, which is stale now that `core/mixup.py` exists.

## Missing tests
1. **CNP loss:** at the default `eps` the tail gradient is 0; `eps=0.01` gives 2.7719798; the stable-logit path gives −0.1326821. Check routing: `train_cnp` on the clamped path, `legacy_cnp` on logits, focal or weights forcing logits.
2. **Coverage:** old positional and keyword calls, new positional and keyword calls, the different `n_context=None` default per form, rejection of mixed arguments, the error text matching both patterns, and frozen σ fractions.
3. **Active learning:**
   - `data=` and `X_list=` give identical records and GP parameters.
   - `loop.data` works after steps.
   - Both observation vocabularies work; conflicting duplicates are rejected.
   - The upstream positional call works.
   - A point-noise or log-transform GP is rejected or carried through refit.
4. **Provenance:** an untracked core file, split import roots, and a changed commit or environment on resume are each rejected; historical inspection still works.
5. **Imports:** `import core` works without GPy, using the union of both `test_optional_imports` versions; `data/__init__` has a single `__all__`.

## What I didn't cover
- `schemas/data_models.py`, `data/batch_source.py`, `viz/dispatch.py`, the notebook, pyproject/pixi/uv.lock and Ann's `core/surrogates` stages.
- README, the other docs and the video, apart from the grep hits above.
- Seed ordering in `test_training`, and the phase4/5 scripts beyond grep.
