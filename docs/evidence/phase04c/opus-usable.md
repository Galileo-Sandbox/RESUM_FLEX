I found no blockers. B1, B2 and items 3–5 are all fixed. I found six smaller issues. Two of them need adding to the clean Gate: testing the recorded-runtime schema check, and exercising the resolved-config trial path. I only read source and the saved evidence. I trained nothing, ran no agents or tests and opened no reserved data. I had no shell, so I couldn't run `git diff`; the snapshot's git status is my only evidence that nothing under `core/` or `schemas/` changed.

## The earlier findings are fixed
- **B1 (comparison):** `compatibility()` now removes only the model family, the field encoding and direction, and the hidden widths. It does that only after `validate_model` has confirmed the model is one of the two supported specs (`model_options.py:96-102`, `studies.py:100-102`). Dropout, the Bayesian last layer and every data, donor, count, source and runtime check are still compared. `compare` reports both models' specs. Tests cover an MLP baseline against a field trial, and a changed number of draws being rejected (`test_studies.py:309-322`).
- **B2 (full model spec):** `validate_switch` requires the trial's model to be exactly the full spec that `switch_model(before)` produces. The native check then requires the installed schema's full output to equal it. Training starts from the parent's full recorded config (`training.py:244`). `compare` again checks that the parent config plus the diff equals what the trial actually ran.
- **3 (check before unblinding):** `preflight_model` runs inside `validate_selection` and `select`. It runs after the existing source-hash check, so old artifacts still fail with the source-mismatch message first. The final worker then loads the checkpoint and requires its fitted last layer before `write_csv` or `prepare_optical_data` run (`final_evaluation.py:50-56`). A test uses sentinels to prove that order.
- **4 (conflicting changes):** model plus hidden widths is rejected inside `apply_diff`, which also covers hand-written proposal files. Same-family switches and `--model` combined with a `model=` change are rejected. Switching back to MLP drops the field-only settings, and a test checks this.
- **5 (benchmark label):** the label now comes from the trained model's kind (`training.py:268`).
- **Old records:** the archived `docs/evidence/phase03b/lar-trial.json` model already has exactly the supported keys, so comparing old runs keeps working. `diagnose` is unchanged. `compare` skips the subprocess, so it still needs only the standard library.
- **No domain imports into core:** `model_options.py` imports nothing from `core`. The worker's import of `core.surrogates.checkpoints` is application code calling core, which is allowed.

## Smaller issues
1. **The recorded-runtime schema check has no test.**
   - Nothing tests `native_model_check` or the `--model` command-line path.
   - When the check fails, the `CalledProcessError` or `TimeoutExpired` is not caught in `trials.py:210`. The user gets a traceback rather than "Proposal rejected:". It still fails closed.
2. **"Read-only" and "env verified" are only partly true.**
   - If the recorded pinned checkout is missing, `verify_runtime` → `checkout()` fetches it from GitHub and writes it into the cache. This was already how it worked.
   - The check confirms the environment's location, not its packages. Unlike finalization (`finalization.py:152`), it doesn't compare `uv pip freeze` with the saved requirements.
3. **Model and training settings can change in the same proposal.** A model switch can be combined with a new seed, learning rate or step count. That changes two things at once and muddies the family comparison. I'd reject it, or at least document it.
4. **Hyperparameter-only trials now also start from the parent's full recorded config.** Before, they started from the short `train.yaml`, so new trials write different `train.yaml` bytes.
   - The unit tests never feed that full config back through the native loader in a real training run. Gate 2 must cover it.
   - Any drift would be caught by `compare`'s exact config check.
5. **The benchmark label also changes for new baselines.** It reads "Small LF support mlp / BLL" instead of "Small LF support MLP". Historical files are unchanged, and no test checks the label.
6. **The field only adds smooth, coarse position features (wording issue).**
   - In the test fixture, the normalized θ ranges are about [0.25, 0.0015, 0.47] (warning in `adapter-tests.log`).
   - With max_frequency = 2, the finest half-period is 0.25 units, about the whole x range. Along y the features are effectively linear.
   - Describe it as "adds smooth sinusoidal features of voxel position", not as resolving fine spatial structure. Gate 2 should record the actual θ ranges of the research view.

## Coverage limits
- In the default pinned mode, the field is checked against the schema of pinned framework b185b97. The local cache has no framework checkout, so I couldn't read that schema. The field representation test runs only against this repo's own core. Gate 2 must confirm the field class and encoding in the runtime it actually uses.
- **Not read:** the full `finalize()`, `test_lifecycle.py`, `README.md`, `docs/framework-integration.md` and the other two skills.
- **Tests:** the 81 passes come from `adapter-tests.log`, not a run of mine. They are unit and adapter tests, not evidence that the full lifecycle works.

I had no tool to write the plan file or to exit plan mode, so the review is only in this message.
