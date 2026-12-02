The proposal is scientifically sound, but it isn't ready to implement. I found two blockers and three required fixes, all of which can be closed inside design A. Everything below comes from reading the source; I trained nothing, executed nothing and opened no reserved outcomes. I couldn't write the plan file because no write tool was available, so the review is here.

## Is the field substantively different from the MLP?

**Yes.** It is a real alternative, not the MLP relabelled.
- **MLP:** sees raw θ and φ side by side (`core/bernoulli_mlp.py:20,37`).
- **Field with θ encoding:** sees raw θ, plus sin/cos of θ at 4 frequencies, plus all φ raw (`core/bernoulli_field.py:57-59,154-159,264-266`). With `n_frequencies=4, max_frequency=2` the frequencies are 0.25, 0.5, 1 and 2 cycles per normalized unit (`:49-50`). The finest half-period is 0.25 normalized units.
- **Same information:** the field's inputs contain everything the MLP sees, and the MLP's inputs can be computed from the field's. Only the inductive bias changes, so the "same information exposure" claim holds.
- **Same uncertainty and scoring path:** both use `MLPEncoder` with the same final layer (`core/surrogates/models.py:76`). Neither needs context events. The no-direction field skips the extra normalization step (`bernoulli_field.py:238`). Score requires `last_layer` and reuses its seed (`score_stage.py:89,108`).
- **Same donor protocol:** `transfer_events` shifts donor φ to the target voxel and θ comes from the target, which is identical for both (`provider.py:50-78`).
- **Same benchmark:** `event_model` scoring doesn't depend on the family; the label is free text (`benchmark.py:54-55`).

**Plain-English caveat:** only the design point is Fourier-encoded. Per-event dependence on the emission point is still a raw-coordinate MLP. Describe the variant as "the same MLP plus sinusoidal features of the voxel position (θ)". Don't call it a "neural field over photon positions", even though `FieldModel`'s own docstring says "point-cloud".

## Blockers

1. **Comparison refuses the trial today.** `compatibility()` removes only `hidden_dims` from `model` (`examples/lar_synthetic/studies.py:100`). So `kind`, `encoding` and `direction` land in `fixed_training_protocol`, and `compare` stops with "incompatible fixed_training_protocol" (`:174-176`). Selecting a trial also runs `compare` (`finalization.py:86`).
   - **Fix:** remove `kind`, `encoding` and `direction` only when each is in the bounded set: `mlp`, or `field` with Fourier on θ, 4 frequencies, max 2.0 and `direction: null`.
   - Still require `last_layer` and `architecture.dropout` to be equal on both sides.
   - Use `.pop(k, None)` so historical reports still load without new keys.
   - Report the two compared model specs in the output.

2. **The model diff must be written in one canonical form.** These four places read or rewrite the model:

   | Place | What it does |
   |---|---|
   | `trials.py:81` | takes `before` from `resolved_training`, i.e. `model_dump(mode="json")` (`experiment.py:129`) |
   | `training.py:244-245` | applies the diff to the parent's sparse `train.yaml` |
   | `trials.py:32` | checks `before` against that YAML |
   | `studies.py:168-171` | requires `apply_diff(resolved) == resolved_training` exactly |

   - **Problem:** the field defaults are `n_frequencies=8` and `max_frequency=8.0` (`schemas/surrogates.py:115-116`). A partly written `after` would therefore train a different model from the proposal, or fail the equality check.
   - **Fix:** store `before` and `after` as full canonical dumps (`TypeAdapter(ModelSpec).validate_python(x).model_dump(mode="json")`). Reject the proposal if the canonical `after` differs from what was written. Require `canonical(train.yaml model) == before`. Write `after` into the model unchanged.
   - Validate both sides through the native schema at proposal time, so failure comes before any training.

## Required fixes

3. **Check the model family before unblinding, in `validate_selection`** (`finalization.py:50-67`). That covers `select`, `finalize` and the worker (`final_evaluation.py:50`), all before the manifest and `prepare_optical_data` open test labels (`:59-82`).
   - Load `run/model/experiment.json`.
   - Require the resolved model to be one of the two bounded specs.
   - Require it to match the selected run's `resolved_training["model"]`, with `last_layer` present. Today nothing checks the family.

4. **Conflicting overrides.**
   - Reject `--model` together with `model.architecture.hidden_dims`; "same hidden widths" means widths come only from the baseline.
   - Reject a `field` → `field` "switch".
   - On the reverse switch, `after` is the canonical MLP dump, so `encoding`/`direction` disappear automatically. Test this.

5. **The benchmark label is inherited from the parent.** `training.py:257-259` copies the parent's `benchmark.yaml`, label "Small LF support MLP" (`:230`), and `final_evaluation.py:99` reuses it. Set the label from the actual kind when the trial is created. Leave historical labels untouched.

## Historical compatibility, stated honestly

- `validate_proposal` (`trials.py:151-153`) and `validate_selection` (`finalization.py:66`) pin the hashes of the example files. Any edit to `trials.py`, `studies.py` or `training.py` therefore makes every existing baseline, proposal and frozen selection unrunnable and unfinalizable with the new code.
- This is correct fail-closed behaviour and matches plan B's fresh baseline. But "preserve existing HP-only proposals" only holds in the sense that they still parse and their transformation still works. Executing or finalizing them needs their original checkout. The docs and tests should say exactly that.
- **UX:** `--field` (the diagnostic evidence path) and `--model field` will be confused. Rename the help text or the metavar for `--field`.

## Missing tests (synthetic only)

- Exact canonical before/after for mlp→field and field→mlp. A partial `after` is rejected, as is one with `n_frequencies≠4`, `max_frequency≠2`, `columns≠theta`, a `direction`, a transformer architecture, or a changed `dropout`/`last_layer`.
- `--model` plus `hidden_dims` is rejected; HP-only diffs on a new baseline still work byte for byte.
- `compatibility`/`compare`: MLP baseline vs field trial is accepted; changed `last_layer`/`dropout`/LF exposure/donors/normalization is rejected; a historical report without the new keys still loads.
- Representation oracle: a built `BernoulliField` has encoded width `dim_theta·9 + dim_phi`, the raw θ columns come first, frequencies are `[0.25, 0.5, 1, 2]`, and `output_layer()` is `decoder.net[-1]`.
- Unsupported family (e.g. `transformer` or a hand-edited `experiment.json`) fails in `validate_selection`, and a monkeypatched `prepare_optical_data`/`write_csv` sentinel is never called.
- The trial's benchmark label matches its kind.

## Not to claim

- Don't say the field is better or physically justified.
- Don't say the Fourier scale has a physical meaning. 0.25 normalized units has no length in mm until the θ normalization in the view's `meta["normalization"]` is checked, and I didn't check it.
- With few distinct LF training voxels, θ features can fit per-voxel offsets. Validation on unseen θ is the test, and child validation that was guided by the proposal is not independent (`trials.py:97-99`).

## What I didn't cover

- **Not read:** `research.toml`, `bootstrap`/`source_identity`, `inference.open_for_prediction`, the full `run_score`, `test_studies.py`, the provider's `OpticalView` normalization, and `docs/framework-integration.md`.
- **Inferred, not read:** that `BernoulliMLP.decoder` is an `MLPEncoder`.
- **Not verified:** whether checkpoints store the config kind independently of `experiment.json`.
- I did not assess plans B and C, or the claimed 146 failures in the application's optimizer config.
