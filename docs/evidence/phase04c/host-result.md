# Phase 04c host result: LAr model-switch trial (MLP/BLL → Fourier-theta field/BLL)

Host: Claude Opus 5.5 (`claude-opus-5-5`), checkout `/tmp/resum-flex-04c`, branch
`feat/lar-model-family-trials` at `4d8eef3ea8cc5c482cb8d4facd005b3d7bae4392`. The tree was clean
before and after (`git status --short` printed nothing). I made no source or user-config edits,
started no other agents, used no GPU or external APIs, did no selection or finalization, and read
no reserved outcomes.

## Skills and docs used
- `.agents/skills/{propose-study-trial,execute-study-trial,diagnose-study,inspect-study-run,compare-study-runs}/SKILL.md`
- `docs/lar-study-comparison.md`, `docs/framework-integration.md` (section "Supported study choices")
- `examples/lar_synthetic/trials.py --help`. I also read the proposal/runtime-resolution code in
  `examples/lar_synthetic/bootstrap.py` (`resolve_mode`, `main`). I did not edit it.

## Runtime identity (saved, followed)
`outputs/lar-training/phase04c-baseline/runtime.json`:
- application `https://github.com/annkasch/legend-optical-map-ml.git` @ `31ee07fbc516222dea0e49050a208daa115321de` (pinned)
- framework mode `integrated`, path `/tmp/resum-flex-04c`, commit `4d8eef3…`, tree `2d0fda46…`, dirty `false`
- `bootstrap.py --proposal` takes its mode from the baseline's prepared run. It rejects any
  substituted `--framework-source` and checks the integrated snapshot against the record. No
  source flag was passed and no Ann development branch was used. The child's `runtime.json`
  shows the same application commit, mode `integrated`, framework commit `4d8eef3…`, tree
  `2d0fda46…` and dirty `false`.

## Commands (all run from `/tmp/resum-flex-04c`, each well under 600 s)
| # | Command | rc | Wall | Log / output |
|---|---------|----|------|--------------|
| 1 | `/usr/bin/python3 examples/lar_synthetic/studies.py diagnose outputs/lar-training/phase04c-baseline` | 0 | 0.04 s | `host-diagnose-baseline.json` |
| 2 | `/usr/bin/python3 examples/lar_synthetic/trials.py outputs/lar-training/phase04c-baseline --model field --field diagnostics.residual_y_correlation --rationale '…' --output outputs/proposals/phase04c-model.json` | 0 | 0.25 s | `host-proposal.log` |
| 3 | `/usr/bin/python3 examples/lar_synthetic/studies.py fingerprint outputs/lar-training/phase04c-baseline` (before) | 0 | <1 s | `host-baseline-fingerprint-before.json` |
| 4 | `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 580 /tmp/pr14-pixi/pixi run lar-train --proposal outputs/proposals/phase04c-model.json --output-dir outputs/lar-training/phase04c-field` | 0 | 12.97 s | `host-field-train.log` |
| 5 | `/usr/bin/python3 examples/lar_synthetic/studies.py fingerprint outputs/lar-training/phase04c-baseline` (after) | 0 | <1 s | `host-baseline-fingerprint-after.json` (byte-identical to #3, checked with `cmp`) |
| 6 | `/usr/bin/python3 examples/lar_synthetic/studies.py compare outputs/lar-training/phase04c-baseline outputs/lar-training/phase04c-field` | 0 | <1 s | `host-compare.json` |
| 7 | `/usr/bin/python3 examples/lar_synthetic/studies.py diagnose outputs/lar-training/phase04c-field` | 0 | <1 s | `host-diagnose-field.json` |
| 8 | `/usr/bin/python3 examples/lar_synthetic/studies.py fingerprint outputs/lar-training/phase04c-field` | 0 | <1 s | `host-field-fingerprint.json` |

All log and output paths above are in `/tmp/resum-04c-evidence/`. Step 4 created the trial; it
was the only step that trained. The other steps were read-only, except #2, which wrote only the
proposal file. Total command time was about 15 s.

During step 4, the established `lar-train` bootstrap reinstalled `h5py==3.16.0` and
`legend-optical-map-ml==0.1.0` in the recorded runtime environment, both from the same pinned
application checkout `application-31ee07f…` (see `host-field-train.log`). This is part of the
standard command, not something I chose.

## Baseline evidence (saved development artifacts only)
Source: `outputs/lar-training/phase04c-baseline/training-report.json`, sha256 `6bdb5193…bc817`.
- Model and settings (`resolved_training`): `mlp`, hidden `[16,16]`, dropout 0, BLL prior
  precision 1.0, 1024 draws, BLL seed 0. `n_steps` 30, `learning_rate` 0.001, training `seed` 0,
  `eval_every` 10, `batch_size` 4. Training on `evt_train/lf`, selection on `evt_validation/lf`
  (`selection_fidelity: lf`), `unblind_test: false`.
- `best_step` = 30, which is the last evaluated step. Per `history[*]`, LF validation
  `bernoulli_log_loss` fell 0.7189 → 0.7039 → 0.6894 and `mean_predicted` fell 0.520 → 0.507 →
  0.494, against `mean_observed` 0.198 at steps 10/20/30.
- HF validation (`diagnostics.regions`): dense has 16 voxels, bias 0.3091, rmse 0.3157,
  `covered_95` 0/16, mean predictive sd 0.0375. Sparse has 8 voxels, bias 0.3151, rmse 0.3244,
  `covered_95` 0/8, mean predictive sd 0.0582. Every residual is positive (overprediction),
  ranging from 0.176 to 0.407 (`diagnostics.rows[*].residual`).
- `diagnostics.residual_y_correlation` = −0.9732. The residuals follow voxel y almost linearly.
- `diagnostics.draw_diagnostics.unstable`: all 24 voxels are flagged, so the mixed-NLL
  conclusion is not reportable.

## Choice and rationale
- **Model:** the Fourier-theta neural field/BLL (`--model field`). It is the only other
  supported LAr model. It differs in substance: it adds fixed sin/cos features of the voxel
  position θ (4 frequencies up to 2 cycles per normalized unit) and keeps raw θ and all photon
  inputs. The question it tests is whether a different position representation changes the
  y-aligned residual pattern (r = −0.973) under the same LF training data, checkpoint
  selection, HF donors and scoring. The cited evidence field is
  `diagnostics.residual_y_correlation`. Direct GP/MFGP, CNP, BDT and transformer are not
  supported LAr trial options (`docs/framework-integration.md`).
- **Hyperparameters: kept as they were.** The interface requires it: a model switch keeps
  widths, dropout and BLL settings and rejects simultaneous hyperparameter changes. Keeping
  them is also scientifically necessary. Changing steps or learning rate together with the
  model would mix the two effects, and this pair could not separate them.
- **Known limitation, from the same evidence:** the baseline looks undertrained. `best_step`
  equals the last step, and LF validation loss was still falling. Both models may therefore be
  limited by the 30-step budget, and the shared overprediction may not depend on the
  representation. A step-count change would need its own separate proposal; I did not create
  one.
- Validation guided this proposal, so any child result on the same fixture is exploratory. I
  made no prediction of improvement.

## Proposal
- Path: `/tmp/resum-flex-04c/outputs/proposals/phase04c-model.json`, sha256
  `b8ac3d6dcb199c3c1beea698c12de0d7776f84870d35aa4995d2e85a81e6507d`
- Baseline `outputs/lar-training/phase04c-baseline`, report sha256 `6bdb5193…bc817`. Evidence
  field `diagnostics.residual_y_correlation`, value −0.9732230145157084.
- `config_diff.model`:
  - before: `{kind: mlp, architecture: {hidden_dims: [16,16], dropout: 0.0}, last_layer: {prior_precision: 1.0, draws: 1024, seed: 0}}`
  - after: `{kind: field, architecture: {hidden_dims: [16,16], dropout: 0.0}, last_layer: {prior_precision: 1.0, draws: 1024, seed: 0}, encoding: {kind: fourier, columns: theta, n_frequencies: 4, max_frequency: 2.0}, direction: null}`
- `validation_use`: exploratory. The application validated the proposal against the recorded
  runtime's native schema.

## Actual result (child run)
- Run: `/tmp/resum-flex-04c/outputs/lar-training/phase04c-field`. `training-report.json` has
  sha256 `fd9ca159cd6179f030e3c2946d0428e70638e116711015def0a51b5518df360e`, `status: complete`.
  The executed notebook is `lar_synthetic_training.executed.ipynb`; the plot is
  `diagnostics.png` (not opened by me).
- Lineage:
  - `proposal.json` in the child has sha256 `b8ac3d6d…507d`, identical to the saved proposal.
  - The report's `proposal` and diagnosis `trial_lineage` fields cite the proposal path and
    hash and baseline hash `6bdb5193…`.
  - `request.json` uses `prepared_run = outputs/lar-training/phase04c-baseline/preparation`
    (the same completed preparation) with profile `research`.
- Actual model (`resolved_training.model`): `field` with the Fourier-theta encoding above,
  hidden `[16,16]`, dropout 0, BLL 1.0/1024/seed 0.
- Actual training settings: `n_steps` 30, lr 0.001, seed 0, `eval_every` 10, `batch_size` 4.
  `train_sets` is `evt_train/lf`, `selection_fidelity: lf`, `unblind_test: false`, and
  `rng` = {training 0, posterior_and_count 0, donor 0}. These are unchanged from the baseline.
- `commands`: train, predict, score and benchmark all finished with rc 0, using the recorded
  environment `outputs/lar-runtime/environment-integrated/bin/python`.
  `source_integrity_after_run`: "no tracked or non-ignored source changes".
  `test_outcome_policy`: reserved outcomes were never loaded, hashed or scored.
- Child `best_step` = 30, again the last step. LF validation `bernoulli_log_loss` went
  0.6843 → 0.6737 → 0.6616, `mean_predicted` 0.492 → 0.482 → 0.471.
- Child HF validation (`host-diagnose-field.json`):
  - `residual_y_correlation` −0.9644
  - all 24 residuals positive, ranging from 0.173 to 0.379
  - dense: bias 0.2944, rmse 0.2998, `covered_95` 0/16, mean sd 0.0429
  - sparse: bias 0.2813, rmse 0.2888, `covered_95` 0/8, mean sd 0.0579
  - all 24 voxels flagged as unstable for mixed NLL

## Read-only comparison (`host-compare.json`)
- `compatible: true`. 24 validation voxels, the same preparation, donors and scoring.
- `difference_right_minus_left` (field − MLP), paired on this fixture only:

  | Metric | Difference |
  |---|---|
  | `predictive_nll` | −12.593 |
  | `plugin_count_nll` | −14.054 |
  | `count_nll` | −14.153 |
  | `mae` | −0.02112 |
  | `rmse` | −0.02244 |

- `unstable_nll_voxels` [24, 24], so `predictive_nll_conclusion` is withheld because of Monte
  Carlo instability.
- `winner: null`.

What this does and does not show:
- **Residual pattern:** it stays essentially the same. Both runs overpredict all 24 voxels and
  cover none of them, and the residual–y correlation is −0.973 for the MLP and −0.964 for the
  field. On this one pair, the field representation did not remove the position-aligned
  residual trend.
- **Smaller differences:** the field shows somewhat smaller recorded bias and error, but both
  runs share the same unfinished 30-step training. This is a single seed and a single fixture
  that also guided the proposal, so the differences cannot be attributed to the model family.
  They are not evidence of improvement and do not support ranking the models. I am not
  claiming a winner.
- **Not established:** seed variability, convergence at longer training, and any
  generalization beyond these 24 HF validation voxels.

## Blockers / failures
None. No step failed and every log was kept.
