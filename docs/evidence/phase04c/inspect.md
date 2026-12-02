Both runs completed. They are a clean paired comparison that differs only in model, but the field's lower validation scores don't show it is a better model. I used `studies.py compare` (returned `compatible: true`, `winner: null`) plus targeted reads of each `training-report.json` and `phase04c-field/proposal.json`. I didn't train, install, select, finalize or open reserved directories. The only thing I wrote was the compare output, to `/tmp/resum-04c-evidence/compare.json`, outside both runs.

## Model specs (`resolved_training.model`)
| | baseline | field |
|---|---|---|
| kind | `mlp` | `field`, `direction: null` |
| architecture | hidden [16, 16], dropout 0.0 | same |
| encoding | none | Fourier on `theta`, 4 frequencies, max frequency 2.0 |
| last layer (BLL) | prior precision 1.0, 1024 draws, seed 0 | same |

## Lineage
- The field run's `proposal` cites baseline report hash `6bdb5193…`, which matches `phase04c-baseline/training-report.sha256`. Both reports' saved checksums still match their contents.
- The proposal's `config_diff` changes only `model`. Comparing the two `resolved_training` blocks, only `model` and `output_directory` differ.
- The proposal was guided by baseline validation evidence: `diagnostics.residual_y_correlation = −0.973`.

## Same training exposure and validation/donor protocol
These are identical in both runs:
- **Training:** 30 steps, learning rate 1e-3, batch size 4, 16 events, training seed 0. Both pick `best_step` 30, the last step.
- **Data:** generation seed 20261203, same `prepared_fingerprint`, and the field run uses the baseline's own preparation directory.
- **Roles:** train on LF `evt_train`, select checkpoints on LF `evt_validation`, score on 24 HF `rate_validation` voxels with 512 photons each.
- **Scoring:** same `raw_hf_counts`, `donor_index` and `donor_reuse`. Only 17 distinct donors serve the 24 targets, some reused up to 3×.
- **Seeds:** donor, posterior/count and training seeds are all 0.
- **Test data:** reserved outcomes were never loaded, hashed or scored.

## Score differences (field − baseline, 24 voxels)
| metric | Δ |
|---|---|
| `predictive_nll` | −12.59 |
| `plugin_count_nll` | −14.05 |
| `count_nll` | −14.15 |
| MAE | −0.0211 |
| RMSE | −0.0224 |

By region (baseline → field):
| region | voxels | bias = MAE | 95% covered | mean predictive SD |
|---|---|---|---|---|
| dense | 16 | 0.309 → 0.294 | 0 → 0 | 0.037 → 0.043 |
| sparse | 8 | 0.315 → 0.281 | 0 → 0 | 0.058 → 0.058 |

Bias equals MAE in every cell, so every voxel is overpredicted in both runs. The residual–y correlation barely moves: −0.973 → −0.964.

## Why no quality conclusion follows
1. **The mixed-NLL ranking is unreliable.** Every voxel in both runs (24 of 24) is flagged as Monte Carlo-unstable, so `compare` withheld the `predictive_nll` conclusion. Per-voxel NLL from the first 256 draws swings widely; voxel 18, for example, is 138.9 in the baseline and 51.9 in the field run. `count_nll` also carries sampling noise.
2. **Both fits are poor.** Both overpredict by about 0.28–0.31 in detection fraction with 0 of 24 voxels covered. The roughly 0.02 MAE gain is small next to that bias, and the position-aligned residual pattern that motivated the trial persists.
3. **The sample is small and has no seed repeats.** It is one pair of runs on one fixture (16 + 8 voxels) with one seed each. Seed variability is unknown and no significance can be computed.
4. **The validation data isn't independent.** Baseline validation evidence chose this trial, so a result on the same fixture is exploratory, not confirmation.
5. **The uncertainty is incomplete.** Donor sampling error isn't quantified (`donor_monte_carlo_error`). The bands also leave out non-final weight uncertainty and misspecification.
6. **Training may be cut short.** At 30 steps, `best_step` equals the last step, so both models may be undertrained, and that could mask any difference between the model families.

I only have the run-level score differences from `compare`; I didn't pull each run's absolute NLL values.
