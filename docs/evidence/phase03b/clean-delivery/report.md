# Final synthetic study report

Synthetic LF support model; not a detector qualification or fair comparison to LF2+HF rate models. Test results never guide this study's exploration.

Mixed count NLL is draw-sensitive; do not infer convergence or a winner. Flagged test voxels: 0/3.

Excluded count groups are unmeasured. No sparse-region test claim. 3 test voxels outside the equal-count cohort are excluded. evt_test remains reserved and unused.

Conditional last-layer plus binomial noise; excludes donor Monte Carlo error, non-final weights, training variability and misspecification.

The map contains 8 unlabeled positions, projected into x-y; it is not a continuous detector map. CSV coordinates are metres.

![Map and final test](map-and-test.png)

Selected run: `/tmp/resum-03b-clean-claude/outputs/lar-training/trial`; checkpoint best, step 270.

Development rationale: Validation/development evidence only (no test outcomes): on the same 24 HF rate_validation voxels, donor assignment and draws as its 30-step parent, the 300-step trial selected best_step 270 at an interior LF evt_validation log-loss minimum (0.5031), whereas the parent best was its final step (0.6894, still decreasing); its regional HF validation residuals are smaller (dense bias -0.015, MAE 0.031, 14/16 within 95% intervals; sparse bias -0.050, MAE 0.058, 7/8) with no unstable mixed-NLL voxels versus 24 in the parent. compare reports winner null; validation guided the proposal, so this is exploratory selection of a synthetic workflow demonstration, not independent confirmation or detector qualification.

```json
{
  "predictive_nll": 4.249927287847604,
  "plugin_count_nll": 4.871279367197943,
  "count_nll": 4.844550242112807,
  "mae": 0.03331565856933594,
  "rmse": 0.0347743201193969,
  "per_voxel_mixture_nll": [
    4.046754697889145,
    4.762354271750606,
    3.940672893903061
  ]
}
```

Open map.csv/map.npz, test-predictions.csv and final-report.json for exact IDs, source paths, configs, revisions, donor assignments and independent arithmetic. attempt.json is the completion authority.
