# Final synthetic study report

Synthetic LF support model; not a detector qualification or fair comparison to LF2+HF rate models. Test results never guide this study's exploration.

Mixed count NLL is draw-sensitive; do not infer convergence or a winner. Flagged test voxels: 0/3.

Excluded count groups are unmeasured. No sparse-region test claim. Three128-photon positive-x voxels are excluded. evt_test remains reserved and unused.

Conditional last-layer plus binomial noise; excludes donor Monte Carlo error, non-final weights, training variability and misspecification.

The map contains eight unlabeled positions, projected into x-y; it is not a continuous detector map. CSV coordinates are metres.

![Map and final test](map-and-test.png)

Selected run: `/tmp/resum-flex-03b/outputs/lar-training/delivery-trial`; checkpoint best, step 270.

Development rationale: Deliver delivery-trial (explicit 30->300-step proposal from delivery-baseline; best checkpoint at step 270 chosen on LF validation) as a synthetic workflow demonstration. Development evidence only, on the paired 24-voxel HF validation fixture with identical donors/scoring: MAE 0.040 vs baseline 0.311; regional bias -0.015 dense / -0.050 sparse vs +0.309 / +0.315; 95% conditional coverage 14/16 dense and 7/8 sparse vs 0/16 and 0/8; 0 vs 24 Monte-Carlo-unstable NLL voxels. Single seed; validation guided both the proposal and this choice, so it is exploratory, not independent confirmation, and the comparison tool declares no winner. LF support model only; no detector qualification or fair rate-model comparison claim.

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
