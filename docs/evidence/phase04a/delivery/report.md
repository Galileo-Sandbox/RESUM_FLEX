# Final synthetic study report

Synthetic LF support model; not a detector qualification or fair comparison to LF2+HF rate models. Test results never guide this study's exploration.

Mixed count NLL is draw-sensitive; do not infer convergence or a winner. Flagged test voxels: 3/3.

Excluded count groups are unmeasured. No sparse-region test claim. 3 test voxels outside the equal-count cohort are excluded. evt_test remains reserved and unused.

Conditional last-layer plus binomial noise; excludes donor Monte Carlo error, non-final weights, training variability and misspecification.

The map contains 8 unlabeled positions, projected into x-y; it is not a continuous detector map. CSV coordinates are metres.

![Map and final test](map-and-test.png)

Selected run: `/tmp/resum-flex-04a/outputs/lar-training/phase04a-integrated`; checkpoint best, step 30.

Development rationale: Freeze the completed 30-step MLP/BLL baseline for integration acceptance after validation and independent source/API review; no model search or claim of scientific optimality.

```json
{
  "predictive_nll": 42.80176259233966,
  "plugin_count_nll": 69.73954445719131,
  "count_nll": 69.88176787777923,
  "mae": 0.24583943684895834,
  "rmse": 0.24776866558067384,
  "per_voxel_mixture_nll": [
    65.8991813563949,
    18.30008267824651,
    44.20602374237756
  ]
}
```

Open map.csv/map.npz, test-predictions.csv and final-report.json for exact IDs, source paths, configs, revisions, donor assignments and independent arithmetic. attempt.json is the completion authority.
