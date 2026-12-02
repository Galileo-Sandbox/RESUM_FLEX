# Selected synthetic model: final held-out HF test

Benchmark set: `rate_test/hf`, 3 voxels, mean observed rate 2.435e-01, 512 photons per voxel on average. Paired differences refer to **Small LF support MLP**.

| Model | NLL | ΔNLL | Pred. NLL | MAE | RMSE | CRPS | r | Bias % | Coverage 1σ / 2σ / 3σ | CPU-h | Core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Small LF support MLP | 69.882 | +0.000 ± 0.000 | 42.802 | 0.25 | 0.25 | 0.23 | 0.792 | +101.0 ± 19.9 | 0.00 / 0.00 / 0.00 | 0.0 | 0.0 |

MAE, RMSE and CRPS in units of 10^+00. Nominal coverage: 0.68 / 0.95 / 1.00.

## Definitions

- **NLL**: plug-in count NLL, −log Binomial(k | n, predictive mean) averaged over voxels (nats). Computed identically for every model; lower is better.
- **ΔNLL**: paired NLL difference to Small LF support MLP with its standard error over voxels; differences within about two standard errors are not significant.
- **Pred. NLL**: the run's own count NLL of its full predictive (counts mixed over its uncertainty). Not available (–) for models whose predictive is a density (MFGP).
- **MAE, RMSE**: of the predictive mean against the observed fraction k/n. They include the binomial counting noise of the observations.
- **CRPS**: as reported by each run, from its own predictive draws of the fraction.
- **r**: Pearson correlation of the predictive mean and the observed fraction.
- **Bias %**: mean predicted / mean observed − 1, with its delta-method standard error.
- **Coverage**: share of voxels whose observed fraction lies in the model's central 1σ / 2σ / 3σ-equivalent observation interval.
- **CPU-h**: CPU time used, summed over threads and over the pipeline's runs. **Core-h**: wall time × allocated physical cores, what the allocation costs. – means the runs record no compute.

![Benchmark](benchmark.png)

## Runs

- **Small LF support MLP** (event_model): `/tmp/resum-flex-04a/outputs/lar-training/phase04a-integrated/preparation/finalization/score/rate_test_hf_best_predictive.npz`
  - Excluded count groups are unmeasured. No sparse-region test claim.
  - compute: /tmp/resum-flex-04a/outputs/lar-training/phase04a-integrated/model/compute.json: 0.00 CPU-h, 0.01 core-h
  - compute: /tmp/resum-flex-04a/outputs/lar-training/phase04a-integrated/preparation/finalization/score/compute.json: 0.00 CPU-h, 0.00 core-h
