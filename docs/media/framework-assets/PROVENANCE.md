# Framework overview plot assets

Byte-identical copies of saved run figures, shipped so that
`scripts/render_framework_overview.py` renders without ignored `outputs/`.
SHA-256 values were taken from the source files at copy time (2026-12-02).

| Asset | Copied from | SHA-256 |
| --- | --- | --- |
| `lar-baseline-diagnostics.png` | `outputs/lar-training/delivery-baseline/diagnostics.png` | `611d98b18a0477caa941bd5cf3393a7fbad1a97cb86415ad3ea91bc80f7b3b0d` |
| `lar-trial-diagnostics.png` | `outputs/lar-training/delivery-trial/diagnostics.png` | `645dd40c6d359a0cfe9237e368ed6770b6b79514dac8a00371fcec186b82f56c` |
| `lar-map-and-test.png` | `outputs/lar-delivery/map-and-test.png` | `b2ce9593af8777412db32c4d6f4eb93c03357d489c4019731792d96e80d1a12e` |

The S1 figures (`docs/images/s1-reconstruction.png`, `s1-initial-gp.png`,
`s1-ivr.png`) and `docs/images/lar-roles.png` are used in place. The IVR picks
in `s1-ivr.png` (θ = −1.0, 0.291, −0.646) match `ivr_trace` in
`outputs/s1/delivery-baseline/study-result.json`; the other S1 images were not
byte-matched against that run's executed notebook.

Numbers on screen come from these saved records (not re-computed by the renderer):

- `outputs/s1/delivery-baseline/study-result.json`: `grid_mae`, `initial_posterior`, `first_acquisition`, `ivr_trace`
- `outputs/s1/delivery-trial/study-result.json`: `grid_mae`; `outputs/proposals/s1-delivery.json`: `config_diff`
- `outputs/proposals/delivery.json`: `config_diff` (`training.n_steps` 30 → 300), rationale (baseline bias/coverage)
- `outputs/lar-delivery/final-report.json`: `selection.reason` (paired baseline/trial validation metrics),
  `selection.best_step`, `selection.test_protocol`, `verification.mae`, `scope`, `uncertainty`
- `outputs/lar-delivery/test-predictions.csv`: per-voxel hits, predictions and 95% intervals

## Phase 04c additions (new files; older assets unchanged)

| Asset | Copied from | SHA-256 |
| --- | --- | --- |
| `lar-04c-mlp-diagnostics.png` | `outputs/lar-training/phase04c-baseline/diagnostics.png` | `12d09c08f7c212a68b07db8dc890d476e54b7a820a4da31f491c1ea4b9f9e557` |
| `lar-04c-field-diagnostics.png` | `outputs/lar-training/phase04c-field/diagnostics.png` | `ba7d884c4d4d469cf3a7f2f16a68035a303e97ac80a229e43c78a6d74c04fcdc` |

04c numbers come from both runs' `training-report.json` (`diagnostics.regions`,
`residual_y_correlation`, `verification.mae`, `best_step`), `docs/evidence/phase04c/comparison.json`
(`winner: null`, 24/24 unstable mixed NLL) and `independent-oracle.json`. The archived phase 04c overview’s scenes 10–11 keep the historical 03b map/test numbers
above, labeled as a separate archived example.

## Natural-voice interaction overview

The video-specific real-pilot plot is rendered from the same saved predictive arrays as
`docs/evidence/real-pilot/real-data-pilot.png`. Rates and saved lower/upper predictive
bounds are multiplied by 1,000 for the video; the canonical tutorial uses percent
(multiplied by 100). No model is retrained and no new evaluation is performed.
The saved nominal 95.45% predictive intervals, including count noise, are retained.

The renderer is `scripts/render_real_pilot_video_plot.py`. Source-file hash, image hash,
unit conversion and arithmetic validation are recorded in
[`lar-real-pilot.provenance.json`](lar-real-pilot.provenance.json). Source arrays are not
published with the video. The graph uses plain labels and omits unused lower margins.

Pilot metrics, fixed cohort, independent counts and replay checks are recorded in
`docs/evidence/real-pilot/`. This is a limited development pilot with different settings
from Ann’s original study; her original numerical results are unavailable. No held-out
test outcomes were evaluated.

## Particle-physics explanatory diagrams

The current renderer draws schematic voxels/sensors, an MLP, photon-input transfer and
illustrative rate/count distributions. These explain the computation; they are not measured
detector geometry, saved posterior histograms or new experimental results. They are labeled
as schematics/illustrations. The real-pilot plot and metrics retain the saved evidence above.
The effective real offset-view configuration and selected photon counts are recorded in
`docs/evidence/video-natural/domain-input-facts.json`. Its best-checkpoint marker is the
actual step 1000 from `model/checkpoints/best/model.json`, not an arbitrary diagram choice.
