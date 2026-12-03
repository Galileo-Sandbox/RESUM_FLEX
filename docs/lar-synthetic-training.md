# Train a synthetic LAr model and check its validation score

For new runs against the integrated framework, append `--framework-source integrated`
to `lar-demo`, `lar-train` or `lar-research` (recommended). Existing commands below
retain the historical pinned mode used by the saved figures and overview video.
Trials inherit their baseline's source; recovery and finalization use saved identity.
See [runtime source modes](framework-integration.md).

Run a small CPU model through Ann's pinned framework and optical application:

```bash
pixi run lar-train
```

Start at the checkout root with Git and Pixi installed. No optical data access or
configuration edits are required. The first run downloads the pinned sources and
runtime; later runs reuse that runtime. Allow up to ten minutes. Every invocation
creates a fresh folder under `outputs/lar-training/` and prints the executed
notebook and report paths. See the [plotted tutorial](../notebooks/lar_synthetic_training.ipynb).

![Actual development HF validation snapshot](images/lar-validation.png)

The figure is a recorded development snapshot (d1eedc0 plus implementation
changes), not final-head acceptance. The executable notebook regenerates it.
The observed counts were 137/512 and 145/512; the short model predicted
fractions near 0.49. These poor predictions are retained without tuning.

This is an execution and arithmetic demonstration. Its default HF score covers
**two voxels**, so it does not establish model quality, uncertainty calibration,
or real detector performance. Test outcomes remain reserved.

To reuse a completed [preparation](lar-synthetic-preparation.md), pass its exact
folder. Reuse checks raw development hashes and prepared features and leaves the
original artifacts unchanged:

```bash
pixi run lar-train --prepared-run outputs/lar/MY_PREPARATION
```

Replace `MY_PREPARATION` with the actual folder printed by `pixi run lar-demo`.
Without `--prepared-run`, training prepares fresh inputs inside its own run folder
using the unchanged preparation defaults. For a chosen fresh destination, append
`--output-dir outputs/lar-training/MY_NEW_RUN`. An existing destination is an error;
partial outputs are preserved. Explicit stage recovery is documented in
[the recovery guide](study-recovery.md); partial optimizer resume is unsupported. Run one operation
at a time per checkout because the runtime environment is shared.

Ask Codex or Claude Code:

> Train the bundled synthetic LAr baseline, predict the unlabeled inputs and score
> HF validation. Explain the per-voxel counts and verified score, with artifact references.

For an existing result:

> Inspect the latest completed LAr training run only. Explain its HF validation
> count NLL and what the result cannot establish. Do not run anything new.

Both hosts share `.agents/skills/train-lar-study`. The read-only latest helper is
`python3 scripts/study_presets.py latest --preset lar-training` (Python 3.11+).
An explicit historical path takes precedence. `lar` still means preparation;
`lar-training` means training through HF validation. Inspecting a preparation
never silently starts training.

## What actually runs

The launcher keeps application imports in an isolated runtime; the general S1
demo remains independent. Source pins are recorded in
[config.toml](../examples/lar_synthetic/config.toml): framework
`b185b97dceb8158513a74b1c1b17fe7821f3cfed`, application
`31ee07fbc516222dea0e49050a208daa115321de`. The framework lock supplies the base
runtime; application additions are resolved under those constraints and their
installed versions are saved. This is not a fully locked combined environment.

| Stage | Actual producer | Input and purpose |
|---|---|---|
| Prepare or reuse | `legend_optical_map_ml` provider | Development-only event cache and absolute-position view |
| Train | `python -m core.surrogates train train.yaml` | LF `evt_train`; choose checkpoint on LF `evt_validation` |
| Predict | `python -m core.surrogates predict model/checkpoints/best VIEW rate_unlabeled --fidelity lf` | Own-photon inputs, no outcome labels |
| Score | `python -m core.surrogates score score.yaml` | Best checkpoint, equal-count HF validation subset, other-voxel photons |
| Report | `python -m legend_optical_map_ml.benchmark benchmark.yaml` | Read actual score artifacts and produce the application benchmark report |

The table shows the commands executed in the isolated run directory, not extra
setup commands to run in the framework checkout. Exact absolute commands and
return codes are saved under `training-report.json → commands`. Each stage has a
separate log. A failed notebook has `.failed.ipynb` in its name; only a successful
notebook followed by source integrity checks sets report `status` to `complete`.

The [training config](../examples/lar_synthetic/training.yaml) specifies a small
multilayer perceptron: hidden layers `[16, 16]`, 30 optimizer steps, 4 voxels and
16 photons per step, training seed 0. A Bayesian last layer fits uncertainty after
training, with prior precision 1 and 128 draws, seed 0. All computation uses CPU
and one thread. The best checkpoint is selected by LF binary log loss; the actual
history and chosen step are saved. A short run can be inaccurate or poorly
calibrated. No score improvement is required.

This is a **support-model baseline**, trained on `evt_train/lf` only. Ann's
benchmark protocol gives rate models LF2 plus HF training data. Their scores are
not a fair model comparison with this demonstration. The unlabeled LF predictions
are saved for inspection; no Gaussian process runs here. For explicit
follow-ups and compatible saved comparisons, use the separate
[research workflow](lar-study-comparison.md).

## Photons, features and donor scoring

One emitted photon is one event. A positive label means at least one detection in
any channel. Repeated detector records for the same event count only once. Inputs
are normalized voxel-centre coordinates, absolute photon emission coordinates
and momentum components. The centre and absolute position overlap in information;
the application owns that representation. Normalization is fitted on LF training
only. The synthetic detection probability varies with absolute emission y;
momentum is an irrelevant input in this fixture. This is not calibrated physics.

The preparation has HF validation photon counts 512, 512 and 128. Donor scoring
requires equal counts. Before model results are available, the workflow selects
the largest group of equal declared counts; ties prefer the larger count. The
result is two negative-x voxels with 512 photons each. The positive-x voxel with
128 photons is excluded. **This score says nothing about the sparse positive-x
region.** The original preparation remains intact. `scoring_selection` records
included/excluded paths, the selection rule and the derived view hashes.

Each target uses another scored voxel's photons; with two voxels they necessarily
swap, regardless of the recorded donor seed 0. The real provider shifts absolute
emission positions into the target voxel while preserving momentum. The fixture
uses full cubes with uniform offsets and isotropic directions, without detector
cuts. These assumptions matter for donor transfer.

The prediction averages over a finite donor sample. Its Monte Carlo error is
unquantified here and not included in last-layer uncertainty. The pinned scorer
uses a binomial count mixture; the generator has photon-specific probabilities.
Keep this scoring convention distinct from an exact per-photon generative likelihood.

## Follow one number from raw input to the score

The executed notebook prints each voxel's unique detections / photons, predicted
fraction, standard deviation and z score, and shows `validation.png`. These rows
are more useful than a two-point correlation or coverage percentage. At this
sample size, neither is a meaningful estimate of model quality.

| Saved quantity | Meaning |
|---|---|
| `_prediction.npz → mean_probability` | Average probability using trained network weights |
| `_prediction.npz → probability_draws` | Last-layer probability draws, one column per voxel |
| `_predictive.npz → mean` | Monte Carlo mean of binomial count fractions sampled from those draws |
| `score.json → predictive_nll` | Negative log of the binomial count mass averaged over probability draws, then averaged over voxels |
| `score.json → plugin_count_nll` | Binomial count NLL at the trained-weight mean probability |
| `benchmark.json → models[0].scores.count_nll` | Binomial count NLL at the saved predictive fraction mean |

With one model, the benchmark’s `delta_nll` is zero by construction. Its `bias`
is mean predicted / mean observed minus one; the scorer’s `mean_bias` is the
mean predicted-minus-observed fraction. Do not compare these as the same quantity.

All NLLs use natural logarithms (nats), equally weighted per voxel. They are count
probability masses, not continuous probability densities. The independent checker
uses raw unique event counts and saved probability draws with scalar log-gamma
arithmetic; it does not call the production scorer. It also checks the benchmark's
MAE and RMSE against those raw fractions. Agreement tolerance is `1e-9` absolute.

For example, with one hit out of two photons and equally weighted probability
draws 0.25 and 0.5, the mixture assigns `(0.375 + 0.5)/2 = 0.4375` to that count.
Its NLL is `-log(0.4375) ≈ 0.82668`. This arithmetic example is not a measured result;
the notebook and `verification` contain the actual run's values.

## Saved evidence and supported boundary

`training-report.json` records source imports/revisions, authored source hashes,
generation seed, configuration hashes, input hashes, original preparation identity,
selected HF files and donor indices, commands, verified scores and artifact hashes.
The original data/view/cache fingerprint is checked before and after the run.
Checkpoints and weights are under `model/checkpoints`; history is `model/history.json`.
Unlabeled predictions are `model/inference/best/rate_unlabeled_lf.npz`.
HF arrays are under `score/`; the application's table and figure are under `benchmark/`.
Do not move the original preparation or runtime while inspecting a checkpoint that
references their absolute paths. Saved JSON and NPZ evidence remains readable
without executing a notebook.

The [3:51 preparation overview](media/lar-preparation-overview.md) remains historical
and preparation-only. Use the [complete LAr tutorial](lar-complete-example.md) for
recovery, frozen selection, explicit final test evaluation and map/report export,
and the [four-episode video series](media/series/README.md) for the full release (the earlier
[framework overview](media/framework-overview.md) is historical).
