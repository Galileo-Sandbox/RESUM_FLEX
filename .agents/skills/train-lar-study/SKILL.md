---
name: train-lar-study
description: Train the bundled synthetic LAr baseline, predict unlabeled inputs and score HF validation, or inspect those saved results. Use for LAr model training and validation requests; preparation alone belongs to prepare-lar-study. For follow-up requests use the independent proposal and execution skills; final evaluation belongs to finalize-study.
---

# Train or inspect the synthetic LAr baseline

Read `docs/lar-synthetic-training.md` for commands and score meanings. The
`lar-training` preset owns the public command; `examples/lar_synthetic/training.yaml`
owns model settings, and `config.toml` retains preparation defaults and source pins.

For new runs, recommend the integrated framework with `--framework-source integrated`;
read `docs/framework-integration.md` for source identity and limits. The application
stays pinned. Commands without this flag preserve the historical pinned mode shown
in the overview. A reused preparation or trial inherits its recorded source; never
substitute today's source when recovering or inspecting a historical run.
The bundled LAr baseline uses MLP with a Bayesian last layer. The research trial
and selection paths also support the native Fourier-theta field with a Bayesian
last layer; see `docs/lar-study-comparison.md`. Generic GP/model-family availability
does not expand the supported trial or finalization protocol.

For a comparison-ready baseline, use `pixi run lar-research` and read
`docs/lar-study-comparison.md`: this explicit preset scores 24 disjoint HF voxels.
It leaves the preparation-only and two-voxel training defaults unchanged.
For diagnosis/comparison/proposal/explicit follow-up execution, use the adjacent
independent skills and that tutorial; do not launch training for an inspection.

For an authorized new training run, execute `pixi run lar-train` from the checkout
root. It prepares fresh bundled development inputs and runs the real pinned CPU
training, prediction, scoring and benchmark commands. If the user supplies a
completed preparation folder, append `--prepared-run PATH` to reuse it unchanged.
An explicit `--output-dir PATH` must be new. Quote each path as one argument.
Do not edit scientific defaults or substitute another runtime/provider.
Allow up to ten minutes, polling background execution if needed. An interrupted or failed run is partial evidence. For an explicit recovery request,
read `docs/study-recovery.md` and use `recover-study-run`; do not silently repeat
completed training or claim partial optimizer resume.

For inspection only, do not run Pixi, train, score, execute a notebook, install
packages or modify artifacts. Read the explicit folder's `training-report.json`.
For the latest completed training result use the read-only helper
`python3 scripts/study_presets.py latest --preset lar-training`, then read the
adjacent report. Apply `inspect-study-run` evidence rules without routing back
here recursively. A preparation report is not a training result: identify its
stage and missing evidence instead of training implicitly.

Check `status == complete`, stage, command return codes and recorded identity.
Use that run's config and data identities, never today's defaults. Cite exact
artifact paths and fields. Explain:

- `best_step`: selected on LF event validation; HF scoring did not choose it.
- `unlabeled_predictions`: own-photon predictions, with no labels or scores.
- `per_voxel`: raw unique detections / photons, donor file, trained-weight
  probability, predictive fraction mean / standard deviation and z.
- `verification`: independently checked mixture count NLL, trained-weight
  plug-in NLL, application benchmark count NLL, MAE and RMSE. These NLLs differ;
  use the tutorial's definitions rather than calling all of them “the score”.
  With one model, benchmark `delta_nll` is zero by construction. Define bias
  before citing it: benchmark `bias` is a ratio minus one, whereas scorer
  `mean_bias` is a mean predicted-minus-observed fraction.
- `scoring_selection`: exact included/excluded files and view hashes. With the
  default two scored voxels, donors must swap. Correlation and coverage are not
  meaningful quality estimates, and the sparse positive-x voxel is not scored.

The model trains on `evt_train/lf` only. Do not present this as a fair comparison
with rate models trained on LF2 plus HF. The demonstration proves execution and
arithmetic, not detector realism or model quality. Do not infer improvement.
Donor Monte Carlo error is unquantified and absent from last-layer uncertainty.
Reserved test outcomes must never be opened, hashed, passed to a provider or
scored. No GP or final test evaluation runs here. Independent saved comparison and explicit
follow-ups are documented in `docs/lar-study-comparison.md`.

Integrity checks must respect reserved data too: hashing opens file contents.
Do not recursively list or hash a whole run/input tree that may contain reserved
test files. Use the application's development-only integrity helper or an
explicit allow-list of recorded development artifacts. Do not use blanket
`find`, `rglob`, or checksum commands across reserved directories. For bundled
LAr, `studies.py fingerprint RUN` excludes reserved directories before traversal;
`diagnose` and `compare` already verify development evidence without test access.
