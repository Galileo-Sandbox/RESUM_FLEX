# RESUM_FLEX framework overview — transcript

Authored by Claude Opus 5.5 (claude-opus-5-5); phase 04c revision: Claude Opus 5.5 (claude-opus-5-5), separate session. Times are actual narration segment times in `framework-overview.mp4`.

## 0.0s — Overview

- [0.5–5.0s] This is a short tour of RESUM_FLEX, a modular framework for rare-event design in physics simulations.
- [5.4–14.0s] A conditional neural process denoises binary event outcomes, a multi-fidelity Gaussian process fuses cheap and expensive evidence, and integrated variance reduction suggests the next design.
- [14.4–20.3s] Every number and plot comes from saved runs: current phase 04c runs, and clearly labeled historical examples.

## 21.3s — Architecture: A small core, application adapters at the edge

- [21.8–26.3s] The core owns the schemas, the universal encoder, the CNP, the Gaussian process and the optimizer.
- [26.7–31.4s] Applications connect through adapters and presets, and keep their own science, formats and defaults.
- [31.8–37.0s] The core never imports optical code, so the LAr example is a concrete integration, not a universal plugin API.
- [37.4–39.9s] Codex and Claude Code both read the same checkout skills.

## 40.9s — Independent operations: Every operation is explicit

- [41.4–45.0s] Each operation is independent, and is only performed when you explicitly ask for it.
- [45.4–49.5s] Inspection, diagnosis and comparison read saved evidence, and never launch missing runs.
- [49.9–54.5s] A proposal is saved data, not a job; executing it writes a fresh output and preserves the baseline.
- [54.9–59.1s] Dashed arrows are optional: you can stop after any run, and recovery is only for interruptions.

## 60.1s — General minimal example: S1: where should the simulator run next?

- [60.6–64.7s] The general minimal example needs no LAr application. From the checkout, run pixi run demo.
- [65.1–72.1s] The CNP reconstructs event probability on the S1 analytical grid; the saved baseline recorded a mean absolute error of 0.0105.
- [72.4–79.8s] Before active learning, the GP predicted 0.183 at θ ≈ 0.0101, with predictive variance 0.0014.
- [80.2–88.3s] IVR then spent three extra simulations, first at θ = −1, and integrated variance fell from 0.0029 to 0.0022.

## 89.3s — General explicit trial: One saved proposal: a seed sensitivity check

- [89.8–93.6s] A saved proposal changed only the CNP training sampling seed, from zero to one.
- [94.0–99.1s] The repeat recorded a grid error of 0.0138, against 0.0105 for the baseline.
- [99.5–103.2s] That is a sensitivity signal, not a ranking; the analytical grid guided this trial.

## 104.2s — LAr application · preparation: Synthetic optical inputs with fixed roles

- [104.7–109.0s] The LAr example is a synthetic optical study built from pinned framework and application sources.
- [109.4–113.7s] Preparation follows repeated photon records to one binary outcome per photon, and assigns roles.
- [114.1–118.4s] Only development roles reach the provider; reserved test files and manifests are held back.

## 119.3s — LAr application · phase 04c baseline (current): Baseline: MLP with a Bayesian last layer

- [119.8–128.8s] On the integrated source, the research baseline trains a small MLP with a Bayesian last layer on LF events only, predicts eight unlabeled positions, and scores twenty-four HF validation voxels.
- [129.1–134.6s] Sixteen are dense negative-x voxels and eight are sparse positive-x voxels, each with 512 photons.
- [135.0–144.1s] It over-predicted every voxel: mean absolute error 0.311, none inside its 95% interval, and residuals tracked voxel y with correlation −0.973.

## 145.1s — LAr application · phase 04c model choice (current): One model switch, fixed protocol, no winner

- [145.6–152.7s] From that saved evidence, the host chose the other supported model: a neural field with the same Bayesian last layer, to test whether the position-aligned residuals change.
- [153.1–161.4s] It adds sine and cosine features of voxel position, four frequencies up to two cycles per unit, and keeps raw position and every photon input; photon positions are not encoded.
- [161.8–168.8s] Hyperparameters were kept, so only the model changes. The proposal saves the full before-and-after model, evidence and rationale; no config is edited.
- [169.2–179.9s] On explicit request it ran in a fresh folder, with the same preparation, LF training and selection, HF voxels and donors. Mean absolute error was 0.311 for the MLP and 0.290 for the field.
- [180.3–190.8s] Both still over-predicted every voxel and covered none; the y trend stayed, at −0.973 and −0.964. Mixed NLL was unstable in all voxels, so that conclusion is withheld.
- [191.2–197.7s] The comparison declares no winner: one seed each, a fixture that guided the proposal, and both stopped at their last step, possibly undertrained.

## 198.7s — LAr application · recovery: Stage recovery is not optimizer resume

- [199.2–202.9s] If a run is interrupted, pixi run lar-train with --resume performs stage recovery.
- [203.3–209.3s] It verifies saved receipts, skips completed training, and retries later stages, keeping at most three archived retries per stage.
- [209.7–215.5s] It is not optimizer resume: no optimizer or random state is saved, so ambiguous interrupted training fails explicitly.

## 216.5s — LAr application · select and test once: Freeze first, then open the test once

- [217.0–221.6s] Neither phase 04c model has been selected or finalized; their test outcomes remain reserved.
- [221.9–230.2s] A separate archived phase 03b example, a 300-step MLP run, shows the protocol: selection froze step 270 from development evidence alone.
- [230.6–239.3s] Its finalization scored three 512-photon negative-x voxels, excluded three 128-photon positive-x voxels, and left evt_test unused.
- [239.7–247.9s] All three fell inside conditional 95% intervals, with mean absolute error 0.033. That is not a field-model result, and it makes no sparse-region claim.

## 248.9s — LAr application · export and limits: A readable delivery with explicit limits

- [249.4–255.1s] In that archived 03b example, export wrote an HTML report, an eight-position map, and verified provenance.
- [255.5–262.3s] Both studies use synthetic LF support models: not detector qualification, and not a fair comparison to rate models trained on LF2 plus HF.
- [262.7–269.6s] Intervals are conditional; they exclude donor Monte Carlo error, training variability and misspecification, and mixed NLL depends on posterior draws.
- [269.9–275.6s] Test results never steer this study. Any test-informed idea needs a newly documented study with independent confirmation data.

## 276.6s — Recap: Explicit steps, traceable claims

- [277.1–284.6s] Run, inspect, propose, execute, recover, select, finalize once, and export: each step explicit, each claim traceable to saved evidence.
- [285.0–289.1s] Start with the general minimal example, then follow the complete LAr guide on the integrated source.
