# RESUM_FLEX framework overview — transcript

Authored by Claude Opus 5.5 (claude-opus-5-5). Times are actual narration segment times in `framework-overview.mp4`.

## 0.0s — Overview

- [0.5–5.5s] This is a short tour of RESUM_FLEX, a modular framework for rare-event design in physics simulations.
- [5.8–15.2s] A conditional neural process denoises binary event outcomes, a multi-fidelity Gaussian process fuses cheap and expensive evidence, and integrated variance reduction suggests the next design.
- [15.6–19.6s] Every number and plot you will see comes from saved development runs in this checkout.

## 20.6s — Architecture: A small core, application adapters at the edge

- [21.1–26.1s] The core owns the schemas, the universal encoder, the CNP, the Gaussian process and the optimizer.
- [26.5–34.6s] Applications connect through adapters: a preset names a public command and a result location, while the application keeps its own science, formats and defaults.
- [35.0–40.8s] The core never imports optical code, so the LAr example is a concrete integration, not a universal plugin API.
- [41.2–44.0s] Codex and Claude Code both read the same checkout skills.

## 45.0s — Independent operations: Every operation is explicit

- [45.5–49.4s] Each operation is independent, and is only performed when you explicitly ask for it.
- [49.8–54.3s] Inspection, diagnosis and comparison read saved evidence, and never launch missing runs.
- [54.7–59.8s] A proposal is saved data, not a job; executing it writes a fresh output and preserves the baseline.
- [60.2–64.7s] Dashed arrows are optional: you can stop after any run, and recovery is only for interruptions.

## 65.7s — General minimal example: S1: where should the simulator run next?

- [66.2–70.8s] The general minimal example needs no LAr application. From the checkout, run pixi run demo.
- [71.2–78.8s] The CNP reconstructs event probability on the S1 analytical grid; the saved baseline recorded a mean absolute error of 0.0105.
- [79.2–87.2s] Before active learning, the GP predicted 0.183 at θ ≈ 0.0101, with predictive variance 0.0014.
- [87.6–96.4s] IVR then spent three extra simulations, first at θ = −1, and integrated variance fell from 0.0029 to 0.0022.

## 97.4s — General explicit trial: One saved proposal: a seed sensitivity check

- [97.9–102.1s] A saved proposal changed only the CNP training sampling seed, from zero to one.
- [102.5–108.1s] The repeat recorded a grid error of 0.0138, against 0.0105 for the baseline.
- [108.4–115.0s] That spread is a sensitivity signal, not a ranking: one repeat cannot establish robustness, and the analytical grid guided this trial.

## 115.9s — LAr application · preparation: Synthetic optical inputs with fixed roles

- [116.4–121.2s] The LAr example is a synthetic optical study built from pinned framework and application sources.
- [121.5–126.2s] Preparation follows repeated photon records to one binary outcome per photon, and assigns roles.
- [126.6–131.3s] Only development roles reach the provider; reserved test files and manifests are held back.

## 132.3s — LAr application · baseline: Baseline: train, predict, score HF validation

- [132.8–139.8s] The research baseline trains a small LF support model, predicts eight unlabeled positions, and scores twenty-four HF validation voxels.
- [140.2–146.1s] Sixteen are dense negative-x voxels and eight are sparse positive-x voxels, each with 512 photons.
- [146.5–153.4s] The saved baseline over-predicted everywhere: mean absolute error 0.311, and no voxel inside its 95% interval.

## 154.4s — LAr application · diagnose, propose, trial, compare: A bounded follow-up, run on request

- [154.9–159.8s] Diagnosis read those residuals, and a saved proposal raised training from 30 to 300 steps.
- [160.2–165.3s] Only after an explicit request did the trial run, in a fresh folder that inherits the baseline preparation.
- [165.7–177.4s] On identical voxels and scoring, mean absolute error was 0.040, bias was −0.015 dense and −0.050 sparse, and coverage was 14 of 16 and 7 of 8.
- [177.8–184.0s] The comparison tool declares no winner. This is one seed, and validation guided the proposal, so the change is exploratory.

## 185.0s — LAr application · recovery: Stage recovery is not optimizer resume

- [185.5–189.5s] If a run is interrupted, pixi run lar-train with --resume performs stage recovery.
- [189.8–196.4s] It verifies saved receipts, skips completed training, and retries later stages, keeping at most three archived retries per stage.
- [196.8–205.2s] It is not optimizer resume: checkpoints hold weights and posterior state but no optimizer or random state, so ambiguous interrupted training fails explicitly.

## 206.1s — LAr application · select and test once: Freeze first, then open the test once

- [206.6–213.5s] Selection froze the trial's best checkpoint, step 270, from development evidence alone, without reading test outcomes.
- [213.9–217.6s] Finalization then opened the predeclared HF test cohort exactly once.
- [218.0–227.0s] Three 512-photon negative-x voxels were scored; three 128-photon positive-x voxels were excluded, and evt_test stayed unused.
- [227.4–235.8s] All three observed fractions fell inside their conditional 95% intervals, with mean absolute error 0.033. Nothing is claimed for the sparse region.

## 236.7s — LAr application · export and limits: A readable delivery with explicit limits

- [237.2–242.4s] Export wrote a readable delivery: an HTML report, an eight-position map, and verified provenance.
- [242.8–249.8s] This is a synthetic LF support model: not detector qualification, and not a fair comparison to rate models trained on LF2 plus HF.
- [250.2–255.9s] Its intervals are conditional; they exclude donor Monte Carlo error, training variability and model misspecification.
- [256.2–262.4s] Test results never steer this study. Any test-informed idea needs a newly documented study with independent confirmation data.

## 263.4s — Recap: Explicit steps, traceable claims

- [263.9–272.2s] Run, inspect, propose, execute, recover, select, finalize once, and export: each step explicit, each claim traceable to saved evidence.
- [272.6–276.1s] Start with the general minimal example, then follow the complete LAr guide.
