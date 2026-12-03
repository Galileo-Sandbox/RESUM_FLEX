# Diagnose a LAr run and try one follow-up

This synthetic example runs real CPU training and scoring through the pinned
optical application. It demonstrates a research workflow, not detector quality.
Use the setup in [the training tutorial](lar-synthetic-training.md). From the
checkout root, one command prepares and trains a comparison baseline:

```bash
pixi run lar-research --framework-source integrated --output-dir outputs/lar-training/baseline
```

The explicit `lar-research` preset uses generation seed 20261203 and 24 disjoint
HF validation voxels: 16 in negative x, 8 in positive x, with 512 photons each.
All are eligible as donors. LF training still samples the positive-x region
sparsely. `lar-demo` and `lar-train` retain their original defaults; the latter's
two scored voxels cannot support model ranking. Scientific settings live in
`examples/lar_synthetic/research.toml` and `training.yaml`.

Training uses LF `evt_train`, checkpoint selection uses LF `evt_validation`, and
comparison uses HF `rate_validation`. Reserved test outcomes are never read or
hashed. Every trial reuses the baseline's completed preparation unchanged.

## Read saved evidence independently

These commands use Python 3.11+ and only the standard library. They install
nothing, do not launch training, and do not write to the runs:

```bash
python3 examples/lar_synthetic/studies.py diagnose outputs/lar-training/baseline
python3 examples/lar_synthetic/studies.py compare outputs/lar-training/baseline outputs/lar-training/trial
```

For before/after integrity checks use
`python3 examples/lar_synthetic/studies.py fingerprint RUN`, which prunes reserved
directories before traversal. Never use blanket `find`, recursive globbing or
checksums over a whole run: hashing also reads reserved outcomes.

Run the second command after creating the trial below. For a fresh host, ask:
“Diagnose this saved LAr baseline. Explain residuals and uncertainty by region.”
Or: “Compare these two saved runs; do not train anything.” The shared diagnosis
and comparison skills are independent entry points.

Open `lar_synthetic_training.executed.ipynb` for the actual plot notebook,
`diagnostics.png` for residuals and 95% predictive intervals, and
`training-report.json` for exact numbers. Positive residual means prediction
minus observed detection fraction. Region reports give coverage as a numerator
and denominator; 16 and 8 voxels remain small samples. Look for trends along y
as well as differences across x regions. The small baseline can be badly biased
and overconfident: increasing posterior draws alone cannot repair that fit.

The predictive bands combine last-layer uncertainty and binomial count noise.
They exclude donor sampling error, non-final network weight uncertainty,
training-seed variability and model misspecification. Donors are other voxels'
photon inputs shifted to each target; assignments may reuse donors and cross
regions. Saved evidence records those assignments and region counts.

There are three different count NLLs (lower is better descriptively):

- `predictive_nll`: average across voxels of **−log(mean over draws of
  Binomial(hits | photons, probability))**. This is a mixed count probability
  mass, not a probability density or the average of individual draw NLLs.
- `plugin_count_nll`: binomial count NLL using the trained weights' probability.
- `count_nll`: application benchmark NLL using the sampled predictive fraction
  mean. That mean has its own Monte Carlo noise.

For every voxel we save prefix and half-draw NLLs, the largest likelihood share,
and effective likelihood draws: `(sum weights)^2 / sum(weights^2)`. This measures
how concentrated the count likelihood is, not the number of validation points.
A voxel is flagged if effective draws are below 10, the largest share exceeds
0.5, or the halves differ by more than 0.5 nats. All voxels stay in the report.
If either run has a flag, the mixed-NLL conclusion is withheld. Passing these
checks is not proof of convergence. Comparisons always return `winner: null`.

Comparison rejects changed volume/generation, preparation or split evidence,
ordered validation IDs/counts, normalization, donor assignments, scoring measure,
draw count/seed, fixed training protocol, runtime or source fingerprints. Current
checks deliberately require the **same completed preparation**, not independently
regenerated data that merely look similar. Older runs remain inspectable, but
missing diagnostic evidence prevents ranking. Report and artifact checksums
detect accidental edits; they are not signatures against deliberate tampering.
The conservative source check includes notebook files and their embedded snapshots:
refreshing one invalidates old proposals for execution, even if the scientific
code is unchanged. Saved comparisons still use each run’s recorded fingerprints.
Old proposals and frozen selections require their original source checkout for
execution/finalization; adding model choice does not migrate historical identities.

## Propose first; execute only when requested

Ask the host: “Using this baseline's validation evidence, propose one bounded
model-setting or seed follow-up. Save the rationale and exact config diff; do
not execute it.” The host chooses the question and change from the saved
results. This concrete seed-repeat example investigates training variability:

```bash
python3 examples/lar_synthetic/trials.py outputs/lar-training/baseline \
  --change training.seed=1 \
  --field diagnostics.regions \
  --rationale 'Repeat the training seed to check whether the observed regional residual pattern persists; one repeat cannot establish robustness.' \
  --output outputs/proposals/lar-seed1.json
```

The helper saves the baseline/report hash, cited field and value, rationale,
and before/after config diff. It does not choose a trial or launch training.
Proposals must be outside run directories; existing files are never overwritten.
Supported changes are training seed (0..2³¹−1), learning rate (0.0001..0.01),
steps (10..300, a multiple of the fixed evaluation interval), or one/two hidden
layers of 1..64 units. Model choices are `mlp` and `field`, both with BLL. The field
adds fixed sinusoidal features of voxel position theta while retaining raw theta
and every photon input. Model switches retain widths, dropout and BLL settings;
simultaneous hyperparameter changes are rejected. Scoring seeds/draws, data roles, validation selection and test access
cannot be changed. Trial chaining is not supported here.

To ask the host to choose a model, use: “Inspect the baseline's development evidence.
Choose a supported alternative model and explain what question it tests. Save the
proposal, without executing it.” For an MLP baseline the alternate choice is:

```bash
python3 examples/lar_synthetic/trials.py outputs/lar-training/baseline \
  --model field --field diagnostics.regions \
  --rationale 'Test whether sinusoidal voxel-position features change the observed regional residuals under the same LF exposure; this validation-guided comparison is exploratory.' \
  --output outputs/proposals/lar-field.json
```

`--field` names the evidence path; `--model field` chooses the neural field. The
helper checks the complete model diff against the baseline's installed native schema
without training or installing dependencies. Model-switch proposal creation needs
that recorded runtime; read-only saved diagnosis/comparison stays standard-library-only.
Use `lar-train --proposal outputs/proposals/lar-field.json --output-dir NEW_RUN`
only after an execution request. No user config editing is required.
The same native train/predict/score/benchmark commands serve both models. Direct GP
rate models and other unqualified families are rejected; see
[the supported boundaries](framework-integration.md#supported-study-choices).

Then explicitly request: “Execute `outputs/proposals/lar-seed1.json` into a fresh
trial directory and compare it with the baseline.” The authorized command is:

```bash
pixi run lar-train --proposal outputs/proposals/lar-seed1.json --output-dir outputs/lar-training/trial
python3 examples/lar_synthetic/studies.py compare outputs/lar-training/baseline outputs/lar-training/trial
```

Execution validates lineage and source/config hashes before launching. It copies
the recorded parent configs, applies only the requested diff, saves the proposal
and its hash in the new run, and checks that baseline evidence remains intact.
Existing output directories fail before training. Failures retain partial logs
and never count as completed runs. Check `proposal`, `resolved_training`, `rng`
and `commands` in the child report for what actually ran.

Neither a proposal nor a comparison request authorizes training. One pair cannot
separate general performance from seed variability; changing several settings
also confounds their effects. Once validation guides a proposal, results on that
same validation fixture are exploratory, not independent confirmation. No
improvement is required. Use the [complete tutorial](lar-complete-example.md) for stage recovery, frozen
selection, explicitly requested held-out test evaluation and map/report export.
The existing preparation video remains historical; the
[four-episode video series](media/series/README.md) covers the release; the earlier
[framework overview](media/framework-overview.md) is historical.

## Recorded example, not a performance claim

These are actual development-cycle plots. The 30-step baseline overpredicts;
the host proposed 300 steps from saved validation evidence. The trial selected
step 270 on LF validation. Both use the same HF fixture and donor assignment.
The baseline's mixed NLL is unstable in all 24 voxels, so no mixed-NLL winner is
reported. This example illustrates diagnosis and lineage, not detector quality.
Your run's report and executed notebook are the authoritative result.

![Baseline residuals and conditional predictive intervals](images/lar-research-diagnostics.png)

![Actual follow-up residuals and conditional predictive intervals](images/lar-trial-diagnostics.png)
