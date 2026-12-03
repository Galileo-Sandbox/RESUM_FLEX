# A complete synthetic LAr study

For new runs against the integrated framework, append `--framework-source integrated`
to `lar-demo`, `lar-train` or `lar-research` (recommended). The baseline below uses
that mode. Commands without the flag retain the historical pin; historical figures
and the archived overview keep their original provenance.
Trials inherit their baseline's source; recovery and finalization use saved identity.
See [runtime source modes](framework-integration.md).

Start in this Git checkout on Linux or macOS with Pixi installed. No detector-data access, GPU,
cluster account or config editing is required. The isolated runtime fetches
Ann's historical pinned framework and application when no source flag is given. Allow up to ten minutes per CPU command on first setup.
Run one mutating LAr command at a time in a checkout.

![LAr operations and boundaries](figures/lar-lifecycle.svg)

## 1. Run and inspect a baseline

```bash
pixi run lar-research --framework-source integrated --output-dir outputs/lar-training/baseline
```

Open the printed executed notebook. The run generates synthetic LH5 inputs,
prepares development views, trains a small LF support model, selects its best
checkpoint on LF validation, predicts eight unlabeled positions, and scores
24 HF validation voxels (16 negative-x, eight positive-x, 512 photons each).
Test inputs remain outside the provider. The separate `pixi run lar-demo` command
is useful if preparation and sampling are all you want.

![Actual development baseline residuals](images/lar-research-diagnostics.png)

Read [the preparation example](lar-synthetic-preparation.md) to follow a photon
from repeated detector records to one binary outcome. Read [the training
example](lar-synthetic-training.md) for the actual provider, features, count-score
arithmetic and uncertainty limits. The two-voxel `lar-train` default remains a
small arithmetic demonstration; use `lar-research` for this research loop.

## 2. Diagnose, propose, then explicitly execute

Ask Codex or Claude Code from the checkout root:

> Diagnose outputs/lar-training/baseline from saved validation evidence. Propose
> one bounded follow-up with a rationale and config diff; save it outside the run.
> Do not execute it yet, and do not read reserved test outcomes.

Both hosts discover the same maintained skills through `.agents/skills` and
`.claude/skills`. The [comparison tutorial](lar-study-comparison.md) supplies
exact read-only diagnosis/comparison and proposal commands, score definitions,
and compatibility rules. A concrete sampling-seed repeat is:

```bash
python3 examples/lar_synthetic/trials.py outputs/lar-training/baseline \
  --change training.seed=1 --field diagnostics.regions \
  --rationale 'Check whether the observed regional residual pattern persists under another training seed; one repeat cannot establish robustness.' \
  --output outputs/proposals/lar-seed1.json
```

Then explicitly request execution, or run:

```bash
pixi run lar-train --proposal outputs/proposals/lar-seed1.json --output-dir outputs/lar-training/trial
python3 examples/lar_synthetic/studies.py compare outputs/lar-training/baseline outputs/lar-training/trial
```

A proposal is data, not a job submission. A trial inherits the baseline's actual
preparation and recorded config, applies only the declared change, and preserves
the baseline. Comparison alone runs no model. It checks data, roles, ordered
voxel/count identities, donors, normalization, scoring draws, source and runtime
compatibility. It reports descriptive differences, never a quality winner.
Validation used to choose a follow-up is exploratory, not independent confirmation.

### Historical hyperparameter example

The recorded baseline was still improving on LF validation at its 30-step budget.
The demonstrated proposal tested a longer training budget; it did not use final
test results. Instead of the seed-repeat proposal above, that question can be
recorded explicitly as:

```bash
python3 examples/lar_synthetic/trials.py outputs/lar-training/baseline \
  --change training.n_steps=300 --field diagnostics.regions \
  --rationale 'Test whether the regional validation residuals reflect the short training budget; validation-guided follow-up is exploratory.' \
  --output outputs/proposals/lar-steps300.json
pixi run lar-train --proposal outputs/proposals/lar-steps300.json --output-dir outputs/lar-training/trial
```

Choose one proposal for the fresh `trial` path. This historical example records
the actual 30→300-step development run; its result is not a promise for other studies.
The [saved proposal and source evidence](evidence/phase03b/lar-proposal.json)
retain the original `delivery-baseline` and `delivery-trial` names.

For model choice, ask the host to choose between MLP/BLL and Fourier-field/BLL from
the saved evidence, or use `trials.py BASELINE --model field` with the required
evidence/rationale/output arguments in the [comparison tutorial](lar-study-comparison.md).
Both use the same LF exposure and HF donor protocol. The proposal records the full
model diff; explicit execution needs no YAML editing. Unsupported direct rate-model
families are not silently substituted.

## 3. Recover completed work if interrupted

```bash
pixi run lar-train --resume outputs/lar-training/trial
```

Recovery verifies receipts and skips finished training. It does not restore a
partial optimizer or RNG state. Ambiguous interrupted training fails explicitly;
interrupted prediction, score and benchmark subprocess outputs are archived,
with at most three retries per subprocess stage. Notebook/report verification
can be repeated after all scientific stages finish. See [the recovery guide](study-recovery.md)
for a deliberate interruption exercise and precise failure boundaries.

## 4. Freeze, explicitly finalize, and open the report

After reviewing validation evidence, choose the run you intend to deliver:

```bash
pixi run lar-select outputs/lar-training/trial --reason 'Deliver this validation-reviewed candidate as a synthetic workflow demonstration.'
pixi run lar-finalize outputs/lar-training/trial
pixi run study-export lar outputs/lar-training/trial --output-dir outputs/lar-delivery
```

Selection reads no test outcomes. Finalization opens only the predeclared final
HF cohort, consumes one attempt, independently verifies counts and scores, and
prints an HTML report. Open `outputs/lar-delivery/report.html` and `map.csv`.
The [finalization guide](study-finalization.md) explains why three 512-photon
negative-x test voxels are scored and three 128-photon positive-x voxels are
excluded. The final test says nothing about the sparse region; `evt_test` is unused.

![Actual final map and held-out observations](images/lar-final-map.png)

This is a sampled eight-position map from an LF support model. It is not detector
qualification, a continuous field map, or a fair comparison to models trained on
LF2 plus HF. Test results never feed back into this study's exploration loop.
For new test-informed research, document a new study and independent confirmation.

The [four-episode video series](media/series/README.md) covers both examples; the earlier single
[framework overview](media/framework-overview.md) remains as a historical video.
The [verification guide](release-verification.md) maps commands and video claims
to actual artifacts and records the supported boundaries.
