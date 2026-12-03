# Run a small real LAr study and check its reproducibility

This example prepares real collaborator data, trains an LF-only MLP, predicts eight
input-only voxels, scores 32 HF development voxels, and repeats training and scoring
in fresh directories. It uses the external application's reader and the integrated
framework's native commands. It does not reproduce Ann's completed benchmark: its
reference outputs have not been shared.

## Start the example

You need access to the configured NERSC dataset, a current SSH certificate, and
`ssh`, `scp` and `rsync` on your local machine. Training runs locally on CPU, not on
a NERSC login node. The selected raw files occupy about 22 MiB.

If your current username or existing SSH configuration already works with
NERSC, start directly:

```bash
pixi run lar-real-pilot
```

If your NERSC username differs, use `--host yourname@perlmutter.nersc.gov`, or
save that value once as `ssh_host` in `examples/lar_real/config.toml`. The default
identity file is `~/.ssh/nersc`; save a different `ssh_identity` there if needed.

The command prepares an isolated runtime, downloads the selected development files,
and prints the new result directory. Every run gets a fresh timestamped output.
Keep the default configuration file's other settings; this example supports the
Sofia negative-x volume declared in the pinned application. Changing `remote_root`
to a different volume is not a supported dataset-selection interface.

For another execution using the same downloaded data:

```bash
pixi run lar-real-pilot --offline
```

The offline option skips data transfer. On its first use the application checkout
and scientific environment must already be available; installing missing runtime
packages may still require network access. Each run automatically performs one
fresh training/scoring replay and checks every prediction and predictive array for
exact equality in that environment. This is not a cross-platform guarantee.

If the command reports an authentication or file-access error, renew your SSH
certificate or request the named file's access. A failed output directory is kept
for diagnosis; retry into a fresh output directory. The command does not resume a
partially completed model.

## Ask your coding agent

A suggested prompt is:

> Run the real LAr development pilot, explain its results against the constant
> baseline, and verify the counts and metrics, then replay it identically. Keep the final test data reserved.

The shared `run-lar-real-pilot` skill handles this request in Codex or Claude Code.
The generic `run-study` skill routes the `lar-real` preset to it; this is a skill
selection name, not a `--preset` flag for the command.

The agent runs `pixi run lar-real-pilot`, reads `verification.json`,
`score/score.json` and `replay-verification.json`, and explains
`real-data-pilot.png`. It should report a poor model honestly and avoid using HF
validation to silently change the declared experiment. An English translation of the actual request that initiated the recorded pilot
is: “Assign an agent to test performance on the real data”.
The suggested English prompt above is not a fabricated execution transcript.

## What happens to the data

```mermaid
flowchart LR
    A[Original manifest metadata] --> B[Reconstruct original split]
    B --> C[Exclude reserved positions]
    C --> D[Select fixed development cohort]
    D --> E[Download selected LH5 files]
    E --> F[Prepare and train]
    F --> G[Predict and score HF validation]
    G --> H[Recount and replay]
```

The application is pinned to `31ee07fbc516222dea0e49050a208daa115321de`.
The original `data.yaml` manifest order and split seed 42 are used on the complete
metadata before any subset is selected. Positions assigned to reserved test are
also excluded from development candidates, protecting against cross-manifest
coordinate overlap. Selection seed 20261202 chooses 64 LF training voxels,
16 LF checkpoint-validation voxels, eight LF input-prediction voxels and 32 HF
validation voxels. No reserved raw file is downloaded or evaluated. Ann's saved
split receipt is not available; this reconstructs the declared split algorithm.

The effective real-pilot view uses Cartesian voxel-centre coordinates, photon
emission offsets from that centre, and Cartesian momentum components. This is the
prepared root view; the synthetic training example instead uses an absolute-position
view. Features are standardized using training data only. When scoring a target
voxel, the provider reuses another voxel's emission offsets and momenta with the
target centre; target detection labels are used only to score the prediction.
In this selected cohort, each LF voxel contains 1,500 simulated photons and each
HF validation voxel contains 5,000. These counts describe this pilot, not a universal
meaning of the LF and HF labels.

Training uses [32,32] hidden widths, 1000 steps, learning rate 0.001, batch size 8,
256 sampled photons per voxel, and seed 0. The checkpoint is selected every 100
steps using LF validation Bernoulli log loss. The Bayesian last layer uses fixed
prior precision 1.0, 1024 draws and seed 0. HF scoring transfers photon inputs from
other HF validation voxels, with donor seed 0 and no self donor. All scored voxels
have 5000 photons. Final evaluation is not part of this example.

These settings are deliberately smaller than Ann's rate-model benchmark. Her
primary benchmark trains on LF2 plus HF training data, uses larger networks and
an evidence-fitted last-layer prior. The pinned framework cannot load the newer
cosine `lr_schedule` in her current MLP configuration. This example derives its
own explicit supported configuration rather than silently dropping that field.
It follows the LF-only pilot exposure, not her primary benchmark exposure.
Comparing its numbers to her full benchmark as a model ranking would be invalid.

## Read the result

| Artifact | What it tells you |
| --- | --- |
| `identity.json` | Framework revision/source hashes, application pin, package runtime path, raw-file and manifest hashes, selected-source-list hash |
| `packages.json` | Exact installed package versions |
| `selection.json` | Original selected voxel IDs, source paths, roles and declared photon counts |
| `data.yaml`, `training.yaml`, `score.yaml` | Exact input preparation, model and scoring configuration |
| `actions.json`, `commands.json`, stage logs | Actual commands, exit codes and measured durations |
| `model/experiment.json`, `model/compute.json` | Resolved model, source provenance, checkpoint protocol and compute |
| `raw-counts.json` | Independent raw counts for all 112 labeled files |
| `verification.json` | Independent count NLL, MAE, RMSE and LF-trained constant baseline |
| `real-data-pilot.png` | Observed and predicted HF rates, uncertainty and constant baseline |
| `replay-verification.json` | Exact comparison of original and fresh replay arrays |

The independent check joins raw vertex IDs to unique optical-hit IDs and compares
counts against provider labels and scored outputs. A scalar `lgamma` binomial
calculation recomputes the mixture NLL without calling the production scorer.

For scoring, each last-layer draw's photon probabilities are averaged into one
voxel probability, then used in a binomial count model. This is an approximation
when individual photon probabilities differ; it is not the exact count
distribution for that fixed set of heterogeneous probabilities. The predictive
interval combines this count model with last-layer uncertainty while the earlier
network layers remain fixed.

The constant baseline is estimated from LF training counts alone. Its NLL is a
plug-in count probability mass; the MLP/BLL NLL mixes count masses over its draws.
Both are evaluated on identical HF outcomes, but their uncertainty models differ. The constant includes binomial count noise;
it does not account for uncertainty in its fitted rate.

The plot shows 95.45% predictive intervals, which include binomial count noise
and model uncertainty. They are not intervals for the underlying rate alone.

![Real LAr pilot: observed and predicted validation rates](evidence/real-pilot/real-data-pilot.png)

[Recorded acceptance and independent arithmetic](evidence/real-pilot/README.md).

The first manual execution recorded repository `6531bbe`; the curated runner acceptance
records `a929404`, followed by clean entry-point validation at `7551c2b`. The model, data
and dependency sources were unchanged across these checkpoints; their recorded scientific
source SHA-256 is `5763c66823bda0e399f925948c0ac44c648c31493a75f3ac4754dd505fe2e829`.
The original execution receipts retain their own repository identities.

Initial execution at integrated framework `6531bbe` gave MAE 0.000701129 and
mixture NLL 2.957307. The LF constant baseline gave MAE 0.000506641 and NLL 2.545731.
The small MLP did not improve on this baseline. Its mean predicted rate was
0.150%, versus 0.119% observed: approximately 26% too high. Its predicted/observed correlation
was 0.031; nominal 95.45% predictive coverage was 27/32 = 84.375%.
These are limited development measurements, not detector qualification.
The point is that a user can inspect and reproduce the result, including a result
that does not support the model.

The framework's compute reporter counts available physical cores in core-hours,
even when Torch and BLAS are single-threaded. Use its CPU seconds and recorded
thread settings when interpreting actual CPU use.

Raw files and complete runtime outputs stay in ignored `outputs/`. They are not
part of the repository. The general minimal tutorial and synthetic LAr tutorial
remain available without collaborator access.
