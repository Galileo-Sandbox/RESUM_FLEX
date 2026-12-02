I saved the model-switch proposal and ran it into a fresh directory. The new model left the baseline's main residual pattern essentially unchanged, and the comparison names no winner. Nothing failed, so there are no blockers. The full record (commands, rationale, paths and numbers) is in `/tmp/resum-04c-evidence/host-result.md`.

**Baseline** (`outputs/lar-training/phase04c-baseline`, saved development artifacts only): the MLP model with a Bayesian last layer (MLP/BLL) predicts too high on all 24 validation voxels. The average excess is 0.309 in the 16 dense voxels and 0.315 in the 8 sparse ones, and none fall inside their 95% intervals. The errors track voxel y almost linearly (correlation −0.973).

**Choice:** I switched to the Fourier-theta field model with the same last layer. It is the only other model this application supports. It adds sine/cosine features of voxel position, so it tests whether representing position differently changes that y-trend. Training data, checkpoint choice, scoring and seeds stay fixed.

**Hyperparameters:** I kept them. The interface rejects changing them in the same proposal as a model switch, and doing so would mix two effects. The saved history shows a limitation, though: the best checkpoint was the last step (30), and validation loss was still falling, so both models are probably undertrained. More training steps would need a separate proposal; I didn't create one.

**Proposal:** `outputs/proposals/phase04c-model.json`, written with the application's own `trials.py` and validated against the recorded runtime.

**Run:** `outputs/lar-training/phase04c-field` finished in about 13 s with return code 0. It used the saved runtime: the integrated framework at 4d8eef3 (clean) and the application pinned at 31ee07f. Its report confirms:
- the model really is the field model, with the hyperparameters, data roles and seeds unchanged;
- the proposal file and its hash match the one I saved;
- reserved test outcomes were never read.

The baseline's fingerprint is identical before and after. The run's setup step also reinstalled two packages in the runtime environment, both from the same pinned application source.

**Comparison** (field minus MLP, read-only; the tool reports the runs as compatible and returns no winner):

| Metric | Difference |
|---|---|
| Mean absolute error | −0.021 |
| Root-mean-square error | −0.022 |
| Count NLL | −14.15 |
| Count NLL at the trained weights | −14.05 |
| Predictive (mixed) NLL | −12.59 |

The predictive NLL conclusion is withheld because all 24 voxels are flagged as numerically unstable in both runs.

Both models still predict too high everywhere, cover 0 of 24 voxels, and keep the y-trend (−0.964 for the field model). The somewhat smaller errors come from one seed, the same short training, and the same validation set that guided the proposal. That isn't evidence the field model is better.

I edited no source or user configs and committed nothing. I didn't do selection or finalization, use a GPU or any API, or start other agents. Total command time was about 15 s.
