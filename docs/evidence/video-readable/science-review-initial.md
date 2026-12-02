## Verdict: FAIL, with three required fixes

I'm Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`. I reviewed `docs/evidence/video-readable/new-segments-draft.md` against the listed public files: the notebook source cells, `config_minimal.yaml`, `surrogate_cnp.py`, `training.py`, `mfgp_pipeline.py`, `optimizer.py`, `surrogate_mfgp.py`, `pseudo_generator.py` and `s1-result.json`.

**Scope note:** I also ran one grep on `core/networks.py`, a file in the same public repository but outside your listed scope. None of the conclusions below depend on it; everything is supported by `surrogate_cnp.py`.

I made no edits, API calls, synthesis or renders.

### Required fixes
1. **S1-2: the target decoder does not take the target's θ.**
   - The docstring at `core/surrogate_cnp.py:12` is `decoder: (r_trial, z_φ_target_j)`.
   - `forward` (around `:217`) discards the target's θ encoding (`_, z_phi_tgt = …`) and decodes from the trial summary plus the target's φ only.
   - θ reaches the prediction only through the context summary, because all events in a trial share one θ.
   - Change the narration to: "Then, for a new target event, it combines that trial summary with the event's own phi, and predicts its probability. Theta enters through the summary, because every event in a trial shares the same theta."
   - Change visual step 3 to show the target as φ only.
2. **S1-3: the band is mislabeled.** "The band is the Gaussian process's own uncertainty" reads as uncertainty on the mean rate. It isn't:
   - `MultiFidelityGP.predict` returns variance *including* the learned observation noise (`surrogate_mfgp.py:231`, identity mode).
   - The notebook says so itself: the one-standard-deviation band "includes fitted observation noise" and "describes new noisy HF observations"; "this figure does not show a separate band for uncertainty in that mean."
   - Say instead: "The band shows where a new high-fidelity fraction would likely fall, including the fitted noise. The network's own uncertainty isn't passed in."
3. **The S1-2 source anchor and scope note in the draft get the readout wrong.** This isn't spoken, but it goes into the evidence record. The brief states the same premise, so this corrects that too.
   - `predict_beta` (`surrogate_cnp.py:221-232`) returns the `resum_binary_moments` mean, i.e. sigmoid(μ_logit / divisor), not sigmoid(μ_logit). Its docstring is stale.
   - The GP levels come from `cnp_trial_predictive` (`training.py:231-236`), which uses that same per-event mean and averages it over the trial's 32 or 64 target events.
   - So the grid error and the GP inputs differ in aggregation: grid points against sampled target events of a trial, with different context sets. They don't use different per-event transforms.
   - Fix the anchor and scope note to say that. The spoken caveat that the grid error is not the GP error stays correct.

### Verified (no change needed)
- **Toy setup:** θ and φ are uniform on [−1, 1]. The truth is a bump with peak 0.4 at (0.2, −0.2) and σ 0.4, and outcomes are Bernoulli. The rate is the average over uniform φ (`pseudo_generator.py`; the notebook markdown says the same).
- **The model is described correctly:** it's the context-conditioned CNP; context encodings of (θ, φ, X) are mean-pooled over the event axis; and it trains on 0/1 targets under the "theory-truth" objective without using the true p.
- **Training settings:** 500 steps, batches of 16 trials, 128 events per trial, 32–96 of them as context.
- **Grid error:** `grid_mae` is 0.0104928 (`s1-result.json`).
- **The three GP levels:**
  - network mean at 80 θ settings, 64 events each, split 32/32;
  - network mean at 8 θ settings, 128 events each, split 64/64;
  - raw target fraction m/64 at the same 8 settings.
  - `prepare_mfgp_datasets` splits each trial half context, half target. The draft correctly calls these three views of one simulator.
- **IVR selection:**
  - The score is ΣK_post²/σ²(θ*): the expected reduction in latent posterior variance at the highest level, from one noisy observation.
  - Each query simulates 128 events split 64/64, appends the model mean and the raw fraction, and refits the GP. The network weights stay fixed.
- **IVR results:**
  - The picks are −1.000, 0.291 and −0.646.
  - The saved integrated variance (including noise, after refitting) goes from 2.889e-3 to 2.199e-3, about 23.9% lower.
  - The draft correctly says this is "not a proven gain in accuracy", and that the boundary pick was chosen by the criterion, not by knowing where the curve was wrong.
- **Separation from LAr:** the cover and agenda give the topic and order before the LAr scenes. The draft states that LAr runs no Gaussian process and no active learning, and that context outcomes are inputs only in the toy model.
