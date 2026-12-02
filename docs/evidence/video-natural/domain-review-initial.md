# Independent review: domain storyboard draft

I'm Claude Opus 5.5 (`claude-opus-5-5`), acting as the independent reviewer. This conversation's session ID isn't visible to me. The draft names `664798d2-…` as the author's session, and I'm not claiming that ID. I made no edits and executed nothing (no rendering, no voice synthesis, no network).

I reviewed `docs/evidence/video-natural/domain-storyboard-draft.md`, checked against:
- `domain-input-facts.json`
- `docs/lar-real-pilot.md`
- `docs/evidence/real-pilot/verification.json`
- `docs/lar-synthetic-training.md`
- `core/last_layer.py`
- `core/gp_metrics.py:count_predictive_scores`, which the scorer calls through `core/surrogates/readout.py:predictive_scores`

I read no raw data, events, NPZ files or private sources. The review covers scientific accuracy and whether a particle physicist who knows Monte Carlo but not ML would follow it. It does not cover layout rendering or audio.

## Verdict: FAIL, with six required corrections

The structure is right. It explains the actual mechanism: photons as 0/1 outcomes, a per-photon detection probability, averaging into a voxel rate, the binomial count model, the data splits and the last-layer uncertainty. That is a large improvement on the generic folder-workflow video. Every number checks out. The corrections below are wording-level, and none needs a new run.

## Required corrections

1. **Scene 2: "so nothing from validation leaks in" overclaims.**
   - The input scaling is fitted on training data only. But the 16 checkpoint voxels *do* shape the final model, because they choose which step is kept (Scene 5 says so itself).
   - Say instead: "The input scaling is fitted on the training voxels only. No validation or test photons go into it."

2. **Scenes 4 and 5 call the high-fidelity voxels "higher-statistics voxels".**
   - That defines high-fidelity by photon count. The draft's own note says the photon counts "describe this cohort only, not general definitions of the fidelities". The low- and high-fidelity data are separate simulation levels, and Ann's benchmark also uses a second low-fidelity level.
   - Physicists know the word fidelity. Say: "thirty-two high-fidelity voxels, which in this cohort have five thousand photons each".
   - Also fix the typo "an held-out development check".

3. **Scene 6: plot colours and meaning of the bars.**
   - The narration says "blue points" and "orange bars", but the per-1,000 plot used in the video has teal observed points, purple bars and a grey dashed line. Match the colours of the plot actually shown.
   - "Orange bars are the model's predictions" is wrong. Each bar is the model's 95.45% predictive range for the observed fraction, combining rate uncertainty and binomial count noise. The small dot is the predictive mean.
   - Say something like: "The bars show where the model expects the observed fraction to land, 95 percent of the time. The small dot is its central value."

4. **Scene 7: the last-layer uncertainty is described too vaguely, and the most important omission is missing.**
   - `core/last_layer.py` uses w ~ N(w*, (H + λI)⁻¹):
     - a Gaussian centred on the trained final-layer weights;
     - its width comes from the curvature of the training Bernoulli likelihood (all 96,000 training photons);
     - plus a fixed prior strength λ = 1.0. In this pilot it is fixed, not fitted to the data.
   - The docstring says outright: "Uncertainty from the frozen feature layers is not included."
   - Narration should say roughly: "Only the last layer is treated as uncertain. The rest of the network is held fixed. The spread comes from how sharply the training data pin down those last weights, plus a fixed prior."
   - Add "frozen earlier layers" and "fixed prior strength" to the grey "not included" box. Together with donor Monte Carlo error and model mismatch, those are the plausible reasons for 27 of 32 coverage. Don't attribute the under-coverage to any single one.

5. **Scene 5: no reason is given for borrowing donor photons.**
   - A physicist will immediately ask why a target voxel doesn't use its own 5,000 photons. The draft states the assumption (compatible photon sampling) but not the purpose.
   - The sources I was given don't document the purpose. `lar-synthetic-training.md` gives only the equal-count rule. Don't invent one.
   - Either cite the application's documented reason, or say plainly: "This is the application's declared scoring protocol. We follow it here without arguing for it."

6. **Scene 6: the count log-likelihood comparison needs one qualifier.**
   - "The constant scores better" (2.55 vs 2.96) is correct, but the two scores aren't built the same way:
     - the model's score mixes binomial masses over 1,024 draws;
     - the constant's is a plug-in binomial that ignores uncertainty in its fitted rate.
   - Add: "Lower is better. The constant's score ignores the uncertainty in its own fitted rate." Don't read the size of the gap as a precise ranking.

## Checks that pass

- **From photon outcomes to the count model:**
  - One emitted photon is one event. Its outcome is 1 if any channel detected it, and repeated hit records count once (191 distinct detections).
  - The network gives a per-photon probability, and averaging over the voxel's photons gives the voxel rate.
  - For each weight draw the scorer averages the rate, then draws binomial counts. The intervals are quantiles of those mixed samples.
  - Scene 7's equation matches `count_predictive_scores`, and the draft states that the binomial is an approximation, not a per-photon likelihood.
- **Inputs:** the real pilot uses the voxel centre, the emission offset from the centre, and Cartesian momentum. The synthetic study uses absolute emission positions. The feature table gets both right.
- **Donor reuse vs labels:**
  - Labels are never model inputs; they're only used for scoring.
  - The 8 unlabeled voxels use their own photons.
  - The 32 high-fidelity voxels keep the target centre with donor offsets and momenta.
  - The absolute-position shift is correctly presented as a provider capability that the real pilot doesn't use.
  - "No self-donor ≠ independence" and "donor Monte Carlo error not quantified" are both kept.
- **Data splits:**
  - 64 voxels train the model.
  - 16 low-fidelity voxels choose the checkpoint every 100 of 1,000 steps by log loss; training isn't stopped early.
  - The 32 high-fidelity voxels are a development score, kept separate from checkpoint choice.
  - The final test is unopened, and no reserved files are downloaded.
  - The split is called a reconstruction.
- **Numbers:**
  - Constant 123/96,000 = 1.28 per 1,000; observed 191/160,000 = 1.19.
  - Average error 0.70 vs 0.51; log-likelihood 2.957 vs 2.546.
  - 27 of 32 inside, against an expected 0.9545 × 32 ≈ 30.5.
  - Correlation 0.031, and predicted about 26% high (0.150/0.119).
  - "About six detections per voxel" is explicitly a pooled average. The draft infers no noise floor or spatial variance from it.
- **Scope:**
  - The Gaussian process and IVR active learning are explicitly confined to the toy example ("It doesn't run in the LAr pilot").
  - The synthetic follow-up is labeled synthetic, and the draft states that "the real pilot doesn't do that loop yet".
  - "Proposal alone, or authorize the next trial too" adds no mandatory repeated approval.
  - It makes no claim of matching Ann's study and no claim of detector qualification.

## Minor (optional, not blocking)

- **Scene 8:** say "sine and cosine features of the voxel centre" rather than "of position", to separate it from photon offsets.
- **Scene 5 visual:** three lanes plus a side box plus the donor inset is the densest screen. Consider revealing the donor inset as its own step.

## Comprehension for the target audience

The draft explains enough real science. It introduces "multilayer perceptron" and "Bayesian last layer" by what they do, and it ties every metric to the plot.

The visuals mostly use flows, schematics and the actual plots, without walls of text. Once corrections 1–6 are applied, I'd expect this to pass root review.
