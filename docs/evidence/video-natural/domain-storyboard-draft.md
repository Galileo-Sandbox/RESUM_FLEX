# RESUM_FLEX overview: domain storyboard draft

**Status: DRAFT, not accepted by the user, pending root review.** Editorial only. No renderer
change, no audio synthesis, no new runs. Author: Claude Opus 5.5 (`claude-opus-5-5`), session
`664798d2-3aab-4b9a-9e63-7300e1ea89a5`.

**Audience:** particle-physics researchers who know Monte Carlo simulation but not necessarily
machine learning. Tone is conversational, with short spoken units, as in the SIDERIUS
introduction. The content is the actual physics and ML mechanics, not product taglines.

**Spine:** one worked real-LAr development pilot. A short general demo is shown separately, and a synthetic
follow-up sits beside the pilot. Spoken narration is about 1,150 words across 9 scenes. There is
no duration cap.

**Sources read:**
- `docs/lar-real-pilot.md`, `docs/lar-synthetic-training.md`, `docs/evidence/real-pilot/verification.json`
- `examples/lar_synthetic/training.yaml`
- `docs/evidence/video-natural/domain-input-facts.json` (accepted real-pilot view and training
  configuration, sanitized)
- the pinned application provider (`legend_optical_map_ml/provider.py` at
  `31ee07fbc516222dea0e49050a208daa115321de`)
- `docs/evidence/phase04c/comparison.json`

No raw arrays, events or remote files were read.

**Real-pilot numbers used:** all are development results from one selected cohort. The final test
is unopened.

| Quantity | Value |
|---|---|
| LF training | 64 voxels × 1,500 photons = 96,000 photons, 123 detected |
| LF checkpoint validation | 16 × 1,500 |
| Input-only prediction | 8 × 1,500 |
| HF development validation | 32 × 5,000 = 160,000 photons, 191 distinct detected photons |
| Constant from training | 123/96,000 = 0.00128125 |
| Validation mean | 191/160,000 = 0.00119375 |
| MAE | MLP/BLL 0.000701129; constant 0.000506641 |
| Count NLL (nats) | MLP/BLL 2.957307; constant 2.545731 |
| Coverage | 27/32 observed HF fractions inside nominal 95.45% predictive intervals |

The LF/HF photon counts describe this cohort only, not general definitions of the fidelities.

**Model inputs (from `docs/evidence/video-natural/domain-input-facts.json`):** taken from the
accepted pilot's effective `prepared/view.json` and `training.yaml`, configuration and aggregate
counts only.

| Input | Real pilot (offset view) | Synthetic LAr training (absolute view) |
|---|---|---|
| Voxel centre (θ) | Cartesian, from file name | Cartesian |
| Photon emission point (φ) | **offset** from the voxel centre, Cartesian | **absolute** position, Cartesian |
| Photon direction (φ) | Cartesian momentum components | Cartesian momentum components |
| Target | detected in any channel | detected in any channel |
| Normalization | standard, fitted on training only | fitted on LF training only |
| Donor transfer used | target centre + donor offsets and momenta | emission positions shifted by (target centre − donor centre), momenta kept |

The absolute-position shift is a provider capability (`transfer_events`, pinned `provider.py`).
It is not the transform applied to the real pilot's tensors.

**Units:** The canonical pilot plot (`docs/evidence/real-pilot/real-data-pilot.png`) is in
percent. The video uses `docs/media/framework-assets/lar-real-pilot.png` in detected photons per
1,000 simulated photons, derived from the same verified counts. The two plots are shown with
their provenance side by side. Narration and on-screen numbers use per 1,000 throughout.

---

## Scene 1: What are we trying to predict?

**Scientific question:** For a scintillation photon emitted at a point in liquid argon, what is
the chance that any light sensor detects it?

**Visual, revealed in four steps:**
1. A schematic cut of the LAr volume divided into cubic voxels. One voxel is highlighted.
2. Inside it, a few photons with emission points and direction arrows. Most fly off; one ends at a
   sensor with a tick.
3. A label: "1 if detected in any channel, else 0". A sensor shows several hit records for one
   photon, collapsing to a single "1".
4. A counter: "k detected / N simulated = observed fraction". An error bar shrinks as N grows.

**Spoken sample:**
> RESUM_FLEX helps build models from expensive simulations. Here we use it for a liquid-argon
> optical map.
> The question is simple. A photon starts somewhere in the argon. What's the chance any sensor
> sees it?
> In the simulation, each emitted photon is one event. Its outcome is one if at least one channel
> detected it, and zero if none did.
> A photon can leave several hit records. It still counts once.
> For one voxel, the observed rate is just k detected photons out of N simulated.
> That number carries Monte Carlo uncertainty. With few detections, it's noisy.

**Equation (one):** observed fraction = k / N, with roughly binomial counting noise.

**Evidence:** `docs/lar-synthetic-training.md` ("Photons, features and donor scoring");
`docs/lar-real-pilot.md`.

**Scope:** A schematic, not the real detector geometry. The map is a per-voxel detection fraction
from simulation, not a calibrated full-detector optical response.

---

## Scene 2: How the model turns photons into a rate

**Scientific question:** How does a neural network produce a voxel's detection rate from
individual photons?

**Visual: one left-to-right flow.**
1. Input box with three short tags: "voxel centre", "offset from centre", "momentum".
2. A small network (two hidden layers drawn as columns of dots). Out comes "p" for that photon.
3. Many photons from the same voxel produce many p values. An averaging bracket gives the voxel
   rate "p̄".
4. That rate feeds a count bar chart labeled "scorer's binomial count model", comparing the
   observed k against counts expected for N photons at that rate.
5. A side note on the input box: "scaled using training data only".

**Spoken sample:**
> Here's how the model works.
> Each photon goes in with three things: the voxel centre, where the photon starts relative to
> that centre, and its momentum components.
> A small neural network, a multilayer perceptron, maps those inputs to one number: the
> probability that this photon is detected.
> It learns from zeros and ones. Detected or not.
> Average that probability over a voxel's photons, and you get the voxel's predicted rate.
> Then compare it with counts. The scorer compares the observed count with a binomial count model
> at that averaged rate.
> Input scaling is fitted on the training voxels only. Validation and test photons do not
> contribute to that scaling.

**Equation (one):** p̄ = (1/N) Σᵢ f(c, Δxᵢ, pᵢ), where c is the voxel centre, Δxᵢ the photon's
offset from the centre, and pᵢ its momentum. The binomial count model is described in words
only; it is not presented as a second equation.

**Evidence:**
- `docs/evidence/video-natural/domain-input-facts.json` (real offset view: centre + offset +
  Cartesian momentum; normalization fitted on training)
- `docs/lar-synthetic-training.md` (synthetic absolute view)
- `docs/lar-real-pilot.md` (real training settings)

**Scope:**
- The binomial count model is the scorer's approximation at the averaged rate. It is not an exact
  consequence of heterogeneous per-photon probabilities.
- The synthetic example uses absolute positions instead of offsets; see the feature table above.
- Momentum is a model input, not a physics claim about its importance.

---

## Scene 3: A quick warm-up without a detector

**Scientific question:** Before LAr, does the workflow recover a probability we already know, and
where would it simulate next?

**Visual:**
1. Example-prompt bubble: *"Run the general minimal example and explain the result."*
2. A flow: ask → `pixi run demo` → new folder.
3. Actual plot `docs/images/s1-reconstruction.png` at full width.
4. Actual plot `docs/images/s1-ivr.png` with the first pick circled.

**Spoken sample:**
> First, a warm-up that needs no detector. It's an analytical toy where the true probability is
> known.
> You ask your coding agent, Codex or Claude Code, to run it. It runs one command and saves a
> notebook.
> The network recovers the known probability, with an average error of about 0.01.
> In this toy, a Gaussian process then turns those estimates into a rate with uncertainty, and
> picks where three new simulations would reduce that uncertainty most. The first lands at the
> edge of the range.
> Keep that in mind. The Gaussian process runs here, in the toy. It doesn't run in the LAr pilot
> that follows.

**Evidence:** `outputs/s1/delivery-baseline/study-result.json` (`grid_mae` 0.0105,
`first_acquisition`); `docs/general-minimal-example.md`.

**Scope:** An analytical toy only. No claim about LAr.

---

## Scene 4: The real request, and how the data was split

**Scientific question:** Which real simulation files may the model learn from, which may it be
checked on, and which must stay untouched?

**Visual:**
1. Quote card labeled **ACTUAL USER REQUEST · English translation**: *"Assign an agent to test
   performance on the real data."*
2. A row of manifest boxes feeding "reconstruct declared split (seed 42)". A locked grey block
   "reserved test positions: excluded, not downloaded".
3. Four labeled bins fill in one at a time, with sizes drawn to scale by photons:
   - LF training: 64 × 1,500
   - LF checkpoint check: 16 × 1,500
   - input-only prediction: 8 × 1,500
   - HF development check: 32 × 5,000
4. A small tag: "fixed limited subset, selection seed 20261202".

**Spoken sample:**
> Now the real data. This is the actual request, translated into English: assign an agent to test
> performance on the real data.
> The first job is the split.
> The agent reconstructs the declared split from the application's manifests, using the
> declared algorithm and seed. The original saved split receipt isn't available, so this is a
> reconstruction.
> Positions assigned to the test set are excluded. Their files are never downloaded.
> From what's left, it picked a fixed, small development set.
> Sixty-four voxels for training, at fifteen hundred photons each. Ninety-six thousand photons,
> and a hundred twenty-three were detected.
> Sixteen more voxels decide which training checkpoint to keep.
> Eight voxels get predictions without labels, just to show the model's output.
> And thirty-two high-fidelity voxels, with five thousand photons each in this cohort, form a
> held-out development check, separate from checkpoint selection.

**Evidence:**
- `docs/lar-real-pilot.md` ("What happens to the data")
- `docs/evidence/real-pilot/acceptance.json` (`cohort`, `original_split_seed`, `subset_seed`)
- `docs/evidence/real-pilot/verification.json` (`reserved_outcomes_read` 0)

**Scope:**
- Ann's saved split receipt is unavailable; this reconstructs the declared algorithm.
- The LF/HF photon counts are this cohort's.
- The real pilot is a fixed run. It does not tune itself.

---

## Scene 5: Three different checks, kept apart

**Scientific question:** What does each validation step actually tell you?

**Visual: three lanes, drawn side by side.**
1. Lane 1, *checkpoint choice*: 16 LF voxels → "keep the stored best step, log loss". Checks
   happen every 100 steps; training still runs all 1,000.
2. Lane 2, *development score*: 32 HF voxels → "observed k/N vs prediction".
3. Lane 3, *final test*: a locked box, "not opened in this pilot".
4. A small side box beside lane 2: "8 input-only voxels: predicted from their own photon inputs,
   no labels used".
5. Donor inset under lane 2:
   - A target voxel: the "target centre" is kept, and "labels: not used" applies to every
     prediction.
   - Photon offsets and momenta copied from another scored voxel and placed around the target
     centre.
   - A small tag: "assumes compatible photon sampling".

**Spoken sample:**
> There are three different checks here, and it's worth keeping them apart.
> Training runs its full thousand steps. Every hundred steps, the sixteen checkpoint voxels are
> scored, and the best stored step is kept. That's model selection, not an independent test.
> The thirty-two high-fidelity voxels provide the development score.
> The final test isn't opened at all.
> At prediction time, detection labels are never inputs. The trained model sees only photon
> features; the validation labels are used afterwards, for scoring.
> The eight input-only voxels are simply predicted from their own photons.
> The thirty-two scored voxels follow the application’s declared donor-scoring protocol.
> We follow that protocol here; we are not claiming it is superior to using own-photon inputs.
> Each target keeps its own voxel
> centre, but borrows the photon offsets and momenta from another scored voxel.
> That reuse only makes sense if photons are sampled the same way in every voxel. It's an
> assumption, and we state it.

**Equation (one):** input for target = (c_target, Δx_donor, p_donor).

**Evidence:**
- `docs/evidence/video-natural/domain-input-facts.json` (`donor_transfer`: the real offset view
  reuses donor offsets and momenta with the target centre)
- `docs/lar-real-pilot.md`: checkpoint every 100 of 1,000 steps by LF Bernoulli log loss; donor
  seed 0; 5,000 photons each; no self-donor (a protocol setting, not a claim of independence)
- pinned `provider.py` `transfer_events` (absolute-view shift: an optional capability, not used
  on the real pilot's offset tensors)

**Scope:**
- Donor reuse relies on the photon sampling assumption.
- The donor Monte Carlo error is not quantified.
- Avoiding the target's own photons does not, by itself, establish statistical independence.

---

## Scene 6: Reading the result

**Scientific question:** Does the network predict per-voxel detection rates better than simply
using one average rate?

**Visual:**
1. The plot `docs/media/framework-assets/lar-real-pilot.png` at full width, in detected photons
   per 1,000 simulated photons. It is derived from the same verified counts as the canonical
   percent plot `docs/evidence/real-pilot/real-data-pilot.png`. A small provenance label sits
   beside it.
2. Left panel highlights reveal in order: teal observed points, purple predictive intervals, grey
   dashed constant.
3. The right panel follows: predicted vs observed, with the diagonal.
4. A strip of three numbers fills in:
   - observed mean 1.19 per 1,000 photons
   - average error 0.70 (model) vs 0.51 (constant), per 1,000
   - 27 of 32 inside
5. A small tag: "≈ 6 detected photons per voxel on average (191 / 32)".

**Spoken sample:**
> Here's the plot.
> Teal points are what the simulation observed in each validation voxel. On average, about 1.19
> photons were detected per thousand.
> Purple bars show the model's 95-percent predictive range for an observed fraction, with a dot
> at its predictive mean. The grey dashed line is the simplest possible model:
> one constant rate, taken from the training data.
> The question is whether the network beats that line.
> It doesn't. The average error per voxel is 0.70 per thousand for the network, and 0.51 for the
> constant.
> The negative log probability of the observed counts is also lower for the constant. Lower is
> better, but its score leaves out uncertainty in the fitted constant rate.
> On the right, a good model would put points along the diagonal. These scatter. The correlation
> is close to zero.
> Keep the statistics in mind. There are only about six detected photons per voxel on average, so
> finite Monte Carlo statistics matter when you read each point.
> The network also predicted about twenty-six percent too high on average.

**Evidence:**
- `docs/evidence/real-pilot/verification.json` (`mae`, `constant_mae`, `predictive_nll`,
  `constant_count_nll`, `hf_hits` 191, `hf_photons` 160000)
- `docs/lar-real-pilot.md` (mean predicted 0.150% vs 0.119% observed; correlation 0.031)
- "About six" is 191 detections / 32 voxels. It is a pooled average, not a statement about the
  spatial variance or the irreducible error.

**Scope:**
- A limited development result. The final test is unopened.
- Not detector qualification.
- Not a reproduction of Ann's benchmark: her outputs are unavailable, and her settings and
  training exposure differ.

---

## Scene 7: What the uncertainty does, and doesn't, cover

**Scientific question:** When the model says 95%, what is it uncertain about?

**Visual: a three-stage strip.**
1. "Last-layer weight draws" (a fan of curves, 1,024 draws) → "rate p" (a small spread).
2. → "binomial counts for N = 5,000" (a histogram that widens).
3. A grey box beside the strip, outside the arrows: "not included: uncertainty in earlier layers, donor Monte Carlo error,
   model misspecification". A separate tag says "prior strength fixed at 1; sensitivity not tested".
4. The counter "27 / 32 inside nominal 95.45%" appears with "expected ≈ 30.5".

**Spoken sample:**
> The network's uncertainty comes from a Bayesian last layer.
> Only the final layer is treated as uncertain; the earlier layers stay fixed. A Gaussian
> approximation is centred on the trained final weights. Its width reflects how sharply the
> training photon labels constrain those weights, plus a fixed prior strength.
> Sampling these weights gives a spread of possible rates.
> Each possible rate then predicts a spread of counts, from binomial noise.
> Together, those make the plotted predictive intervals.
> They cover 27 of the 32 observed voxels. At ninety-five percent you'd expect about thirty.
> They leave out uncertainty in the earlier layers and the finite donor sample. They do not
> provide a full account of model mismatch, or sensitivity to the fixed prior.
> So read them as conditional intervals, not a full error budget.

**Equation (one), the scorer's count model:** P(k) = mean over draws of Binomial(k | N, p_draw).
It is an approximation at each draw's averaged rate, not an exact per-photon likelihood.

**Evidence:**
- `core/surrogates/last_layer.py` and `core/last_layer.py` (Laplace Gaussian posterior and draws)
- `docs/lar-real-pilot.md` (BLL prior precision 1.0, 1,024 draws, seed 0; 95.45% predictive
  intervals include binomial noise)
- `docs/lar-synthetic-training.md` (mixture count NLL)

**Scope:** Coverage is of observed HF fractions by predictive intervals, not a confidence
interval on the true voxel rate. The constant's NLL is a plug-in value without uncertainty in its
fitted rate.

---

## Scene 8: What the agent checks, and what you'd try next

**Scientific question:** How do you trust the numbers, and how does a model change get tested
without fooling yourself?

**Visual:**
1. *Left: real pilot checks.* A loop "recount raw files → recompute NLL independently → rerun
   training and scoring in a fresh folder → arrays identical", with ticks.
2. *Right: synthetic follow-up* (labeled "synthetic research fixture").
   - Two parallel paths: "MLP" and "Fourier-position field".
   - A "saved proposal → execute trial" step sits on the field path.
   - The two paths meet at "same 24 validation voxels".
   - Two numbers: 0.311 and 0.290; a "no winner" tag.
3. An example-prompt bubble (labeled example): *"Compare the residuals against voxel position and
   propose one model change with its rationale. Don't run it yet."*

**Spoken sample:**
> Before trusting any of this, the agent checks it.
> It recounted all hundred and twelve labeled files from the raw records. It recomputed the
> likelihood independently. Then it reran training and scoring from scratch, and every array
> matched exactly, on the same machine.
> What would you try next? Look at the residuals against position, and form one hypothesis.
> The real pilot doesn't do that loop yet. It's a fixed run.
> But you can see the loop on synthetic data.
> There, you ask the agent to propose one change, saved with its rationale. Here it's a network
> that sees smooth sine and cosine features of the voxel centre.
> You can ask for the proposal alone, or authorize the agent to run the next trial too.
> The trial runs in a new folder, and is checked on the same validation voxels.
> The average error moved from 0.311 to 0.290. Both still over-predicted everywhere. So there's no
> winner.
> And that doesn't say anything about the real data.

**Evidence:**
- `docs/evidence/real-pilot/replay-verification.json`
- `verification.json` (`raw_files_recounted` 112)
- `docs/lar-real-pilot.md` (independent `lgamma` check; same-environment exactness)
- `docs/evidence/phase04c/proposal.json`, `comparison.json` (`winner` null)
- `docs/lar-study-comparison.md`

**Scope:**
- The synthetic numbers come from the research preset (24 HF voxels at 512 photons), not the
  2-voxel default `lar-train` score.
- Real-data tuning orchestration is not implemented.
- Exact replay is a same-environment check, not cross-platform.

---

## Scene 9: Try it yourself

**Scientific question:** Where do I start, and what can I run?

**Visual: four connected boxes, left to right.**
1. "General toy": `pixi run demo`
2. "Synthetic LAr": `pixi run lar-train`, then `pixi run lar-research --framework-source integrated`
3. "Synthetic follow-ups": propose → execute → compare
4. "Real LAr pilot", dashed, "needs NERSC data access": `pixi run lar-real-pilot`

A doc path sits under each box. Closing line on screen: "Check the counts. Read the plots. Decide what to try next."

**Spoken sample:**
> To start, open the project in Codex or Claude Code.
> Run the toy example first. Then the synthetic liquid-argon examples. They need no data access.
> On the synthetic study you can propose a change, run it, and compare.
> If you have NERSC access to the real simulation, you can run the same real pilot yourself. It
> downloads only the development files, and every run goes into a new folder.
> Ask for the step you need, or a complete supported workflow. Check the counts and plots.
> Then decide what to try next.

**Evidence:**
- `docs/general-minimal-example.md`, `docs/lar-synthetic-training.md`,
  `docs/lar-complete-example.md`, `docs/lar-study-comparison.md`, `docs/lar-real-pilot.md`
- skills `run-study`, `train-lar-study`, `propose-study-trial`, `execute-study-trial`,
  `compare-study-runs`, `run-lar-real-pilot`

**Scope:**
- `lar-real` is a skill routing name, not a `--preset` flag of the command.
- The synthetic select/finalize/export protocol exists, but this draft omits it from narration on
  purpose. Add one sentence if root wants it.

---

## Notes for root review

- **Narration length:** about 1,150 spoken words (1,154 counted).
- **Equations:** one per scene, in scenes 1, 2, 5 and 7.
- **Vocabulary:** LF/HF are spoken as "low-fidelity" and "high-fidelity" with this cohort’s photon counts stated. MAE is
  spoken as "average error per voxel". NLL is spoken as "negative log probability of the observed counts".
- **Prompts:** only the scene 4 quote is an actual request. All other prompts are labeled
  examples.
- **Corrections applied in this revision:**
  - Real inputs are centre + offset + momentum; absolute positions are synthetic only.
  - The binomial is presented as the scorer's count model.
  - The noise-floor inference is removed.
  - The checkpoint keeps the stored best step without early stopping.
  - Units are per 1,000 throughout.
  - The split is described as a reconstruction.
  - Label exclusion is stated separately from donor reuse.
- **Not included:**
  - any claim that the Gaussian process runs on LAr
  - any comparison of numbers with Ann's benchmark
  - any claim of a calibrated detector response
- **Budget:** no TTS generated. The prior budget reservation (US$10.60 of 20) is unchanged.
