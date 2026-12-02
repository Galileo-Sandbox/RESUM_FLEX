# New video segments draft: cover, agenda and the complete S1 example

**Status:** draft for a short root review before any paid generation. No TTS and no renderer
edits were made. Author: Claude Opus 5.5 (`claude-opus-5-5`), session
`664798d2-3aab-4b9a-9e63-7300e1ea89a5`.

**Placement:** cover and agenda, then the four S1 scenes, then the existing eight LAr/agent
scenes, unchanged. The general end-to-end example now comes before LAr. The old 42-second toy
clip is replaced by S1-1 to S1-4.

**Clips:**
- one clip for cover + agenda (about 30–35 s)
- four new S1 clips, one per scene

**Spoken length:** about 595 words in total, at the top of the 450–600 range. Cover + agenda is
about 75 words; S1-1 to S1-4 are about 520 words.

**Sources read:** only public files verified at Galileo-Sandbox/RESUM_FLEX `99776f1` (proof:
`public-source-check.json`):
- `notebooks/config_minimal.yaml`
- `docs/evidence/phase04a/s1-result.json` (`grid_mae`)

All other numbers and mechanics below are the root-verified facts supplied for this draft. They
are anchored to the public files listed under each scene. I did not separately re-read
`core/*.py`, `data/pseudo_generator.py` or the notebook in this pass. No private or raw LAr files
were read.

---

## 0. Cover and agenda (one clip)

**Title card:** **RESUM_FLEX: from simulation events to the next run**

**Visual plan:**
1. Cover: the title, with a small strip of 0/1 event dots flowing into a rising curve and an
   arrow labeled "next run". A footer reads "AI-generated narration".
2. Agenda: three thumbnail flows side by side, revealed one per sentence. Each thumbnail is a
   small flow with three or four boxes, not a bullet list.
   - **1 · Toolkit pipeline:** events (θ, φ, X) → event model → Gaussian process → next θ
   - **2 · Real LAr pilot:** photons → split → network → checked rates
   - **3 · Agent operations:** you ask → agent runs → saved results → you decide

**Spoken paragraph:**
> This is RESUM_FLEX: from simulation events to the next run.
> Rare outcomes need many expensive simulations.
> RESUM_FLEX learns from the outcomes you have already simulated. It estimates rates with
> uncertainty, and suggests where to simulate next.
> We'll go in three parts.
> First, the toolkit pipeline, on a small problem where the answer is known.
> Second, a real liquid-argon pilot, step by step.
> Third, how you drive each step through your coding agent, and check what it saved.

**Source anchors:** `notebooks/minimal_example.ipynb` (pipeline order); the existing LAr and agent
scenes (reused).

**Learning point:** what the video covers, in what order, and that the toy comes before the real
data.

---

## S1-1. A known problem: events, outcomes and rates

**Scientific question:** What exactly is being predicted, and which quantity does a design decision
need?

**Visual plan:**
1. A square axis: θ (design setting) horizontally, φ (event condition) vertically, both from −1 to
   1.
2. A smooth Gaussian bump fills in as a heatmap: the true event probability p(θ, φ). It peaks at
   0.4 near θ = 0.2, φ = −0.2.
3. A handful of events drop onto the map as 0/1 dots, drawn as Bernoulli outcomes.
4. A vertical slice at one θ is averaged along φ into a single dot on a new curve. The full curve
   r(θ) traces out to the right.
5. Equation line: **r(θ) = average over φ of p(θ, φ)**
   - r: the rate for design θ
   - p: the event probability
   - φ: the event condition

**Spoken paragraph:**
> Start with a toy where the truth is known.
> Each simulation trial has a design setting, theta. Each event inside it has its own condition,
> phi. Both run from minus one to one.
> The chance that an event succeeds is a smooth bump. It peaks at forty percent, near theta 0.2
> and phi minus 0.2.
> Each event's outcome is a coin flip with that probability: one or zero.
> Two quantities matter here.
> The event probability depends on theta and phi.
> The rate of a design averages over uniformly sampled event conditions, so it depends on theta alone.
> That rate is what a design decision needs.

**Source anchors:**
- `data/pseudo_generator.py` (S1: θ, φ ∈ [−1, 1], Gaussian bump with peak (0.2, −0.2) and
  maximum 0.4; X ~ Bernoulli(p))
- `notebooks/minimal_example.ipynb` (known-truth surface and marginal rate)

**Learning point:** the event probability surface p(θ, φ) and the design rate r(θ) are different
objects, and the known truth is only a diagnostic reference.

---

## S1-2. Learning event probabilities from coin flips

**Scientific question:** How does the event model turn zeros and ones into a probability for a new
event?

**Visual plan:**
1. One trial is a box of events. A subset lights up teal as the **context**, each carrying
   (θ, φ, X).
2. The context events flow through a small encoder (dots and lines). Their encodings merge
   through a **mean-pool** bracket into one "trial summary" vector.
3. A **target** event φ without its outcome joins the summary and passes through a decoder,
   which outputs a probability.
4. A small training badge: "500 steps · 16 trials per batch · 128 events per trial · 32–96 as
   context · trained on 0/1 labels".
5. The actual plot `docs/images/s1-reconstruction.png` at full width: known probability, model
   estimate, and their difference. A stat card shows "grid average error 0.0105".

**Spoken paragraph:**
> The first model is a conditional neural process, or C N P.
> For one trial, it sees a context set: some events with their theta, phi and outcome.
> It encodes each one, and averages them into a summary of that trial.
> Then, for a new target event, it combines that summary with the event's phi and predicts its
> probability. Theta enters through the context summary; every event in a trial shares that theta.
> Training runs five hundred steps, sixteen trials at a time, a hundred and twenty-eight events
> each, with thirty-two to ninety-six of them as context.
> It learns from the zero and one outcomes. Training does not use the true probability.
> Note one difference from the real liquid-argon network later. Here, context outcomes are inputs.
> Because the truth is known, we can check the result. Across the grid, the average error is about
> 0.0105.

**Source anchors:**
- `core/surrogate_cnp.py` (context encoding, mean pooling, target decoding)
- `core/training.py` and `notebooks/config_minimal.yaml`: `n_steps: 500`, `batch_size: 16`,
  `n_events_per_trial: 128`, `n_context_min: 32`, `n_context_max: 96`. The objective is named
  `theory-truth`, but it trains on binary target labels; it is not supervised by the analytical
  p.
- `docs/evidence/phase04a/s1-result.json`: `grid_mae` 0.010492767600452532
- The grid plot uses `predict_beta`, which returns the mean from `resum_binary_moments`, compared with the analytic truth.

**Scope:**
- The grid error measures this event-probability readout only.
- GP preparation uses the same per-event predictive transform, but averages it over different
  context/target samples. The grid error is not the GP rate error.

**Learning point:** the network learns probabilities from binary outcomes, with context outcomes as
inputs, and the known truth lets us measure how close it gets.

---

## S1-3. Combining three levels with a Gaussian process

**Scientific question:** How do we get a rate curve over θ, with uncertainty, from the network's
outputs and a few raw counts?

**Visual plan:** three input lanes converge on one "Gaussian process" box.
1. **Level 1:** 80 θ dots along an axis, labeled "network average · 64 events each (32 context +
   32 target)".
2. **Level 2:** 8 θ dots, labeled "network average · 128 events each (64 + 64)".
3. **Level 3:** the same 8 θ positions, with small bars for "raw target fraction m / 64".
4. The lanes meet at the "Gaussian process" box, with the note "learns how levels relate".
5. The actual plot `docs/images/s1-initial-gp.png` at full width. It reveals in order: the known
   rate curve, the predictive mean and band, then the HF fractions.

**Spoken paragraph:**
> Next, a multi-fidelity Gaussian process, or M F G P, turns those predictions into a rate curve, with uncertainty.
> It gets three levels of evidence.
> First, the network's averaged prediction at eighty cheap settings of theta, using sixty-four
> events each, half of them as context.
> Second, its averaged prediction at eight richer settings, with a hundred and twenty-eight events
> each.
> Third, the raw fraction of target events that succeeded, at those same eight settings.
> These are three views of one simulator, not three different simulators.
> The Gaussian process learns how the levels relate, and interpolates the mean rate across theta.
> In the plot, you see the known rate, the model's mean and its band, and the raw fractions.
> The one-sigma band describes new noisy high-fidelity fractions, including fitted observation
> noise. It is not just uncertainty in the mean rate. The network's own uncertainty is not passed in.

**Source anchors:**
- `core/mfgp_pipeline.py`:
  - 80 LF × 64 events, split 32 context / 32 target; 8 HF × 128, split 64 / 64
  - three levels: LF CNP mean at 80 θ, HF CNP mean at 8 θ, raw fraction m/64 at the same 8 θ
  - the pipeline passes X, Y arrays to the Gaussian process, not the full CNP uncertainty
- `core/surrogate_mfgp.py` (multi-fidelity Gaussian process)
- `docs/images/s1-initial-gp.png`

**Optional label:** initial Gaussian process at θ ≈ 0.0101: mean 0.1826, variance 0.00144.

**Learning point:** the three levels are different readouts of the same simulator, combined into
one rate curve with an uncertainty band.

---

## S1-4. Choosing the next simulation

**Scientific question:** Where should the next expensive simulation go, and what does that buy?

**Visual plan:**
1. A loop diagram with five boxes, revealed in order:
   - score candidate θ by expected integrated variance reduction
   - pick the best θ
   - simulate 128 events (64 context, 64 target)
   - add the network mean and the raw fraction
   - refit the Gaussian process

   A small tag reads "network weights fixed".
2. A counter "×3" on the loop arrow.
3. The actual plot `docs/images/s1-ivr.png` at full width. It shows uncertainty before and after,
   with the three picks numbered 1–3.
4. Stat strip:
   - picks θ = −1, 0.29, −0.65
   - predictive integrated variance 0.00289 → 0.00220 (−23.9%)
5. A bridge card to the next part:
   - "Real LAr pilot: data · event model · validation"
   - "Gaussian process and active learning: not run on LAr yet"

**Spoken paragraph:**
> Where should the next simulation go?
> For each candidate theta, integrated variance reduction asks one question. If we simulated
> here, how much would the uncertainty across all of theta shrink? It picks the largest expected
> reduction.
> Then it simulates a hundred and twenty-eight new events there. It adds the network's prediction
> and the raw fraction, refits the Gaussian process, and repeats. The network itself is not
> retrained.
> Three picks: theta minus one, then 0.29, then minus 0.65.
> The first pick lies at the boundary. It was chosen for its expected uncertainty reduction,
> not because the true curve was known to be wrong.
> The saved predictive integrated variance fell from 0.0029 to 0.0022, about twenty-four percent.
> That's less uncertainty, not a proven gain in accuracy.
> The toolkit is general, and liquid argon is one application. In the real pilot that follows,
> only the data, event-model and validation parts run. There's no Gaussian process or active
> learning there yet.

**Source anchors:**
- `core/optimizer.py`: the candidate criterion is expected integrated latent variance reduction;
  the loop is select θ → 128 events (64 context / 64 target) → append HF CNP mean and raw fraction
  → refit, three times, with CNP weights fixed
- `notebooks/minimal_example.ipynb` (IVR trace)
- picks −1, 0.291139, −0.645570
- saved predictive integrated variance 0.00288925777 → 0.00219927960 (≈ 23.9%). This includes
  fitted observation noise and refitted parameters, and is distinct from the latent selection
  criterion.

**Scope:**
- A toy result, with no guarantee of improved accuracy.
- The coverage values (60 test trials: 66.7 / 93.3 / 100%) are omitted to keep the scene short.

**Learning point:** the next run goes where it most reduces uncertainty. That is an uncertainty
criterion, not an error oracle. The LAr pilot does not yet use this loop.

---

## Notes for root

- **Consistency with the reused LAr scenes:** they describe a context-free MLP for real LAr. S1-2
  says so explicitly ("here, context outcomes are inputs"), so the CNP mechanism and the LAr
  network do not contradict each other.
- **Downloaded MP4 subtitles:** the user asked for visible subtitles in the downloaded file. The renderer now burns English captions into the video pixels, independent of player support;
  the optional sidecar is off by default to avoid duplicates.
- **Pronunciation:** say "RESUM FLEX" for RESUM_FLEX. Speak θ and φ as "theta" and "phi". The
  spoken text above already uses the words.
- **Not claimed:**
  - an accuracy gain from IVR
  - a grid error equal to the Gaussian process error
  - training supervised by the true p
  - full LAr active learning
