# Episodes 3 and 4: final narration

> **Partly superseded (2026-12-02).** Final wording, with the series consistency-audit corrections
> (grid error vs residual, "next-point selection seed", "one seed pair cannot establish which
> approach is reliably better", "fingerprint identifying the baseline file", "the saved
> predictive-variance trace from episode one"), is in `docs/media/series/narration-manifest.json`.
> The evidence note "the IVR term is integrated predictive variance" below conflates the IVR
> selection criterion (latent mean-rate variance) with the saved predictive-variance trace; do not
> reuse it. The frozen old opening is superseded by the approved title.


**Status:** ready for root and independent review before synthesis. Nothing is rendered or
synthesized. Author: Claude Opus 5.5 (`claude-opus-5-5`), session
`664798d2-3aab-4b9a-9e63-7300e1ea89a5`.

**Sources:**
- `docs/evidence/video-series/demo/narration-input.json`
- the two actual reconstruction plots, `demo/baseline-reconstruction.png` and
  `demo/trial-reconstruction.png`
- `author-storyboard.md`

The demonstration ran in Claude Code CLI with `claude-opus-5-5`, session
`b261f53d-6e8d-4120-9cd0-e2cfc53e5019`, at source `b1a38e3`. Its prompts were written for the
demonstration; they are not historical messages from the project owner. Coverage diagnostics
are not used anywhere below.

---

## Episode 3: Read the results, decide what to try next

**Cover:** "Read the results, decide what to try next · Episode 3 of 4". Contents: Inspect →
Propose one change → Run the trial → Compare fairly.

### 1. What the baseline shows

**Visual:** `baseline-reconstruction.png` at full width. Reveal the three panels in order:
known probability, CNP estimate, estimate minus truth.

**Labels:** "baseline · grid average error 0.0105"

> Start from a saved run of the small example, where the true probability is known.
> The left panel is the truth. The middle panel is the network's estimate. The right panel is
> their difference.
> The average absolute probability error on the grid is 0.0105.
> But the error has structure. Blue means the estimate is too low. The strongest underestimates
> sit at negative theta, around minus 0.3. At large theta and negative phi, it runs slightly
> high.

### 2. One question, one change

**Visual:** a row of five seed chips: initialization 0 · **training sampling 0 → 1** · grid
context 123 · GP data 0 · IVR 0. Only the second chip turns teal.

**Labels:** "only `training.seed` changes"

> Is that pattern a property of the model, or of which training events it happened to see?
> To ask that, change one thing only: the seed that samples training trials and events.
> Initialization, the evaluation grid, the Gaussian-process data sampling seed and the
> acquisition seed stay fixed. The fitted Gaussian process and its chosen points may still
> change because the trained network changed.
> The proposal is saved as a file, with that one-line change and its reason. It runs nothing by
> itself.

### 3. The trial and a fair comparison

**Visual:** two parallel paths, baseline and trial, each running "train → same grid". They meet
at a check card: "same grid · same config except one seed · same source → compatible".

> The trial trains again in a fresh folder. The baseline is untouched.
> Before comparing, the tool checks that both runs share the same grid, configuration and
> source, apart from the declared seed. Here they do.

### 4. What changed, and what it means

**Visual:** `docs/media/framework-assets/s1-training-seed-comparison.png`, derived from the
saved baseline/trial arrays on the same colour scale. The original notebook images are
preserved. Then the card "Δ = +0.0033 · higher error · no winner".

**Labels:** "one repeat ≠ robustness"

> With seed one, the grid error is 0.0138, higher than 0.0105.
> The residual map changes too. The trial underestimates in two places, including near the
> peak.
> So training sampling alone moves this error noticeably.
> This checks sensitivity to training sampling; it does not select a better architecture.
> Estimating typical seed-to-seed variation would need more seeds, declared in advance.
> This is synthetic, exploratory evidence on a known-truth grid. It's not a detector test.

**Spoken words:** about 290.

**Evidence:**
- `narration-input.json` → `comparison` (compatible true, 0.010492767600452532 →
  0.013768344527559045, difference +0.0032755769271065136, winner null)
- `narration-input.json` → `proposal.config_diff` and `proposal.rationale`
- the two plots above

---

## Episode 4: Work with the research agent

**Cover:** "Work with the research agent · Episode 4 of 4". Contents: Open the project → Ask
for a run → Inspect only → Propose, then authorize.

All prompt bubbles are labeled **"Recorded demonstration prompt (edited excerpt)"**. Each one
names its turn and the session, and its full text is in `narration-input.json` → `turns[].`

### 1. Open the project and ask

**Visual:** a host window frame, "Claude Code · claude-opus-5-5 · source b1a38e3". Bubble for
turn 1, edited excerpt: *"Run the complete general minimal example … with the default
configuration and a fresh output directory. Explain what the CNP, MFGP and IVR stages produced,
and point me to the plots."* Flow: request → skill **run-study** → configuration **s1 default**
→ command **pixi run demo** → saved notebook + plots.

> This episode shows a recorded session. The prompts were written for this demonstration.
> We open the project in Claude Code and ask for the small example, with default settings and a
> fresh output folder.
> The agent selects the shared run-study skill. It resolves the S1 default configuration and
> runs the project's own command. We don't have to remember flags.
> It saves an executed notebook and its plots, and points us to them.

### 2. Inspect only

**Visual:** turn 2 bubble, edited excerpt: *"Inspect that saved run only … Do not train, acquire
new points, install packages, or fill in missing measurements."* Flow: skill
**diagnose-study** → read-only diagnosis. A tag reads "no training · no acquisition · no
install".

> Next we ask only to inspect that run.
> The agent uses the diagnose-study skill, which reads the saved result and launches nothing.
> It explains the grid error and the IVR trace. That trace records integrated predictive
> variance. Its decrease means less model uncertainty, not proven accuracy.

### 3. Propose, but don't run

**Visual:** turn 3 bubble, edited excerpt: *"Propose one CNP training sampling-seed repeat … Save
the proposal … but do not execute it."* Flow: saved baseline + seed 1 + rationale → skill
**propose-study-trial** → proposal file. The proposal file shows a "baseline hash" chip and a
"training.seed 0 → 1" chip, plus a "not executed" stamp.

> Then we ask for one proposal, without running it.
> The agent quotes the residual pattern as its reason, and saves the proposal file. It records
> the baseline's hash, the single change of training seed from zero to one, and why.
> Nothing has run yet.

### 4. One authorization, two steps

**Visual:** turn 4 bubble, edited excerpt: *"Run the saved proposal … then compare it with the
baseline … You may carry out both execution and comparison without asking me to approve each
internal stage."* Flow: skill **execute-study-trial** → trial run → comparison: "0.0105 → 0.0138
· compatible · no winner".

> Finally, one request authorizes both the trial and the comparison.
> The agent runs the proposal in a new folder, then compares. It doesn't stop to ask again
> between stages, because we already said yes to both.
> The result is the one from episode three: higher error, compatible runs, no winner.

### 5. How the pieces connect

**Visual:** the external capability-map diagram,
`docs/figures/study-capability-overview.png` (paired with docs/figures/study-proposal-contract.png). Reveal in order:
- request → host selects a shared skill → application configuration → run outputs
- the S1 example row: saved run, seed 1, rationale → propose-study-trial → proposal file
  (baseline hash, config diff)
- two application columns: synthetic LAr and real LAr pilot

> The shared skills connect your request to the study’s supported operations.
> The host picks a skill. Inspection reads existing results; execution records new results
> in files you can open.
> For example, the proposal skill takes a saved S1 run, a seed and a reason. It returns a
> proposal file with the baseline's hash and the exact config change.
> The operations are shared, but support depends on the application. The bundled synthetic
> liquid-argon research profile supports proposal, execution, comparison, model selection and
> final evaluation. The real liquid-argon integration supports its fixed pilot and inspection
> of saved pilot results.
> Each supported study supplies its commands, accepted settings and result files. The
> documentation lists the input and output fields for each skill.

### 6. Who decides what

**Visual:** a two-column card, revealed row by row.

| You decide | The agent does |
|---|---|
| Physics question and target | Resolves skill, config and command |
| Split, validation, exposure | Keeps the declared split and scoring |
| Resources and scope | Runs bounded work, reports failures and gaps |
| Whether a change is useful | Summarizes, compares, proposes one change |
| How much to authorize | Follows that scope |

> So who decides what?
> You choose the physics question, the target, the data split, the resources, and what counts
> as a fair evaluation.
> The agent finds the supported command, runs it within the scope you set, checks the evidence,
> and proposes a change with a reason.
> Whether that change is scientifically worth it is still your call. A command that succeeds is
> not proof that the model is right.

**Spoken words:** about 590. That is above the 330 guide, as allowed for the real usage plus
the capability map.

**Evidence:**
- `narration-input.json` → `turns[]` (exact prompts, successful commands, invoked skills
  run-study, diagnose-study, propose-study-trial and execute-study-trial)
- `narration-input.json` → `notes`:
  - inspection launched no scientific run
  - the proposal turn saved one file
  - turn 4 authorized both execution and comparison
  - the IVR term is integrated predictive variance
- capability and schema references: docs/study-capabilities.md, docs/contracts/study-capabilities.md and docs/contracts/study-capabilities.json

**Not shown or said:**
- literal full command lines or paths
- coverage results
- the recorder's allowlist correction (not part of the user workflow)
- any claim that a full autonomous real-LAr workflow exists

---

## Corrections and notes for episodes 1 and 2

### Episode 2: count insert, corrected

This replaces the earlier sentence "It counts simulation hits, not electronics or
photoelectrons":

> Here's a small illustration. Three simulated photons leave two, zero and one optical-hit
> records. That's three records, but two detected photons. The labels are one, zero, one. So k is
> two, N is three, and the observed fraction is two thirds. In the pinned application, a label
> records whether a photon has any optical-hit record. Building that label adds no
> photoelectron or electronics model. Which detector effects the upstream simulation already
> includes depends on its campaign configuration. A separate, newer test tool in the upstream
> application also counts successes, k out of R, for repeated runs of one fixed photon. It is
> not part of this pilot.

### Episode 1: ending

Do not cut the IVR clip at a beat boundary estimated from character counts. That could clip
speech mid-word. Two options:

1. **Recommended:** reuse the whole existing IVR clip unchanged. Over its last beat, show a
   "Next: Episode 2 · LAr optical map" card. That beat's words ("In the real pilot that
   follows…") fit a series in which episode 2 follows.
2. If root wants different wording, synthesize one complete new IVR-ending clip. Never splice
   at an estimated boundary.

The new 47-word episode-1 opening from `author-storyboard.md` remains unchanged.

### Episode 2: other notes

- Reuse each existing LAr clip whole. Insert the corrected count clip as its own clip after the
  "What are we predicting" clip.
- The cover line and the one-sentence pointer to episode 3 are separate new clips.
