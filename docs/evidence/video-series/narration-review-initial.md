## Verdict: FAIL, with three narrow fixes before synthesis

I'm Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.

**What I read:**
- `author-storyboard.md` and `episodes-3-4-narration.md`;
- in `demo/`: `narration-input.json`, `results.json`, `verification.json` and the two reconstruction plots;
- `docs/lar-target-audit.md`, which I reviewed earlier in this session.

This review covers narration text and plots only. I assessed no audio, layout, playback or caption timing, and I made no edits, renders or speech-synthesis calls.

### Required fixes
1. **Episode 4 §2: the narration puts corrected wording in the agent's mouth.**
   - It says the agent "explains that the IVR trace shows the integrated predictive variance falling".
   - But `narration-input.json` notes: "Host originally called the IVR trace an average; corrected to integrated predictive variance."
   - In a segment presented as a recorded session, don't attribute the corrected term to the agent. Move the sentence into the narrator's voice, e.g. "It explains the grid error and the IVR trace. That trace is the integrated predictive variance: it falls, which means less uncertainty, not proven accuracy."
2. **Episode 4 §5: "The documentation lists the input and output fields for each skill" is not supported by anything I was given.**
   - That is exactly the typed-interface claim you asked not to invent.
   - Either drop it, or anchor it to a specific verified document before synthesis.
   - The neighbouring sentence "Each supported study supplies its commands, accepted settings and result files" is milder, but it also needs a source check by whoever owns the capability map.
3. **Episode 3 §4: the two residual plots use different colour scales.**
   - The baseline colour bar spans about ±0.03 (`baseline-reconstruction.png`); the trial's spans about ±0.05 (`trial-reconstruction.png`).
   - Shown side by side, the trial's larger errors look visually comparable to the baseline's.
   - Add a visible "colour scales differ" note, or re-render both from saved arrays on a common scale.

### Checks that pass
- **Episode 1:**
  - The 47-word opening is correct.
  - Reusing the whole IVR clip under a "Next: Episode 2" card (option 1) avoids cutting speech at an estimated boundary.
  - The storyboard's reuse table still says "IVR trimmed at 268.6 s". That is superseded, so make sure the implementation follows option 1.
- **Episode 2:** the corrected count insert matches the audit:
  - 2, 0 and 1 records give labels 1, 0, 1, so k = 2 and N = 3;
  - the label is any-channel membership;
  - building the label adds no photoelectron or electronics model, and which detector effects the simulation includes is left to its campaign configuration;
  - k/R appears only in the upstream test tool, which the pilot doesn't use.
- **Episode 3 numbers** (`results.json`):
  - Grid error: 0.010492767600452532 for the baseline and 0.013768344527559045 for the trial, a difference of +0.0032756.
  - The comparison is `compatible: true` with `winner: null`.
  - The seeds are initialization 0, training sampling 0 → 1, grid context 123, GP data 0 and IVR 0. The only config change is `training.seed`.
- **What the narration says changes and what stays fixed:** "the fitted Gaussian process and its chosen points may still change" is borne out. The baseline picked θ = −1, 0.291, −0.646; the trial picked −1, −0.671, +1.0.
- **Residual descriptions** (checked against the plots and the proposal rationale):
  - Baseline: strongest underestimate near θ ≈ −0.3; slight overestimate (up to +0.024) for θ > 0.36 at negative φ.
  - Trial: two underestimate regions, one near the peak.
- **Interpretation:** the narration says this tests sensitivity to training sampling, not architecture, and that one repeat doesn't measure robustness.
- **Continuity:** the baseline value 0.0105 equals Episode 1's saved value, as expected with the same seeds. The evidence for Episode 3 is the new run (hash `55ac…`), with the trial at `ea50…`.
- **Episode 4 turns** (match `turns[]`, the invoked skills, and the scope checks in `verification.json`):
  - Turn 1: `run-study` → `pixi run demo`.
  - Turn 2: `diagnose-study`, read-only verified.
  - Turn 3: `propose-study-trial`, saving one file with the baseline hash, `training.seed` 0 → 1 and the rationale; not executed.
  - Turn 4: `execute-study-trial` runs the trial and then the comparison. Execution and comparison were authorized together, and there is no per-stage re-approval.
- **Prompt excerpts:** all are labeled as edited, and none changes the meaning.
- **Who decides what:**
  - The human chooses the physics question, target, split, exposure, resources and scope, and decides whether a change is useful.
  - The agent does bounded execution, keeps evidence and makes proposals.
  - "A successful command is not proof" is present.
- **Application support claims:**
  - The synthetic LAr profile supports proposal, execution, comparison, selection and final evaluation.
  - The real LAr integration supports its fixed pilot and inspection only.
  - Nothing claims an autonomous real-LAr workflow.

### Not independently checked
- **The full session trace** (`session.json`), including the omitted turn 02b, where the recorder allowlist was corrected.
- **What the comparison tool actually checks**, i.e. whether it covers "same source" as well as grid and configuration.
- **The capability-map asset**, which is still pending.
- **The skill documentation** behind fix 2.
- **Audio, voice, layout, caption timing and playback** for all four episodes.
