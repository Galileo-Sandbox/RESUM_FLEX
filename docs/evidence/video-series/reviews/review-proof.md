<!-- Rendered review: local paths normalized; original receipt retained locally. -->
# Independent review: visual redesign proofs

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.
I am not the author (the author session is `96fce23f-…`).

**Scope:**
- Read: `out/cover.png`, `out/capabilities.png`, `out/interaction.png` and `production.md`.
- Compared against:
  - `docs/contracts/study-capabilities.json`;
  - `docs/evidence/video-series/demo/narration-input.json`.
- Checked the image SHA-256 hashes against `production.md`.

**Not reviewed:**
- `motion-proof.mp4` or the motion polish now in progress;
- the unrendered series;
- audio and narration;
- the sources of the rejected earlier visuals.

No images or sources were changed, nothing was rendered, no network or API calls were made, and no private data was read.

## Verdict: PASS on facts, with one readability fix and one log correction

None of the three stills makes a false scientific or capability claim.

## Required
1. **Readability (`interaction.png`).**
   - The embedded saved plot fills only about 850 × 290 px of the 1080p frame. Its axis tick labels and colour-bar values are about 9–10 px high, too small to read in video.
   - `production.md` lists this as a known limit. The user explicitly asked for larger readable text, and the bottom and right of the frame have free space.
   - Fix: enlarge the plot panel, or crop it to the panels the narration discusses. Do not shrink the other text.
2. **Stale log (`production.md`).**
   - The "Outputs" table and the "Blocker" section still say `out/interaction.png` is the superseded "one approval" version and that the corrected file exists only in `staging/`.
   - But `out/interaction.png` and `staging/interaction.png` now have the same SHA-256 (`4daa34eb…`), and the image shows "run + compare, one request". The corrected file has evidently been published.
   - Update the log so the provenance record matches the files.

## Checked and correct
- **`capabilities.png` support dots** (document overview, meant to be zoomed in motion).
  - All 13 skills appear, and every dot matches `integrations[].skills` in the contracts JSON:
    - S1: run, inspect, diagnose, compare, propose, execute and export.
    - Synthetic LAr: all skills except `run-lar-real-pilot`.
    - Real LAr pilot: run-study, `run-lar-real-pilot` and inspect only.
  - "real LAr: fixed pilot + reading its saved results" is correct.
  - "Independent skills: start at any one whose inputs exist" is correct, and nothing implies a mandatory sequence or a per-step approval prompt.
  - The S1 example strip matches the recorded proposal: saved S1 run, seed 1, reason → `propose-study-trial` → proposal file with baseline hash and `training.seed 0 → 1`, "saved, not executed".
  - "full input/output fields live in docs/contracts" is correct.
  - The skill names are legible at 1080p. The small support dots are distinguishable because the legend sits directly below them.
- **`interaction.png` demo facts:**
  - Labeled as an edited replay.
  - Host details are correct: Claude Code CLI, `claude-opus-5-5`, source `b1a38e3`.
  - The prompt is marked as an edited excerpt and keeps the stated limits (no source changes, no additional runs).
  - The flow `run-study` → S1 default preset → `pixi run demo` matches turn 01. The actual command also had `--output-dir`, which an edited replay can reasonably omit.
  - Outputs: `minimal_example.executed.ipynb` and `study-result.json` with grid MAE 0.0105 (0.010492767600452532).
  - The plot is the actual baseline reconstruction.
  - Turn 4 reads "run + compare, one request", which is correct.
- **`cover.png`:**
  - The title text is present, with the subtitle "CNP → MFGP → Active Learning".
  - The four numbered steps are correct, including "IVR: choose the next query", and the label reads "largest expected uncertainty reduction".
  - The episode chips match the series.
  - The θ axis is marked "(schematic)".

## Not blocking (for the user to confirm)
- **Cover title form.** The title appears as a "RESUM_FLEX" eyebrow above the heading "Surrogate Modelling and Optimization", without the colon. If the user wants the literal one-line form "RESUM_FLEX: Surrogate Modelling and Optimization", confirm with them.
- **Event-probability curve on the cover.** It is drawn as a 1-D function of θ. The real event probability depends on θ and φ, and Episode 1 shows both. The "(schematic)" label covers this, but the true relationship is shown in Episode 1, not on the cover.
- **Agent's answer in `interaction.png`.** "The answer names what CNP, MFGP and IVR produced and points to these plots" restates what the prompt asked for. The supplied evidence (`narration-input.json`) does not include the agent's response, so I could not confirm the answer did this.
