## Verdict: FAIL, with two blocking on-screen label fixes

I'm Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`. I read only the 10 listed preview frames and `subtitle-safe-area-preview.png`, and made no edits.

Still images can't tell you anything about the audio, voice, pacing, or how captions and reveals are timed against the speech. That needs a separate playback and listening check.

Both fixes are label-only. The approved narration doesn't need to change.

### Blocking
1. **`preview_04_02.png`: the first loop box says "score each θ: expected latent variance cut".**
   - To particle physicists, "cut" means a selection requirement, so this reads as "a cut on variance".
   - It also drops "integrated", which is the core of the criterion: the expected reduction of variance over all θ. That is also why the first pick can land on the boundary.
   - Suggested label: "score each θ: expected drop in variance, integrated over all θ".
2. **`preview_04_05.png`: the stat card labels 0.00289 → 0.00220 as "saved predictive variance".**
   - It's an *integrated* predictive variance: the predictive variance integrated over θ ∈ [−1, 1].
   - The right-hand panel on the same frame shows a predictive standard deviation of about 0.038, i.e. a variance of about 0.00144. A viewer comparing the two finds a factor-of-2 mismatch.
   - Relabel as "saved integrated predictive variance (over θ) −23.9% · picks used latent criterion".

### Checks that pass
- **Cover, `preview_00_00.png`:** the title and subtitle are clear.
- **Agenda, `preview_00_05.png`:**
  - Part 1 is events → CNP → MFGP → IVR / next θ, Part 2 is the liquid-argon pilot, and Part 3 is agent operations.
  - All three are shown in order before any LAr scene, and the arrows connect cleanly.
- **Probability vs rate, `preview_01_06.png`:** the map of p(θ, φ) and the curve averaged over uniform φ ∈ [−1, 1] are shown as separate objects. The curve's peak of about 0.195 at θ ≈ 0.2 is consistent with the bump.
- **CNP, `preview_02_05.png` and `preview_02_07.png`:**
  - Context events (θ, φ, X) go through the encoder and mean pool into the trial summary, labeled "θ from the trial". The target event carries φ only.
  - The training badge is correct, and the slide says "true probability not used".
  - The grid error is 0.0105 against the known probability.
- **The three GP levels, `preview_03_04.png`:** all three are complete and correct (80 settings with 32 + 32, 8 settings with 64 + 64, and the raw fraction m/64 at the same 8). The arrows meet the box edges.
- **Band meaning, `preview_03_07.png`:** "±1σ band: new noisy fractions, incl. fitted noise; network uncertainty not passed in" is correct, and all 8 HF crosses are present.
- **IVR results, `preview_04_05.png`:** the picks −1, 0.29 and −0.65 match the numbered stars.
- **Bridge, `preview_04_06.png`:**
  - The real LAr pilot is shown as photon data → event model → validation.
  - "MFGP / IVR: not run yet" is a dashed box with no connecting arrow.
  - "The toolkit is general · liquid argon is one application."
- **Subtitle safe area:**
  - The caption band in `subtitle-safe-area-preview.png` starts at about y = 900.
  - The lowest content in every new frame ends at or above about y = 865, so the burned-in captions won't overlap it.
- **Layout:** no text overflow, cramped boxes, or arrows crossing labels in any of the new frames.

### Not blocking (optional)
- **Acronyms on screen:** "CNP" (`preview_02_05.png`) and "IVR" (`preview_04_02.png`) appear without their full names; only MFGP is spelled out (`preview_03_04.png`). A small subtitle with "conditional neural process" and "integrated variance reduction" would help viewers who mute the sound.
- **Naming the rate consistently:**
  - In `preview_01_06.png`, the r(θ) box could say "right panel", matching the "left panel" pointer in the middle box.
  - In `preview_03_07.png`, the saved plot calls the known rate t̄(θ) rather than r(θ).
- **Scene counter:** `subtitle-safe-area-preview.png` shows "07 / 09". If the reused LAr scenes are re-rendered, check that their counters read "/ 13".
