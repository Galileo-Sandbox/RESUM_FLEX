<!-- Rendered review: local paths normalized; original receipt retained locally. -->
# Independent close-out: Episode 1 and Episode 2 science findings

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.
I am not the author (author session `96f…`).

**Scope:**
- Closes only the three findings in `review-episode1.md` and `review-episode2.md`. Those files are unchanged.
- Sources read:
  - `scripts/video_series/narration.py`: the Episode 1 IVR trace beats, the Episode 4 inspect beats and the Episode 2 close beat;
  - `scenes_e1.py`: the trace label;
  - `scenes_e2.py`: the result-panel key logic.
- Stills read: `e1-e1-ivr-mid.png`, `e2-e2-result.png` and `e2-e2-close-mid.png`.

**Acceptance covers** the new source, stills and narration text only. It does **not** cover the preview MP4s, which may still be the older encode, or the final media, audio or timing. I rendered, edited and called nothing.

## Verdict: PASS. All three findings are closed.

1. **The Episode 1 trace is now labelled as integrated predictive variance.**
   - The still's card reads "saved integrated predictive variance" with the subtitle "over θ; includes observation noise; not the criterion" (`scenes_e1.py:316`).
   - The narration now says "the predictive variance integrated over theta, which also includes fitted observation noise and changes as the model is refit" (`narration.py` around line 104).
   - The Episode 4 inspect beats use the same term (lines 241–242) and keep "does not establish better accuracy".
   - The values (0.0029 → 0.0022, −24%) are unchanged and correct.
2. **The Episode 2 scatter key no longer describes the wrong panel.**
   - From beat 4, when the scatter replaces the interval panel, a fade covers the interval and constant cards (`scenes_e2.py` around lines 290–296).
   - They are replaced with "scatter: one teal dot per voxel · observed (x) vs predicted (y), per 1,000" and "dashed diagonal = perfect prediction · no intervals on this panel".
   - The still confirms it. Nothing overlaps, and the remaining cards (0.70 vs 0.51 per 1,000, constant better on count log-probability, correlation ≈ 0, about 6 detections, about 26% too high) are unchanged and correct.
3. **The Episode 2 close now gives both reasons for not reproducing Ann's benchmark.**
   - The narration says "Ann's completed benchmark outputs were not available, and our pilot settings also differ, so this is not a reproduction of her full benchmark" (`narration.py` around lines 164–165).
   - The close card carries the same wording; it is visible, faded, behind the episode-3 transition in `e2-e2-close-mid.png`.
   - The caption is one line, inside the caption band.

No remaining blockers from these findings.
