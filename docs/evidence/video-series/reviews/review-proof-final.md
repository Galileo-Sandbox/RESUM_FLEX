<!-- Rendered review: local paths normalized; original receipt retained locally. -->
# Independent follow-up review: closing the two findings

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.
I am not the author.

**Scope:**
- Only the two findings in `review-proof.md`, which stays unchanged.
- Read: the new `out/interaction.png`, `production.md`, and the crop and tick code in `src/interaction.py` (lines 136–158).
- Checked SHA-256 hashes.

No other images or sources were reviewed. Nothing was rendered or edited. I make no assessment of the motion proof, playback or audio.

## Verdict: PASS. Both findings are closed.

### 1. Readability of the plot in `interaction.png`: closed
- The card now shows 2 of the 3 saved panels: "CNP estimate" and "Estimate − truth".
- The θ and φ ticks (−1, 0, 1) and the colour-bar values are now about 20–23 px, readable at 1080p.
- Nothing overlaps or is clipped, and the card ends above the caption band.
- **No invented values:**
  - The heatmap and colour-bar pixels are crops of the actual `baseline-reconstruction.png`, cut inside the plot borders (rows 32–317). The source aspect ratio is kept.
  - The tick positions follow linear calibrations measured from the source plot's own ticks:
    - probability 0.35 → 0.05 at y 66 → 282 (36 px per 0.05);
    - residual +0.03 → −0.03 at y 64 → 284.
  - The relabelled ticks (0.1, 0.2, 0.3; +0.03, 0, −0.03) all lie within the original linear colour bars.
- A visible note says "2 of its 3 saved panels, enlarged; pixels unchanged, axis labels re-set for legibility".
- The rest of the scene (prompt, limits, `run-study` → S1 default → `pixi run demo`, grid MAE 0.0105) is unchanged.

### 2. Stale production log: closed
- The `production.md` output table now matches the files on disk:
  - `out/interaction.png` = `a22c3f28…` (revision 3);
  - `out/motion-proof.mp4` = `b6d58997…` (revision 2);
  - cover and capabilities hashes unchanged.
- Earlier interaction versions are recorded as archived: r2 `4daa34eb…`, and r1 `ea13a14c…`, the "one approval" version.
- The old blocker is now marked resolved, and the staging copy is gone.

**Trivial note:** the log says the residual panel spans x 813–1089, while the code crops from 814. This one-pixel difference has no effect on any value.

## Still outside this review
- The cover and capabilities stills (accepted earlier), the motion revision, the full series, narration and audio.
- My earlier non-blocking notes stand unchanged:
  - the form of the cover title;
  - the schematic 1-D event-probability curve on the cover;
  - the agent's answer, which is not in the supplied evidence.
