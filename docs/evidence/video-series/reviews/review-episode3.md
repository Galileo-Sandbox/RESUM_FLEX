<!-- Rendered review: local paths normalized; original receipt retained locally. -->
# Independent review: Episode 3 preview

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.
I am not the author (author session `96f…`).

**Scope:**
- Episode 3 entries in `docs/media/series/narration-manifest.json`.
- `docs/evidence/video-series/demo/{results.json,narration-input.json}`.
- Stills `e3-e3-{baseline,one-change,trial,outcome-mid}.png`.
- `scripts/video_series/scenes_e3.py` and `plots.py`, only for the residual source and colour limits.

**Not covered:**
- Audio, voice and timing. All Episode 3 clips are `missing`; the timing is estimated.
- I edited, rendered and called nothing, and read no private data.
- Earlier Episode 1 and 2 findings are not reopened.

## Verdict: PASS

## Checked and correct
- **Residual maps** (`baseline`, `outcome`):
  - The maps come from the saved `grid_residual` arrays [θ, φ], read in `plots.py`. The code asserts that each array's mean absolute value equals the recorded `grid_mae`.
  - The display puts θ on x and φ on y.
  - The estimate panel is the analytic truth plus the saved residual, and the residual is defined on screen as "estimate − known", so blue means the estimate is too low.
  - Baseline: the strongest underestimate is near θ ≈ −0.3, and the slight overestimate is at large θ with φ < 0. Both match the proposal's recorded rationale (minimum at θ = −0.288, overestimate for θ > 0.36 at negative φ).
  - Follow-up run: there are two underestimate regions, one near the peak (θ 0.2, φ −0.2).
- **Shared colour limits.** All residual maps, including the baseline still, use one scale, ±0.055 (`RLIM`), labelled "shared scale". Both runs' values fall inside it, so the colours compare directly.
- **Numbers:**
  - Grid error 0.0105 vs 0.0138 (0.0104927676 → 0.0137683445).
  - Δ = +0.0033, labelled "higher error with seed 1".
  - All match `results.json`.
- **The one change** (`one-change`):
  - Only the training sampling seed changes, 0 → 1, which matches the `config_diff` and the `rng` blocks.
  - The other four seeds are locked: initialization 0, evaluation grid 123, GP data sampling 0, next-point selection 0.
  - The slide states "fitted GP and chosen points may still change", which is true: the trial's picks differ.
  - The proposal file shows the baseline fingerprint `55acafd586e8…`, `training.seed 0 → 1` and the reason, marked "saved · runs nothing by itself".
- **Comparison** (`trial`):
  - The baseline is untouched and the follow-up runs in a fresh folder.
  - The compatibility check shows `compatible: true`, matching `results.json`.
  - "same recorded source" is the documented contract claim. I did not independently check the comparison code.
- **Interpretation** (`outcome`):
  - "one seed pair: can't establish which is reliably better".
  - "tests sensitivity to training sampling, not architecture".
  - "typical seed-to-seed variation: more seeds, declared in advance".
  - "synthetic known-truth grid · not a detector test".
  - The slide claims no winner and does not mention initialization changing.
- **Layout:**
  - Captions are at most 2 lines and sit in the band from about y 932 to 1055.
  - All labels, pills and colour-bar ticks sit above y 885 and are readable.
  - Nothing overlaps, and arrows and connectors meet box edges.
  - The preview badge is on every scene.

## Non-blocking precision note
"evaluation grid seed 123" is the seed of the context set drawn for the grid readout (`rng.grid_context`). The grid positions themselves are fixed. The label is not false, so no change is required.
