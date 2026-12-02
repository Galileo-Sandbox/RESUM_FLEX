I've checked every still against the narration text, and found two required fixes. Before calling the checkpoint marker wrong, I confirmed the recorded scored step in `acceptance.json`.

## Still and renderer review: FAIL, two necessary fixes

I'm Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`, as in the previous review.

**Scope:** the 10 stills in `docs/evidence/video-natural/domain-stills/`, and `SCENES`/`scene_narration` in `scripts/render_framework_overview.py`. I made no edits, didn't re-render, made no API calls and read no raw data.

**Not assessed:** voice, pacing, how the estimated beat and caption timings line up with the audio, and the browser still. Those stay pending for the playback and listening gate.

### Necessary fixes
1. **Result slide (`06-result.png`): the provenance line is cut off by the stat cards.**
   - "Saved predictions: per-1,000 display of …real-data-pilot.png (percent), same verified counts" sits at y≈735. The five stat cards start at y=740, so the bottom half of the line is hidden.
   - Fix by shortening the picture (h ≈ 540) or moving the cards down; they currently end at 875, and there's room up to 880.
2. **Checkpoint timeline (`05-checkpoint-lanes.png`): the marker implies a quantity the evidence contradicts.**
   - The teal ring marks step 700 as the best step kept. But `docs/evidence/real-pilot/acceptance.json:140` records the scored metrics at `"step": 1000`.
   - A physicist will read the ring as "the best checkpoint was step 700". Move it to 1000, or drop it, or label the timeline "illustration".

### Verified on the stills and in the source
- **Science content:**
  - Each photon is one 0/1 event, and repeated hit records count once.
  - Observed fraction k/N, with Monte Carlo spread shrinking as detections grow.
  - The inputs are voxel centre, offset Δx and momentum p, scaled on training voxels only.
  - Per-photon detection probability, averaged over the voxel's photons into the voxel rate.
  - The scorer's count-model histogram is labeled "Illustration". No exact-binomial claim.
- **Data split:**
  - The actual request is labeled as an English translation.
  - The split is a reconstruction (seed 42), reserved test positions are excluded and not downloaded, and the selection seed is 20261202.
  - Bars are drawn to photon scale: 96,000 photons with 123 detected, 24,000, 12,000 and 160,000. All match.
- **Checks and donor scoring:**
  - Checkpoint choice, development score and the locked final test are drawn separately.
  - "At prediction time, labels are never inputs" is correctly limited to prediction.
  - The 8 voxels use their own photons, and the 32 follow the declared donor protocol with the equation (c_target, Δx_donor, p_donor). The sampling assumption is shown.
- **Result numbers:**
  - Observed mean 1.19 per 1,000 (191 / 160,000).
  - Average error 0.70 for the network vs 0.51 for the constant, and the constant has the lower −log P of the observed counts.
  - About 6 detections per voxel (191 / 32), and +26% mean over-prediction.
  - Observed points are teal and the predictive ranges purple.
- **Uncertainty:**
  - Earlier layers are fixed, and the last layer is a Gaussian around the trained weights.
  - Both distributions are labeled "Illustration", and the mixture P(k) is called the scorer's count model.
  - 27 / 32 inside, against an expected ≈ 30.5.
  - The "not included" box is kept separate from the "prior fixed at 1; sensitivity not tested" note.
- **Scope:**
  - The Gaussian process is confined to the toy ("LAr pilot: … no Gaussian process").
  - The synthetic follow-up is labeled "24 validation voxels · not real data". Its errors are labeled "probability error", there's no winner, and it "says nothing about the real data".
  - The example prompt says "Don't run it yet", and nothing implies a mandatory repeated approval.
- **Layout and narration:**
  - Apart from fix 1, no other text overflow, cramped box padding or arrow-label collisions.
  - All content ends above y=880.
  - The narration matches the accepted draft, except the RESUM FLEX and liquid-argon pronunciation substitutions.
