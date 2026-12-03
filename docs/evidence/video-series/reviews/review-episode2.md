<!-- Rendered review: local paths normalized; original receipt retained locally. -->
# Independent milestone review: Episode 2 (liquid-argon) preview

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.
I am not the author (author session `96f…`).

**Scope:**
- Episode 2 entries in `docs/media/series/narration-manifest.json`.
- Stills `e2-e2-{count,model,data,checks,result,uncertainty}.png`.
- `scripts/video_series/scenes_e2.py`, only the result scene's panel sequence.
- Facts checked against `docs/lar-target-audit.md`, `docs/lar-real-pilot.md` and `verification.json`, as reviewed earlier.

**Not covered:**
- Audio, voice and timing. Most clips are still `missing`; timings are estimates.
- The cover and close stills, which I didn't view.
- I read no raw or private data, and edited, rendered and called nothing.
- Episode 1 is not re-reviewed.

## Verdict: CHANGES REQUIRED (two blockers)

### Blocker 1: the colour key contradicts the plot on screen (`e2-e2-result.png`)
- The scene first shows the left panel (validation positions, intervals, constant line). From beat 4 on, it swaps to the right panel, predicted vs observed (`scenes_e2.py` around line 264–275).
- The colour-key cards stay on screen after the swap. They still say "purple: model, 95.45% interval · grey dashed: one constant rate".
- In the visible scatter, the grey dashed line is the y = x diagonal (perfect prediction), not the constant rate, and no purple intervals are shown. A viewer reading the key would misread the diagonal as the constant baseline.
- **Fix:** when the right panel appears, dim or replace those first key cards, and label the dashed line "diagonal = perfect prediction". The "right: observed vs predicted" card already exists.

### Blocker 2: the close implies a comparison that would be valid (e2-close narration, not yet synthesized)
- The close says: "Ann's completed benchmark outputs were not available, so this is not a reproduction of her full benchmark."
- That implies the only obstacle is missing outputs.
- `docs/lar-real-pilot.md` and the accepted earlier wording say the pilot's settings and training exposure also differ: LF-only training, a smaller network and a fixed prior.
- **Fix:** add "and its settings differ". The clip is not yet synthesized, so no audio is redone.

### Checked and correct
- **Count** (`e2-count`):
  - The example (2, 0 and 1 hit records → labels 1, 0, 1, so k = 2, N = 3, fraction 2/3) is marked as an illustration.
  - "label = any optical-hit record" is shown.
  - "no photoelectron or electronics model added" and "detector effects: set by the upstream campaign" are shown.
  - "repeated-photon k/R tool: separate, not used" is shown.
  - All of this matches the target audit.
- **Model** (`e2-model`):
  - Inputs are voxel centre, start offset from centre and momentum components. That is the real pilot's offset view, not absolute positions.
  - The MLP gives a per-photon p(detected), averaged into the voxel rate. The binomial count model is labelled "an approximation".
  - Input scaling is fitted on training voxels only, and "no labelled examples at prediction" is shown.
- **Data** (`e2-data`):
  - The translated request appears.
  - The split is described as reconstructed from the manifests with the declared algorithm and seed, and the original receipt as unavailable.
  - Test positions are excluded and their files never downloaded.
  - The cohort matches the evidence: 64 training voxels (1,500 photons each, 96,000 photons, 123 detected), 16 checkpoint voxels, 8 input-only voxels, and 32 high-fidelity voxels (5,000 photons each).
- **Checks** (`e2-checks`):
  - Checkpoint selection, development score and the unopened final test are kept apart.
  - Labels are used only after prediction, for scoring.
  - The 8 input-only voxels use their own photons.
  - In donor scoring, the target keeps its own centre and borrows another scored voxel's photon offsets and momenta, under the stated sampling assumption. It is described as the application's protocol.
- **Result** (`e2-result`), apart from blocker 1:
  - The 1.19 per 1,000 observed mean is correct.
  - Average error is 0.70 for the network vs 0.51 for the constant, per 1,000.
  - The constant also has the better count log-probability, and the caveat about its own fit uncertainty is shown.
  - Correlation ≈ 0, about 6 detections per voxel, and about 26% over-prediction all match the evidence.
- **Uncertainty** (`e2-uncertainty`):
  - Earlier layers are fixed and the last layer uses a Gaussian approximation.
  - The chain sampled weights → spread of rates → binomial-approximation counts → 95.45% nominal interval is shown.
  - "covered 27 of 32", against about 30 expected, with "order not meaningful" on the block row.
  - "Not included: earlier-layer uncertainty · finite donor sample · full model mismatch · prior sensitivity" is shown.
  - The scene is framed as "conditional intervals, not a full error budget".
- **Layout:**
  - Captions are at most 2 lines and sit in the band from about y 932 to 1055.
  - No caption covers plot labels or cards.
  - Arrows meet box edges.
  - The pending-narration badge appears on the new scenes, and the reused scenes (question, data, checks) correctly have none.
