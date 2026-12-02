I've finished revising the overview source, but I have not rendered it. The MP4, captions (`.vtt`), transcript and storyboard in `docs/media/` are still the old phase 03b versions until you run the render command below. A stills-only pass finished without layout errors and measured the narration at **290.1 s** (180–300 s window). Ruff check passed. Nothing is committed.

## Authorship
I wrote all the revised wording and layout (Claude Opus 5.5, `claude-opus-5-5`), across this session and the 500 s attempt that timed out. No script or narration came from the primary. The 03b scenes I didn't list below are the predecessor's work, unchanged.

## Files changed
- **`scripts/render_framework_overview.py`**
  - **Scene 01:** says "current phase 04c runs, plus clearly labeled historical examples".
  - **Scene 07 (baseline):** the integrated-source command `lar-research --framework-source integrated --output-dir outputs/lar-training/phase04c-baseline` and the actual 04c MLP/BLL plot. Figures shown: MAE 0.311, bias +0.309 dense / +0.315 sparse, 0/24 inside the 95% interval, residual–y r −0.973. Also the clean framework `4d8eef3` and application `31ee07f`.
  - **Scene 08:** now a six-beat model-choice scene in place of the old 30→300-step trial:
    - The host chose the Fourier-θ field and kept every hyperparameter. Photon positions are not encoded. The proposal holds the full before/after model.
    - It ran in a fresh folder with the same LF training and selection, the same HF voxels and the same donors.
    - Table of actual numbers: MAE 0.311 → 0.290, bias +0.294 / +0.281, 0/24 inside in both, r −0.964, mixed NLL unstable in 24/24 voxels (conclusion withheld), best step 30 = last step.
    - Ends with `winner: null`, exploratory, "not proof of superiority".
  - **Scene 10 (select/finalize):** opens by saying no 04c model has been selected or finalized and the 04c test outcomes stay reserved. Only an explicit request opens the cohort, at most once. The step-270 result and 3/3 inside at MAE 0.033 are labeled "HISTORICAL 03b example … not 04c" on screen and in the narration.
  - **Scene 11 (export):** labeled "Shown: HISTORICAL 03b delivery, not 04c"; the narration now also says mixed NLL depends on posterior draws.
  - **Scene 12 (recap):** points to the integrated-source LAr guide and the model-choice doc.
  - **Other changes:** the default speech rate went from 205 to **225** to fit the budget, and I trimmed a little wording in scenes 02, 05 and 09. Transcript and storyboard headers record the revision, and the storyboard JSON points to the archive.
- **New assets:** `docs/media/framework-assets/lar-04c-{mlp,field}-diagnostics.png`, byte copies of the two runs' `diagnostics.png` with matching hashes. I overwrote none of the old assets.
- **Docs:** `framework-assets/PROVENANCE.md` (new 04c section), `framework-overview.md` (scope, authorship, claims, how to regenerate), and `framework-overview.html` (note plus a link to the archived 03b overview).

## Render command
```bash
cd /tmp/resum-flex-04c && FRAMEWORK_FFMPEG_DIR=/home/yuema137/.cache/rattler/cache/cached-envs-v0/ffmpeg-6f7aba847560f762/bin outputs/lar-runtime/environment-integrated/bin/python scripts/render_framework_overview.py
```
This one command writes the MP4, captions, transcript and storyboard (`.md` and `.json`) together, so they will match the source.

## Remaining issues
- **Frames not inspected:** I viewed none of the stills, so possible crowding is unchecked. Worth checking first:
  - scene 08, beats 4–6 (picture, two tables and the bottom note together);
  - scene 10, beat 1 (the 04c note sits on the right where the historical map appears later);
  - scene 11 (the new label under the third chip).
- **Rate sounds different:** at 225 wpm the narration will sound a bit faster than the 03b video. If you change `--rate`, recheck the 300 s limit.
- **Missed edit:** one replacement didn't apply. The Uncertainty panel in scene 11 does not get a "Mixed NLL is draw-sensitive" row; that point is narrated only.
- **Recovery scene unchanged:** my planned wording about verifying the recorded source and the exact subprocess retries was not applied.
- **Docs you need to update:** `docs/release-verification.md` still needs a 04c scene → claim → evidence table. The new scene order is 01–07 as before, then 08 model choice, 09 recovery, 10 select/finalize (historical), 11 export (historical), 12 recap.
- **`framework-overview.md` still has the old "Known limitations" bullets** (03b caption refresh and recovery abbreviation). Revise or remove them after you render.
- **Not my edit:** `docs/evidence/phase04c/recompute.py` shows as modified; I didn't change it.
