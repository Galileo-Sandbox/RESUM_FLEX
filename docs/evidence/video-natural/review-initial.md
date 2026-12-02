Local filesystem paths are normalized in this rendered review; original session receipts remain local.

## Verdict: CHANGES_REQUESTED

No finding is severe. Three medium problems should be fixed before rendering. This review covers the scene source, the storyboard, the real-pilot evidence and the stills. There is no final audio or movie yet, so I can't vouch for voice quality, playback or timed captions. That gate is still open and isn't a reason to block this review.

### Medium
1. **The intro wrongly says a Gaussian process makes the rates** (scene 01, `scripts/render_framework_overview.py:491-494`, and the step-1 boxes). Beat 2 says "A Gaussian process turns them into rates, with uncertainty." Every run shown later (the synthetic MLP, the field model and the real pilot) uses the Bayesian last layer instead. CLAUDE.md calls the Bayesian last layer the approach under test and the Gaussian process the baseline. Suggested wording: "A Bayesian last layer, or a Gaussian process, turns them into rates with uncertainty."
2. **The translated request is worded differently in different places** (scene 05, line 955). The screen shows "Send an agent to test performance on the real data." `docs/evidence/real-pilot/README.md:6` and `docs/lar-real-pilot.md:60` both say "Assign an agent…". Since this is labeled as the actual user request, use one wording everywhere.
3. **Units don't match on the results screen** (`preview_04_07.png`). The plot axes are in %, so the dots sit near 0.12%. The tiles and narration say "1.19 per 1000" and "0.70 vs 0.51 per 1000", and the plot legend says "123/96000". A viewer has to convert units in their head. Add a small note such as "0.1% = 1 per 1000", or label the tiles in %.

### Minor
4. **The comparison with Ann's study is explained too narrowly** (scene 05, beat 8). The script says there's no comparison because her outputs aren't available. That suggests the comparison would be valid if they were. `docs/lar-real-pilot.md:92-98` says the settings differ (low-fidelity training only, a smaller network), so a comparison would be invalid anyway. Add "and its settings differ."
5. **The plot card has wasted space and small text** (`preview_04_07.png`). There are about 100 px of empty card under the legend. The plot's own axis labels and legend are small at 1080p. Crop the card or enlarge the plot.
6. **The workflow strip in scene 06 isn't labeled synthetic** (`preview_05_04.png`). The eight boxes, including "Finalize once" and "Export", carry no "synthetic" label; only the bullets below do. The narration line "The real pilot has no test step" has no on-screen text either.
7. **The coverage line doesn't state the result** (scene 05, beat 7). The narration says 27 of 32 where "roughly 95%" was expected, but never says that's 84%, below the expected coverage. One short clause would do.
8. **Scene 04's example prompt names a different run folder.** The prompt says `outputs/lar-training/baseline`, but the run shown is `phase04c-baseline`. It's labeled as an excerpt, so this is acceptable.
9. **A framework commit mismatch in the docs, outside the video.** `docs/lar-real-pilot.md:130` says "framework 6531bbe", while `acceptance.json` records `a929404`.

### Checks that passed
- **Pilot scope:** 64 low-fidelity training voxels, 8 low-fidelity predictions, 32 high-fidelity scored voxels at 5,000 photons each, and 112 recounted files all match `acceptance.json` and `verification.json`.
- **Metrics:**
  - Observed rate 1.19 per 1000 (191 hits in 160,000 photons): matches.
  - Average error 0.70 for the model vs 0.51 for the constant: matches.
  - Interval coverage 27/32 at 95.45%: matches.
- **Honest framing:**
  - Screen and narration both say the constant baseline did better.
  - "Final test not evaluated" and "reserved outcomes read: 0" are on screen.
  - The replay is labeled "same environment".
  - There is no claim of matching Ann's results.
- **Synthetic-only steps:** trial, finalize, recovery and export are labeled synthetic in the narration and bullets (apart from item 6).
- **Prompt labels:** the actual request is clearly labeled apart from the example prompts.
- **Commands:** every `pixi` task shown exists (`demo`, `lar-research`, `lar-train`, `lar-select`, `lar-finalize`, `study-export`, `lar-real-pilot`), and so does every flag shown for `trials.py` and `bootstrap.py`.
- **Layout:** the request/action panel (steps 0–3) comes before the large results plot (step 4 onward). In the seven stills I reviewed, nothing overlaps or is clipped.

The findings are also written to `local reviewer notes`. I didn't change any code or assets.