I found no blockers in the source or tutorials. Your two caption/spacing fixes in the working tree look right, but the same number-spacing defect is all over `release-verification.md`, plus one more in the LAr tutorial. This was read-only: no training, no test measurement, no reserved inputs.

## Your working-tree fixes (checked as a diff, not rendered)
- **Spaces:** both fixed in `framework-overview.md:82,84`.
- **Closing captions:** VTT cues 65–66 get `line:74%` and a `<c.closing>` class. `framework-overview.html` adds a matching `video::cue(.closing)` font size, and the renderer writes the same settings (`render_framework_overview.py:1713-1716`). The MP4 and narration are untouched. I haven't seen a screenshot of the result.
- **Scene 9 late frame:** the "Not supported" panel is there and readable: no partial optimizer/RNG resume, no warm start presented as resume, ambiguous interrupted training fails explicitly, no retry of a failed test attempt. That withdraws my earlier note about it.
- **Concurrent edits:** the dirty-file count went from 4 to 3 during my review, so I reviewed a moving tree. Re-check the final diff.

## Findings
1. **Missing spaces throughout `docs/release-verification.md`**, in the same pattern you just fixed:
   - Lines 20–27: "baseline30", "proposal300", "of24", "checkpoint270", "test:3", "hits102", "MAE0.03331566", "RMSE0.03477432", "Three128", "has8"
   - Lines 33–34: "approximately95%", "nominal95.45%"
   - Lines 49–53: "Opus5.5", "took389.793s", "about46s"
   - Lines 63–65: "carries25", "checks:62", "and10"
   - Lines 71–73: "Video:277.04s", "AAC48kHz", "3,138 and272s", "all67"
   - Lines 98–107: "MAE0.0105", "points: ,8 … and24", "record ,3×512", "best270", "CSV ,8"; ",8" also appears at 101 and 104; "to95%", "The3-voxel"
   - Line 113: "bounded580s"
   
   This is the public acceptance page. Fix: one pass adding a space between each word or punctuation mark and the number that follows it.
2. **`docs/lar-complete-example.md:68`** reads "its30-step budget"; it should be "its 30-step budget".
3. **Promise with nothing behind it, `docs/release-verification.md:78-79`:** "Independent final source/frame/transcript review and exact published-head CI inspection are recorded below after completion." Nothing is recorded below. Fix: add the record once it exists, or reword to "will be recorded after publication". No CI or merge success is claimed anywhere.

## Checked
- **Tutorials:**
  - `general-minimal-example.md` and `general-study-comparison.md` give independent calls for baseline, diagnose, propose, explicit trial, compare and export.
  - The S1 boundaries are honest: no partial resume, no LAr-style final test, no winner declared.
  - `lar-complete-example.md` covers baseline → proposal → trial → compare → `--resume` → select → finalize → export.
  - Both hosts are covered (`.agents/skills`, `.claude/skills`).
  - Its scientific caveats match the video and evidence: 3×512 −x scored, 3×128 +x excluded, `evt_test` unused, no sparse-region claim, no qualification, no test feedback into exploration.
  - `study-plugins.md` tables match the skill boundaries. The README links all three tutorials and the overview (lines 35–38).
- **Final-test guard, `examples/lar_synthetic/finalization.py:110-150`:**
  - It holds the operation lock and the selection lock, and only the frozen run can be finalized.
  - A partially published or incomplete attempt is terminal. A complete attempt only re-verifies its hashes and never rescores.
  - It rejects a changed selection or changed runtime packages.
- **No training after selection:** `training.py:160-161` refuses further training once a selection is frozen.
- **Finalization tests:** `test_finalization.py` has 10 tests covering no retry, worker failure that can't publish success, concurrency, selection corruption, partial-publication terminality, and the frozen-preparation refusal. I read the test names only; I didn't run them.
- **Captions vs transcript:** the saved VTT has 67 cues, ordered with no overlap, the longest 8.1 s, ending at 276.05 s. The transcript has 41 sentences, the last at 272.6–276.1 s, so they agree.

## Not verified
- I found the archive of partial outputs at `training.py:324-336`, but did not confirm the numeric three-retry cap in source.
- I didn't read `bootstrap.py`, `final_evaluation.py` or `lifecycle.py` beyond the module docstring and greps.
- I didn't compare storyboard scene-by-scene against the VTT text, or check copied delivery receipts against their recorded hashes.
- I can't listen to the audio.

Reviewer identity: **claude-opus-5-5 (Opus 5.5)**, recorded in the final tool output above. I can't read the exact per-session token counts (modelUsage) from inside this session; take them from the session record.
