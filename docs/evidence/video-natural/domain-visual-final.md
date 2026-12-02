## PASS: stills and scientific transcript

This covers the stills and the scientific transcript only. Voice, timing, listening and the browser check are still pending.

- **`06-result.png`:**
  - The cut-off provenance line is gone, and nothing overlaps.
  - The middle card now reads "0.70 vs 0.51 · error per 1,000 · model vs constant", which matches `verification.json`: 0.000701 and 0.000507 per photon, i.e. 0.70 and 0.51 per 1,000.
  - The plot, its legend and the five cards are clear of each other, and everything ends above y=880.
- **`05-checkpoint-lanes.png`:**
  - The best-checkpoint ring now sits on the last tick, step 1,000. That matches `acceptance.json:140` (`"step": 1000`), so the unsupported step 700 is gone.
  - The ring doesn't cover the tick labels or the caption.

The narration is unchanged, so my earlier transcript review still stands. I didn't make any edits or API calls.
