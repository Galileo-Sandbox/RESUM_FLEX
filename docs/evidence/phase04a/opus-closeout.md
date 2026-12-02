**Verdict: PASS.** I found no remaining concrete blockers for the 04a closeout. It was read-only: I used Read, Grep and Glob only, and ran no tests, agents or network calls. I went over the 120 s limit, so the coverage limits below matter.

## Blockers from my earlier review, now fixed
| Earlier blocker | Status |
|---|---|
| `release-verification.md` had no 04a section | **Fixed.** `docs/release-verification.md:10-51` adds the section: commit f1f93cb, application `31ee07f`, and links to the S1, LAr training, delivery and paper results. It discloses the poor validation MAE of 0.3111 and lists the test failures openly. `:155-158` maps scenes 06–11 to the no-flag pinned route and the unchanged phase03b evidence, and recommends `--framework-source integrated` for new runs. The old "remaining phase 04a" line is gone; `:128-131` now marks phase03b as earlier. |
| 146-failure claim had no evidence | **Fixed.** `application-comparison.json` lists 146 integrated and 147 Ann failing node IDs, `integration_only: []`, and one Ann-only failure (the archive's missing `.git`). Integrated: 237 passed, 146 failed, 2 skipped; Ann: 236, 147, 2. `framework-integration.md:81-86` now says "pinned framework schema" and "observed causes" instead of claiming every cause. |
| Matrix gates pending | **Closed** (see the next section). |
| Committing the delivery arrays | **Matches precedent.** `phase04a/delivery/` has the same `*.npz`/`*.png` set as `phase03b/clean-delivery/`. `final-report.json` records mode integrated, commit f1f93cb, `dirty: false`, application 31ee07f. |

## The test logs match the stated counts
- **NumPy 2, full run:** the progress dots add up to 686 tests, 680 passed and 6 failed. The failures are 2 notebook journey tests and 4 `test_mixup_shared_training_and_checkpoint` cases. The follow-up logs show 2 + 4 passes; 680 + 2 + 4 + 3 oracle cases = 689.
- **NumPy 1, full run:** 689 tests, with 682 passed, 5 failed and 2 skipped (the "notebook environment" guard and the missing `nbclient`). The follow-up logs show 4 + 2 passes, giving 687 passing.
- The 3-test difference between the two runs fits the 3 oracle cases already being inside the NumPy 1 run.
- The docs say "each full suite ran once; initial failures and affected-case reruns are preserved" and do not imply one clean run.

## The two test corrections are justified precision bounds, not hidden regressions
**`tests/test_surrogates.py:321-325`**
- The failure is identical on untouched Ann and on both integrated runs: `47.37249568155878 == ...879` and `73.41329945041208 == ...207`.
- That is a 1-ulp difference (about 7e-15 absolute, about 1.5e-16 relative). It comes from the online `+=` in `core/surrogates/training.py:217` versus Python 3.12's compensated `sum()`.
- `rel=1e-14, abs=0` leaves about 70× headroom and still catches any real problem. The integer `events` total stays exact.

**`tests/test_last_layer.py:151-157`**
- The Ann log and the integrated NumPy 1 log show the same maximum difference, `1.72394488e-08`.
- The mismatches are off-diagonal covariance entries close to zero (about 1e-16 and 1e-28); the diagonal is 1 because the prior precision is 1.
- `atol = float32 eps` (1.19e-7) leaves about 7× headroom. `rtol=1e-4` still applies to the O(1) entries, so the check is not loosened in any meaningful way.

## The two items I had not checked before
- **I2 (studies comparability):** passes. `examples/lar_synthetic/studies.py:123-128` adds framework commit, mode (historical runs default to `pinned`) and `source_sha256` to the compatibility key. So `compare` refuses to rank runs whose framework source differs (`:174-176`).
- **A4 (practice-truth focal guard):** passes. `core/surrogate_cnp.py:266-269` raises when `focal_gamma != 0` with practice-truth, and the default practice path keeps the original Normal objective. `tests/test_integration_compatibility.py:193` tests this.

The no-flag commands still take the historical pinned route, and the video narration is unaffected.

## Optional wording fixes (not blockers)
1. `application-comparison.json` was run against the "working merge preceding f1f93cb", but the docs say "against this integration". The JSON states this, so it is honest; adding "(pre-commit merge; schema/model source unchanged in f1f93cb)" to `framework-integration.md:83` would be more exact.
2. `framework-integration.md:84` is an unusually long Markdown line. Cosmetic only.

## Coverage limits
- The pass logs (`*-fixed.log`, `numpy2-notebook-enabled.log`, `review-core-regressions.log`) contain only progress dots. They show no command or node IDs. The counts match, but I could not confirm from the logs which 3 tests are the oracle cases, or which checkout the Ann logs ran in beyond the test code they show.
- I did not recompute `delivery-sha256.json`, re-run the paper parity check, or read the S1, paper or LAr training JSONs beyond what the docs link. I did not open any reserved outcomes.
- The 67 adapter tests: I checked the pass count only (67 dots in `lar-installed-adapters.log`).
