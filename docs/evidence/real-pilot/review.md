# Independent summary and plot review

Chinese quotation is rendered in English here; the original JSON receipt is unchanged.

Reviewer: Claude Opus 5.5 (`canonicalModel: claude-opus-5-5`, first-party existing subscription). Scope: sanitized configuration summary, aggregate verification metrics and original derived plot. No code, raw files, event arrays or complete run receipts were supplied; this is not an independent implementation audit.

## Dispositions

- Accepted: lead with the negative model result and state the approximately 26% mean overprediction.
- Accepted: distinguish binomial count noise from uncertainty in the constant baseline rate.
- Accepted: plot the actual saved 95.45% predictive intervals, label them predictive, and move the legend below the axes. This changes presentation only.
- Accepted: scope exact equality to one fresh replay on the same CPU host and packages, now including eight input-only predictions.
- Already recorded: original split is reconstructed from the pinned config; Ann's saved split receipt and original completed benchmark remain unavailable. No claim of reproducing Ann's numbers.
- Already recorded: package versions, source/input hashes, cohort, commands, seeds and replay are distributed across named artifacts; the authorized summary payload omitted these full local records.
- Not adopted as measured results: reviewer estimates of calibration bins, uncertainty decomposition, significance, correlation limits and per-voxel likelihoods came from reading a raster plot and approximations. They are not production measurements or independently verified statistical tests. LF validation actually contains 39 hits, not the reviewer's inferred approximately 31.
- Deferred: donor-seed sweeps, stronger model comparisons and additional spatial analyses would be new development work, outside this fixed pilot. The constant is a simple comparison, not the toolkit's declared GP benchmark.
- Local detailed receipts deliberately retain exact commands and paths for reproducibility; public artifacts omit private paths and event-level arrays.

## Original review

I read only the three files. I ran nothing and edited nothing. Plan mode asks for a plan file, but you asked for no edits, so I didn't write one.

**Bottom line:** The main negative conclusion holds up, and the numbers I could check against each other are consistent. But the write-up undersells two failures that the materials themselves show:
- The model overpredicts the overall rate by about 26%, and most of that comes from the voxels it ranks highest.
- The error bars are mostly count noise, not model uncertainty.

The biggest leakage question can't be answered from here: does the reconstructed seed-42 split match the original?

## Scientific interpretation

1. **(High) The overall overprediction is a main result, but it is buried.** The model predicts 0.00150 against 0.00119 observed. That is about 240 expected hits against 191 observed, roughly −3.2σ on count noise alone. The constant expects 205 (about −1σ). Say this in words.
2. **(High) The model's spatial contrast is not in the data.** I read the plot and grouped the voxels into four bins of 8 by predicted rate (40,000 photons each):

   | Predicted-rate bin | Mean predicted | Pooled observed (hits) |
   |---|---|---|
   | Q1 | 0.087% | 0.115% (46) |
   | Q2 | 0.126% | 0.105% (42) |
   | Q3 | 0.160% | 0.155% (62) |
   | Q4 | 0.228% (≈91 expected) | 0.103% (41) |

   In the top bin the model predicts 2.2× what was observed. The largest per-voxel NLL terms (voxels 9, 31, 21, 19) are all high predictions with low counts. So the spatial structure is wrong in a confident way, not just weak. Suggested diagnostics on dev data only, with no tuning:
   - error against distance to the nearest LF training voxel;
   - rescoring with several donor seeds and reporting the spread (donor choice is variance the predictive distribution doesn't include);
   - MLP log-loss against the constant on LF validation, to tell "didn't learn on LF" apart from "didn't transfer to HF".
3. **(Medium) The predictive spread is mostly binomial noise.** The bar half-widths grow like √(count): voxel 6 (0.060%, ±0.035) and voxel 9 (0.237%, ±0.070) differ by a factor of 2.0, which is √3.95. Spread from the Bayesian last layer would grow roughly in proportion to p instead. Coverage of 27/32 at a nominal 95.45% has p ≈ 0.014 if voxels are independent, so it is unlikely to be chance. Report how much of the spread is model uncertainty and how much is count noise. The prior precision is fixed at 1 and was never tuned.
4. **(Medium) The test has little power, so state its scope.** The HF counts (1–12, mean 5.97, variance about 9.1) show only weak extra variation beyond binomial noise:
   - The dispersion is about 1.5 (χ² about 45–47 on 31–32 degrees of freedom, p ≈ 0.03–0.06).
   - Even a perfect model could reach only about r ≈ 0.6 at this exposure.
   - The 95% CI for r = 0.03 is about (−0.33, 0.38).

   "Little spatial agreement" is correct, but the stronger evidence is losing to the constant plus the Q4 result. Limit the conclusion to 123 training hits and these fixed settings.
5. **(Low) The checkpoint is at the edge of the budget.** Step 1000 is the last step, and LF validation expects only about 31 hits. Report the validation curve and don't present the choice as an interior optimum.

## Constant baseline logic

- **The baseline is sound.** It uses LF training data only and no HF information, so it is the right zero-skill floor.
- **The two NLLs are on the same scale.** A Poisson(6.4) model on the 32 counts I read off the plot gives 2.545, against 2.5457 reported. That only works if the binomial-coefficient term is included. Poisson at the plotted model means gives about 3.05, and mixing over the model's draws would plausibly bring that down to the reported 2.957.
- **Fix the wording "uses no fitted predictive uncertainty".** The plug-in baseline does have count noise; what it lacks is parameter uncertainty, which is only about ±9% with 123 hits.
- **Add the missing baseline metrics.** By my reconstruction, constant RMSE is about 0.00060 and coverage about 30/32. Without them, readers may judge 84% coverage as acceptable.
- **The constant is a floor, not the toolkit's declared GP baseline.** That is fine for a negative claim. Any future positive claim needs the stronger comparison.

## Leakage boundaries

1. **(High, can't verify here) Split reconstruction.** "Excluded reserved test" refers to the reconstructed assignment. Show that it matches the original, for example through a recorded assignment hash or partition counts.
2. **"Declared before outcomes" needs evidence.** For example, a hashed and timestamped declaration written before the first download.
3. **`reserved_outcomes_read: 0` is a self-reported counter.** Add a hashed list of downloaded files, a hash of the reserved set, and an explicit check that the two don't overlap.
4. **Donor transfer is safe only under conditions the summary should state.** Transferred φ must be generator-level, pre-detection inputs, with no filtering correlated with hits. Reserved voxels must not be in the donor pool.
5. **Two things are unstated:**
   - normalization fitted on LF training data only;
   - the role of the 8 "LF unlabeled input predictions".
6. **The 32 HF voxels are now seen development data.** Any adjustment made after this result counts as development, not validation.

## Reproducibility wording

- **Good:** it explicitly says this is not a reproduction of Ann's benchmark, makes no ranking claim, makes no cross-platform claim, and labels the prompt as illustrative.
- **"check that it reproduces" contradicts the non-reproduction statement.** Use "verify the counts and metrics and replay it identically".
- **"Independently" overstates the checks.** It is the same operator using a separate code path. The 2e-12 NLL check verifies arithmetic on the saved draws, not the predictions themselves.
- **"Exact equality" needs scope.** Say "bit-identical in one replay on the same host, same packages, single-thread CPU".
- **The verification JSON doesn't back most of the claims.** It lacks replay status, NLL agreement, coverage, r, predicted mean, commits, seeds, input hashes and units. That conflicts with "output contains … hashes". The field names are also asymmetric (`predictive_nll` vs `constant_count_nll`).
- **Public text should be rounded.** For example, 0.150% vs 0.119% and 2.96 vs 2.55 nats. Keep full precision in the JSON.

## User experience

- **The prompt drifts from what you asked.** You asked about performance. The prompt should lead with "compare against the constant baseline" and put verification second.
- **Keep the negative result prominent.** Verification detail (2e-12, bit-identical replay) can read as validation of the model, so lead with the negative result. The plot titles already do this well.
- **The summary is hard to read.** Words run together ("seed42", "within2e-12", "mean0.00119375"), and the text is a few dense paragraphs. The text uses fractions while the plot uses %. Restructure it into sections with a results table that has a baseline column.
- **`lar-real-pilot` needs several changes:**
  - State up front that it requires data access, and give a clear error when access is missing.
  - Keep the SSH settings in a user-local, git-ignored file.
  - Redact host, user and remote paths from the recorded commands.
  - Report download size and time; compute takes only about 12 s, so the download probably dominates.
  - Make `--offline` check cached files against their recorded hashes and record that it ran offline.
- **Confirm that naming the collaborator is cleared** for the public video.
- **Plot fixes:**
  - The bars show ±1 SD but coverage is quoted at 95.45%. About half the points fall outside the bars, which readers will misread.
  - Label the bars as predictive (model plus count noise).
  - Label the dashed line "constant baseline 123/96000".
  - The legend hides the bar tops for voxels 21, 22 and 25.
  - In the right panel, add the baseline line and r with its CI, and note that 1 hit equals 0.02%.
  - Add the binned calibration panel above.

## Review coverage limits

- I had no access to code, configs, run JSONs, logs, raw files or arrays.
- I could not check any of the verification claims: recount, replay, NLL agreement, hashes, zero reserved reads, declaration timing, split reconstruction, donor transfer, normalization and checkpoint curve. They are taken as reported.
- **Checks I could do from the three files alone:**
  - 64 + 16 + 32 = 112 files.
  - 191 / 160,000 = 0.00119375.
  - 123 / 96,000 = 0.00128125.
  - The observed counts read from the plot reproduce the reported HF mean and the constant MAE exactly.
- **How reliable my own numbers are:** the predicted values are read off the plot to about ±0.005%. My model calculations use Poisson at the plotted means, not the actual mixture. The tests assume independent voxels, and spatial correlation would weaken them.
- I did not assess the physics, the label definition, what LF and HF mean for this application, or whether the partition sizes fit its protocol.