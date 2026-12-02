## PASS: no blocking errors

I'm Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.

I read only the audit and the permitted public source files: `reader.py`, `event_cache.py`, `features.py`, `view.py`, `repeat_photons.py`, `scripts/export_counts.py`, `core/surrogates/score_stage.py`, `examples/lar_real/verify.py` and the selected `data.yaml`. I opened no raw files, cache directories, arrays or test results, and made no edits.

### The four quantities, checked against the code
1. **Raw optical-hit records (rows in `stp/optical`).**
   - `reader.read_arrays` (`reader.py:127–134`) checks that every hit row points to a known primary vertex.
   - `event_cache._read_file` (`event_cache.py:79–98`) maps hit rows to event rows and collapses them to one row per (event, detector) pair, storing how many hit records that pair had (`return_counts=True`).
   - Multiplicity is therefore kept per event and detector, but it is never used as the target. The audit's description is correct.
2. **Event label.** It is binary in every path:
   - `labels[rows] = 1` (`event_cache.py:97–98`);
   - `view.build_batch` passes no detector for `any_channel` (`view.py:234`), so `_labels` returns those any-detector labels (`view.py:257–263`);
   - `single_channel` filters to one detector and still produces 0/1;
   - `features.make_labels` uses `np.isin` membership (`features.py:269–273`).
   - The selected `data.yaml` sets `target: kind: any_channel` at lines 29–30.
3. **Per-voxel count k.** It is the sum of 0/1 labels over valid events:
   - `score_stage.py:103`: `np.where(event_mask, labels, 0).sum(axis=1)`;
   - `export_counts.py:22`: the same sum.
   - So the field named `hits` counts detected primaries, at most one per event.
   - `verify.py:31–37` independently computes `np.isin(vtx/evtid, unique(stp/optical/evtid))` from the raw records and checks it against the provider labels; line 53 checks it against the saved score k.
   - The audit's 3-photon example (2, 0 and 1 hit records → labels [1, 0, 1], k = 2, N = 3) is correct arithmetic.
4. **Repeated-photon count k/R** (`repeat_photons.py:122–124`).
   - Each repetition of a fixed photon counts at most once across all channels, via `np.unique(hit_event)`.
   - The per-detector counts (lines 132–140) first remove duplicate (event, photon, detector) rows, so they count repetitions in which that detector saw the photon, not raw step records.
   - The module docstring (lines 23–24) declares the campaign a test set, with no selection or tuning on it.
   - The audit's anchor `#L122` matches the code.

**"One event = one photon."** The audit is right that `reader.py:106–107` rejects only `n_part < 1`; nothing enforces exactly one primary. Its reliance on the approved `max_n_part == 1` metadata, and its wording that this "supports" the one-photon reading, are appropriately hedged. One primary per event does not by itself prove the primary is an optical photon, and the audit attributes that to the application's own description of the campaigns.

**Physics scope.** Saying that the label is only membership in the simulation's optical-hit output, and that the label code adds no detection efficiency, photoelectron conversion or threshold, is correct for the code I read.

### Precision notes (not blocking)
- **Table row "Optical-hit records … Preserved by the application":** the cache keeps only per-(event, detector) multiplicities. Hit times and wavelengths are validated but not stored (`event_cache.py:17–18`). Suggested wording: "multiplicity per event and detector is preserved; per-hit time and wavelength are not stored."
- **Two links are off by a line or so:**
  - `data.yaml#L29` points to `target:`; `kind: any_channel` is on line 30.
  - `event_cache.py#L89` points inside `_read_file`, which starts at line 79.

### Not independently checked
- **Pinned vs current commit:** that `31ee07f` and `265dc82` don't differ in the target path. My local copy contains `repeat_photons.py`, so it is the newer HEAD version. The unchanged-diff claim is the parent's report.
- **The metadata check:** the 120 cache-index entries with `max_n_part == 1`, which you supplied as approved material.
- **The three synthetic fixture tests:** reported as passing by the parent. I didn't run them.
- **Detector response physics:** what the upstream transport simulation already includes (efficiencies, thresholds). That needs the campaign configuration, which I didn't read.
- **Benchmark reproduction:** whether this pilot reproduces Ann's benchmark. It doesn't claim to, and I made no such inference.
