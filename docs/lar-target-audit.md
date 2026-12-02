# What the LAr optical-map model counts

The implemented pilot predicts whether a simulated primary photon produces at least one
optical hit in any detector. It then counts detected photons per voxel. It does not fit the
number of optical-hit records produced by each photon. This matches the selected application
configuration, not every possible definition of a detector optical map.

## Sources and versions

The pilot pins Ann's application to `31ee07fbc516222dea0e49050a208daa115321de`.
On this audit the public repository HEAD was
`265dc8271209eea7b9c7cc43bd1f151ada5b199c`. A source diff between those versions found no
changes in `reader.py`, `event_cache.py`, `features.py`, `view.py` or the selected
negative-x volume's `data.yaml`. The new commit adds a separate repeated-photon test-data
preparation tool; it does not change the pilot's target.

## Three distinct quantities

| Quantity | Meaning | Used by this pilot |
| --- | --- | --- |
| Optical-hit records | Rows in `stp/optical`, including detector IDs and repeated records for one event | Cache preserves multiplicity per event and detector, not per-hit time/wavelength; not the prediction target |
| Event label | One when the event has at least one hit in the selected detector set, otherwise zero | Bernoulli training label |
| Voxel detected-event count | Sum of event labels; each event contributes at most one | Count scoring and observed fraction `k/N` |

For an **illustrative** three-photon simulation, suppose the photons produce 2, 0 and 1
optical-hit records. There are three records, but labels are `[1, 0, 1]`, so `k = 2`,
`N = 3` and the observed detection fraction is `2/3`. This is an example, not a measured
voxel from the collaborator dataset.

## Exact application path

1. The selected [`data.yaml`](https://github.com/annkasch/legend-optical-map-ml/blob/31ee07fbc516222dea0e49050a208daa115321de/configs/voxel_sets_x-800-600_y%2B50%2B250_z%2B400%2B600_5mm/data.yaml#L30)
   sets `target.kind: any_channel`.
2. [`event_cache._read_file`](https://github.com/annkasch/legend-optical-map-ml/blob/31ee07fbc516222dea0e49050a208daa115321de/legend_optical_map_ml/event_cache.py#L79)
   maps hit event IDs to vertex rows, groups `(event row, detector)` with
   `return_counts=True`, and saves the multiplicities in `hits.npy`. Separately,
   `labels[rows] = 1` creates binary event labels. The data preparation does not discard
   all hit multiplicities.
3. [`view._labels`](https://github.com/annkasch/legend-optical-map-ml/blob/31ee07fbc516222dea0e49050a208daa115321de/legend_optical_map_ml/view.py#L257)
   returns those labels for any-channel prediction. With `single_channel`, it filters the
   detector and still makes a binary label. The alternate
   [`features.make_labels`](https://github.com/annkasch/legend-optical-map-ml/blob/31ee07fbc516222dea0e49050a208daa115321de/legend_optical_map_ml/features.py#L269)
   also uses membership, not the number of hit rows.
4. The integrated framework's `core/surrogates/score_stage.py` sums the binary labels over
   valid events. Its variable name `hits` therefore means detected events in this path,
   not optical-hit record multiplicity. The application's `scripts/export_counts.py`
   uses the same label sum for count-model datasets.
5. `examples/lar_real/verify.py` independently joins vertex IDs against unique optical-hit
   event IDs, counts the resulting positives, and compares them to provider labels and the
   saved count score. The pilot does not introduce a different target.

## Is an event really one photon?

This requires an input check; it is not true for every particle simulation. The reader checks
vertex/event identity and records the number of primary particles. Its general
`n_part > 0` check alone does not enforce a one-photon campaign.

For the recorded pilot, a read-only check of the existing cache index restricted to the
120 selected development files found 120 matching entries, with
`max_n_part == 1` for every entry. The application describes these as optical-photon
campaigns. That supports interpreting this pilot's event count as its primary-photon count.
No reserved raw files or repeated-photon test arrays were opened for the audit.

## Counts remain central

Training is event-level binary prediction. Validation is not just a seen/not-seen flag for an
entire voxel: it compares the observed number `k` of detected primary photons against the
model's count prediction for `N` simulated photons. The recorded HF development cohort has
191 detected events among 160,000 primaries. Its saved `hf_hits` field denotes those detected
events, not the number of raw optical-hit rows.

At current upstream HEAD,
[`repeat_photons.py`](https://github.com/annkasch/legend-optical-map-ml/blob/265dc8271209eea7b9c7cc43bd1f151ada5b199c/legend_optical_map_ml/repeat_photons.py#L122)
also counts successes across repeated simulations of the same fixed photon. It estimates
that photon's probability as `k/R`: each repetition contributes at most one any-channel
success, even if it has several hit records. Per-detector counts also count successful
repetitions, not raw repeated steps. This is a separate **test-only** campaign and is not
part of our pilot or a new source of tuning evidence. This audit read its code, not the
campaign data or test results.

## What this does and does not reproduce

The target and provider match the chosen Ann application configuration. Our LF-only
64-voxel training pilot is not Ann's complete benchmark: exposures, model sizes and prior
settings differ, and her completed reference outputs remain unavailable. The current model
does not predict per-photon hit multiplicity, the full vector of channel responses or
photoelectron yield. Those are different targets; they cannot be inferred from this
binary-label model merely by renaming its output.

Here, "detected" means membership in the simulation's configured optical-hit output.
The application label code does not itself add wavelength-dependent detection efficiency,
photoelectron conversion or an electronics threshold. Establishing which of those effects
the upstream transport simulation already includes requires its campaign configuration and
detector-response definition; the label construction alone cannot establish that physics.

## Checks performed

- Source audit of the pinned application, current upstream and actual saved pilot target.
- Existing cache metadata check restricted to the selected development file list.
- Ann's three existing synthetic fixture tests passed: repeated-hit label construction,
  cached-versus-raw label preservation, and repeated-photon count/feature construction.
- No model training, new scientific scoring or test-data access was performed.

Independent [source review](evidence/lar-target-audit/review.md): Claude Opus 5.5, PASS.
