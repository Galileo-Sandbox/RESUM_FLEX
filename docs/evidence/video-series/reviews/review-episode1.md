<!-- Rendered review: local paths normalized; original receipt retained locally. -->
# Independent milestone review: Episode 1 preview

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.
I am not the author; author session `96f…` made all sources, frames and the movie.

**Scope:**
- Episode 1 entries in `docs/media/series/narration-manifest.json`.
- Decoded movie frames `e1check/t60.png`, `t95.png` and `t180.png`.
- Stills `proofs/series/e1-e1-mfgp.png` and `e1-e1-ivr-mid.png`.
- The data sources of `scripts/video_series/plots.py`.
- Facts checked against `docs/evidence/phase04a/s1-result.json` and the public S1 code I reviewed earlier.

**Not covered:**
- Audio, voice and lip/caption sync. Within-scene timings are estimates.
- Frames I didn't view, including the cover and the CNP grid-result frame.
- I rendered, edited, ran and called nothing, and read no private data. Earlier review records are unchanged.

## Verdict: CHANGES REQUIRED (one blocker)

### Blocker: the variance trace is labelled with the wrong quantity
- **Where:** `e1-e1-ivr-mid.png`, right-hand card titled "saved predictive variance", and the matching IVR narration beat ("The saved trace tracks … predictive variance").
- **Problem:** the values 0.0029 → 0.0028 → 0.0024 → 0.0022 come from `ivr_trace` and are *integrated* predictive variance over θ ∈ [−1, 1]. Each is the average pointwise predictive variance × 2.
  - Called plain "predictive variance", they conflict by about a factor of 2 with any per-θ variance a viewer reads from the band. For example, the initial GP variance at θ ≈ 0.01 is about 0.0014.
  - I raised this same issue on the earlier IVR slide and it was corrected there.
- **Fix:** relabel the card "saved integrated predictive variance", and say "integrated predictive variance" in the IVR narration.
  - The IVR clip is still unsynthesized ("missing"), so this costs no audio rework.
  - The note "includes observation noise; not the criterion" is correct and should stay.

### Checked and correct
- **Events and rate scene** (`t60`, reused audio):
  - The peak is 0.4 at θ 0.2, φ −0.2.
  - Each event's outcome is 0/1, and the drawn events are labelled as an illustration.
  - The slide states that the event probability depends on θ and φ.
- **CNP** (`t95`, marked "PREVIEW · NARRATION PENDING · ESTIMATED TIMING"):
  - One trial's labelled context events feed encode → average into a trial summary → decode with the target event's φ only.
  - The narration says θ enters through the context summary.
  - The narration's 0.0105 matches `s1-result.json` (`grid_mae` 0.010492767600452532).
  - The grid frame was not viewed, so I can't confirm how the repeated-θ grid readout looks on screen.
- **MFGP** (`t180` and the still, reused audio):
  - Three levels: CNP average at 80 settings × 64 events, CNP average at 8 settings × 128 events, and the observed target-event fraction at the same 8 settings.
  - "three summaries from one simulator" is stated.
  - The plot is cropped from the saved notebook figure (`plots.py`, `notebook_figure`/`gp_panel`), not re-simulated.
  - The band is labelled "new noisy high-fidelity fractions, incl. observation noise", and the narration says the network's own uncertainty is not passed in.
- **IVR:**
  - The criterion is stated as "largest expected reduction", kept distinct from the saved trace ("not the criterion").
  - The picks are θ = −1.00, 0.29 and −0.65, so the first pick is −1, at the boundary. The narration and the plot label say it was "chosen for expected reduction", not because the curve was known to be wrong.
  - −24% matches 0.002889 → 0.002199 (23.9%), and is stated as "less uncertainty, not a proven gain in accuracy".
  - "network not retrained" is stated.
  - Episode 1 also states that there is no Gaussian process or active learning on liquid argon.
- **Captions:**
  - They are at most 2 lines, large and readable, in a band from about y 932 to 1055.
  - They clear all plot labels, legends and axis titles, whose lowest point is about y 888.
- **Pending versus reused clips:**
  - The manifest marks cover, CNP and IVR as `status: missing`. Events (44.16 s) and MFGP (66.216 s) are reused clips, identical to the old scenes.
  - The pending scenes I viewed carry the preview badge, and the reused scenes correctly don't.

### Non-blocking observation
In the IVR plot, the small red pick numbers baked into the saved figure sit next to the new numbered pick badges, so each pick is labelled twice. It is still readable.
