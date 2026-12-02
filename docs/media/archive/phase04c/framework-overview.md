# RESUM_FLEX framework overview video

[Play with captions](framework-overview.html) · [MP4](framework-overview.mp4) ·
[WebVTT captions](framework-overview.vtt) · [Transcript](framework-overview-transcript.md) ·
[Storyboard](framework-overview-storyboard.md) ([JSON](framework-overview-storyboard.json))

A narrated overview (290.091 s, rendered from measured narration at 225 wpm; 1920×1080, H.264
yuv420p + AAC, faststart) of the framework and both bundled examples. The phase 03b original
(277 s) is preserved unchanged in [archive/phase03b](archive/phase03b/README.md).

1. Pipeline CNP → MFGP → IVR; architecture; independent operations (unchanged).
2. General S1 example and seed-repeat trial (historical 03b runs; the integrated 04a S1 run
   recorded identical grid MAE, GP posterior and IVR trace).
3. LAr, current phase 04c: integrated-source preparation and MLP/BLL baseline
   (`--framework-source integrated`, clean framework `4d8eef3`, application `31ee07f`), then the
   host's model choice: Fourier-θ field/BLL with every hyperparameter retained, a canonical
   before/after proposal, explicit execution and read-only comparison.
4. Stage recovery; selection, one final test and export shown as a **separate, labeled
   historical 03b example** (300-step MLP). No 04c model has been selected or finalized; 04c
   test outcomes remain reserved.

## Authorship

Original script, narration, storyboard, layout and renderer: **Claude Opus 5.5
(`claude-opus-5-5`)**, phase 03b. Phase 04c revision (the model-choice scene, current/historical wording and labels,
04c assets and this page): **Claude Opus 5.5
(`claude-opus-5-5`)** in a separate author session. The primary agent supplied no script or
narration. Narration is synthesized locally with libespeak-ng (`en-us`); no network or speech API.

## Evidence

Current 04c numbers: `outputs/lar-training/phase04c-{baseline,field}/training-report.json`, shipped
as `docs/evidence/phase04c/{baseline,field,comparison,independent-oracle,proposal}.json`.
Historical numbers: `docs/evidence/phase03b/`. Plot copies and hashes:
[framework-assets/PROVENANCE.md](framework-assets/PROVENANCE.md). Storyboard `evidence` columns
name the field for every scene.

Claims and limits stated in the video:

- 04c baseline MLP/BLL, 30 steps: MAE 0.311, bias +0.309 dense / +0.315 sparse, 0/24 inside 95%,
  residual–y r −0.973.
- 04c field/BLL, same hyperparameters, LF training/selection, 24 HF voxels and donors: MAE 0.290,
  bias +0.294 / +0.281, 0/24 inside, r −0.964; mixed NLL unstable 24/24 in both, conclusion
  withheld; best step 30 = last step in both (possibly undertrained); `winner: null`. One seed;
  validation guided the proposal; exploratory. Not a photon-position encoding, not a GP rate
  model, not proof of superiority. Other families: `docs/framework-integration.md`.
- Historical 03b final test (separate archived example, not a 04c result): step 270, 3 × 512-photon
  voxels, 3/3 inside conditional 95% intervals, MAE 0.033; 3 × 128-photon voxels excluded;
  `evt_test` unused; no sparse-region claim.
- Synthetic LF support models: no detector qualification, no fair comparison to LF2 + HF rate
  models. Intervals exclude donor Monte Carlo error, training variability and misspecification;
  mixed NLL is draw-sensitive. Test results never steer a study.

## Regenerate

Maintainer tool; requires Pillow, FFmpeg/FFprobe and the local libespeak-ng library.

```bash
FRAMEWORK_FFMPEG_DIR=/path/to/ffmpeg/bin outputs/lar-runtime/environment-integrated/bin/python \
  scripts/render_framework_overview.py
```

Edit scenes, narration (`Beat.caption`; `Beat.say` overrides pronunciation only) and layout in
`SCENES` inside `scripts/render_framework_overview.py`. `--stills-only` writes one preview PNG per
beat to a temporary folder without encoding. The renderer measures each synthesized narration
segment and derives slide timing, WebVTT cues, transcript times and storyboard times from those
actual durations; it refuses totals outside 180–300 s (`--rate` changes the speech rate, default
225; the 03b original used 205). Output depends on the installed espeak-ng and font versions, so byte-identical output across
machines is not expected.

## Interval naming

The video, its captions and the historical source plots say "95%" for the final-test and
validation intervals. That label rounds the nominal two-sigma probability, 95.45%. Shipped
final CSVs that name these columns `lower_2sigma` / `upper_2sigma` use the precise label. The
historical artifacts shown here are retained unchanged. That includes
`outputs/lar-delivery/test-predictions.csv`, which still names the columns `lower_95` / `upper_95`.

## Known limitations

- The recovery scene abbreviates later-stage handling: prediction, score and
  benchmark subprocess retries archive partial outputs (at most 3); notebook/report
  verification is re-executed from verified stage evidence.

- Speech is synthesized locally; some terms use spelled-out pronunciations. No independent
  subjective listening assessment is claimed.
- Motion is limited to cross-fades and progressive reveals between static slides.
- Long captions are split by character count, so intra-sentence cue boundaries are approximate;
  sentence boundaries match measured audio.
