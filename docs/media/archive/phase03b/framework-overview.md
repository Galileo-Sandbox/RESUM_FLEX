# RESUM_FLEX framework overview video

[Play with captions](framework-overview.html) · [MP4](framework-overview.mp4) ·
[WebVTT captions](framework-overview.vtt) · [Transcript](framework-overview-transcript.md) ·
[Storyboard](framework-overview-storyboard.md) ([JSON](framework-overview-storyboard.json))

A narrated overview (about 4 min 37 s, 1920×1080, H.264 yuv420p + AAC, faststart)
of the framework and both bundled examples:

1. Pipeline: CNP → MFGP → IVR.
2. Architecture: framework core versus application adapters and presets; core and schemas
   import no optical modules; both hosts share the checkout skills.
3. Independent operations: run, inspect/diagnose, propose, execute trial, compare, recover,
   select, finalize once, export. Solid arrows are required order; dashed arrows are optional.
4. General S1 minimal example (`pixi run demo`) and its explicit seed-repeat trial.
5. LAr synthetic study: preparation, research baseline, diagnosis and proposal, explicit
   trial, descriptive comparison, stage recovery (not optimizer resume), selection,
   one final HF test, export, and scope/uncertainty/feedback limits.

## Authorship

The script, narration wording, scene order, storyboard, layout and renderer were authored
for this video by **Claude Opus 5.5 (`claude-opus-5-5`)**, working as the video author in
this checkout. No script was supplied. Narration is synthesized locally with libespeak-ng
(`en-us`); no network service or speech API is used.

## Evidence

Every number on screen is copied from saved development or final-report artifacts named in
the storyboard's `evidence` column, and every plot is a saved run figure. See
[framework-assets/PROVENANCE.md](framework-assets/PROVENANCE.md) for copied files and hashes.
The shown runs are `outputs/s1/delivery-{baseline,trial}`,
`outputs/lar-training/delivery-{baseline,trial}` and `outputs/lar-delivery`; on-screen
commands use the shorter output names and placeholders from the guides
(`docs/general-minimal-example.md`, `docs/lar-complete-example.md`).

Claims and limits stated in the video:

- S1 seed 0 → 1 changed grid MAE 0.0105 → 0.0138: a sensitivity signal from one repeat,
  guided by the analytical grid, not a ranking.
- LAr trial (`training.n_steps` 30 → 300) versus baseline on identical validation voxels and
  scoring: development evidence only; one seed; validation guided both the proposal and the
  selection; the comparison tool declares no winner.
- Final test: three 512-photon negative-x voxels scored once (3/3 inside conditional 95%
  intervals, MAE 0.033); three 128-photon positive-x voxels excluded and unmeasured; `evt_test`
  unused; no sparse-region claim.
- Synthetic LF support model: no detector qualification and no fair comparison to LF2 + HF
  rate models. Intervals exclude donor Monte Carlo error, training variability and
  misspecification. Test results never steer this study; test-informed ideas require a newly
  documented study and independent confirmation data.
- Recovery is stage recovery: no optimizer or RNG state is restored.

## Regenerate

Maintainer tool; requires Pillow, FFmpeg/FFprobe and the local libespeak-ng library.

```bash
FRAMEWORK_FFMPEG_DIR=/path/to/ffmpeg/bin .venv-notebook/bin/python scripts/render_framework_overview.py
```

Edit scenes, narration (`Beat.caption`; `Beat.say` overrides pronunciation only) and layout in
`SCENES` inside `scripts/render_framework_overview.py`. `--stills-only` writes one preview PNG per
beat to a temporary folder without encoding. The renderer measures each synthesized narration
segment and derives slide timing, WebVTT cues, transcript times and storyboard times from those
actual durations; it refuses totals outside 180–300 s (`--rate` changes the speech rate, default
205). Output depends on the installed espeak-ng and font versions, so byte-identical output across
machines is not expected.

## Interval naming

The video, its captions and the historical source plots say "95%" for the final-test and
validation intervals. That label rounds the nominal two-sigma probability, 95.45%. Shipped
final CSVs that name these columns `lower_2sigma` / `upper_2sigma` use the precise label. The
historical artifacts shown here are retained unchanged. That includes
`outputs/lar-delivery/test-predictions.csv`, which still names the columns `lower_95` / `upper_95`.

## Known limitations

- Captions were refreshed from the author's balanced `caption_chunks` function and
  the saved measured sentence times after rendering; no narration or video was
  changed. Intra-sentence boundaries remain approximate. Source metadata now uses
  the documented 300-step proposal filename for the shown LAr trial.
- The recovery scene abbreviates later-stage handling: prediction, score and
  benchmark subprocess retries archive partial outputs (at most 3); notebook/report
  verification is re-executed from verified stage evidence.

- Synthetic speech is intelligible but robotic; some terms use spelled-out pronunciations.
- Motion is limited to cross-fades and progressive reveals between static slides.
- Long captions are split by character count, so intra-sentence cue boundaries are approximate;
  sentence boundaries match measured audio.
