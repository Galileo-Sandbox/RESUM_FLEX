# RESUM_FLEX video series (four episodes)

**Status: in production, not final.** All 27 narration clips are being re-recorded in the adopted calm
voice ([audio-profile.json](audio-profile.json): stock `sage`, `gpt-4o-mini-tts-2025-03-20`); the six
older brisk clips are not reused. The series becomes final only when all 27 clips exist and the four
episodes have been exported and pass the audio and video checks below. Until then:
- the canonical files do not exist yet;
- the earlier silent, watermarked previews (`episode-N-PREVIEW.mp4`, records in
  [history/](history/)) remain historical evidence of the visuals only;
- the earlier single combined movie (`docs/media/framework-overview.mp4`) remains the historical release.

The final files will be `media_root/series/episode-1.mp4` … `episode-4.mp4`, each with
`episode-N.render.json` (video) and `episode-N.audio.json` (audio) receipts in this folder.

Every visual was authored and rendered by Claude Opus 5.5. Production details, review corrections and
hashes are in [PRODUCTION.md](PRODUCTION.md). The authoritative spoken and caption text is
[narration-manifest.json](narration-manifest.json).

## Episodes and chapters

| Episode | Purpose | Chapters |
|---|---|---|
| 1 · Surrogate Modelling and Optimization (CNP → MFGP → Active Learning) | The complete S1 example: simulated events, CNP event probabilities, MFGP rate curve with uncertainty, and IVR choosing the next simulation | Cover · Events and rates · CNP · MFGP · Active learning with IVR |
| 2 · The Liquid-Argon Optical Map | The fixed real-data development pilot: what is counted, the MLP and its rate, the data split and kept-apart checks, the result and its uncertainty. Not a reproduction of Ann's benchmark | Cover · Question · Hit records vs detected photons · Model · Data · Checks · Result · Uncertainty · What was checked |
| 3 · Read the Results, Decide What to Try Next | Read the saved S1 baseline, change only the training sampling seed, compare fairly: higher grid error, no winner from one seed pair | Cover · Baseline · One change · Fair comparison · What changed |
| 4 · Work with the Research Agent | Edited replay of a recorded Claude Code session (run, inspect only, propose only, run + compare from one request), what you can ask for, and who decides what | Cover · Turn 1 · Turn 2 · Turn 3 · Turn 4 · Capabilities · Responsibilities · Get started |

Each MP4 carries these chapters in its metadata, and captions are burned in (English, at most two lines,
inside the bottom 150 px). The exact chapter start times are in `episode-N.render.json`.

## Rendering

Source lives in `scripts/video_series/`. Outputs go to the scratch roots named in the ignored machine-local
`storage.local.toml`:
- `media_root/series/`: episode MP4s;
- `media_root/series-audio/`: new narration clips;
- `cache_root/series-frames/`: captured frames;
- `proofs_root/series/`: stills.

The demonstration checkout comes from its `video_demo_checkout` key.

```bash
python scripts/video_series/narration.py          # regenerate the narration manifest (dry budget summary)
python scripts/video_series/episode.py N          # export episode N (1-4); --stills for one still per scene
python scripts/video_series/export_svg.py         # docs/figures/study-capability-map.svg
python scripts/video_series/synthesize_series.py  # dry-run request plan
python scripts/video_series/tts_execute.py        # dry run of the narration executor (see below)
```

`episode.py` places beats on pauses measured in the actual audio. It captures only frames that change,
holds static frames, and keeps each scene's whole clip at natural speed. It refuses a final export while
any clip is missing; `--allow-preview` makes a silent, watermarked preview instead.

**Audio mastering** (`audio_master.py`, plan in [audio-plan.md](audio-plan.md)):
- Each whole clip gets one static gain to −18 LUFS and is placed at its measured timeline position,
  inside an exact frame-quantized scene slot (800 samples per frame).
- The episode track then passes through a true-peak limiter only. There is no compressor, tempo change,
  per-sentence gain or pause edit, so clip and frame times do not move.
- A different target needs `--target` plus `--target-justification` (a series-wide measurement).

**Export gate:** the MP4 is written to `.part.mp4` and checked. Only then does it replace
`episode-N.mp4`. The checks:
- video: ffprobe (1920×1080, audio stream, no subtitle track, length, chapter count);
- the limited WAV: integrated −18 ± 0.5 LUFS, true peak ≤ −1.5 dBTP, every clip within ±1 LU, pauses
  within 20 ms;
- the AAC decoded back from the MP4: the same loudness and true-peak checks, zero-lag alignment with the
  WAV, and pauses within 50 ms. Lossy coding moves quiet word tails at the detection gate by up to
  40 ms in tests.

The receipts record the media, narration-manifest, voice-profile and source-file hashes.

**Audio receipt** `episode-N.audio.json` (read it with `episode-N.render.json`):
- `final` is true only if every mastering, limited-WAV and final-AAC check passed.
- `clips[]`:
  - `request_sha256` is the synthesis request identity (the file name).
  - `source_audio_sha256` is the sha256 of the exact MP3 bytes that were mastered. The two are
    different things.
  - `static_gain_dB`, and source, limited-WAV and final-AAC loudness.
  - Pause counts at each stage: `pauses_unchanged_after_gain` (exact), `pauses_within_20ms_limited_wav`
    and `pauses_within_50ms_final_aac`, with the largest boundary shifts.
- `mastering_checks`: aggregate checks, including `pauses_unchanged_after_gain`.
- `limited_wav.checks` and `final_aac.checks` (with `alignment_lag_samples`).
- `limiter`: how much was limited.
- `mastering`: target, ceiling, both pause tolerances and `pause_tolerance_note`.

**Why two pause tolerances:** boundaries are compared at the −45 dBFS gate, shifted by each clip's
gain.
- **Mastered PCM (WAV): 20 ms,** two 10 ms analysis frames. The limiter's release moved one boundary by
  20 ms in the prototype.
- **Final AAC: 50 ms.** In measured tests lossy coding moved two pause starts by 40 ms, because quiet word
  tails sit at the gate. Onsets and frame energies stayed within 0.2 dB, and the decoded AAC aligns with
  the WAV at zero samples of lag.

## Narration synthesis

`tts_execute.py` runs only with the approved manifest hash and an approval reference. It reads the
machine-local credential file inside its transport and passes it to `curl` through stdin; the key never
enters arguments, environment, logs or the author session. Budget: $13.40 already reserved plus
27 × $0.20 = **$18.80** of the $20.00 authorized, with each attempt recorded in
`media_root/series-audio/cost-ledger.json` before its request. Do not run `narration.py` while synthesis
is in progress: recording the new clips as cached would change the approved manifest hash.
