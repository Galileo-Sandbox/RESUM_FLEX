# RESUM_FLEX video series (four episodes)

**Status: PREVIEW.** 21 of the 27 narration clips are not synthesized yet. Previews play those scenes
silently with estimated timing, watermarked "PREVIEW · NARRATION PENDING · ESTIMATED TIMING". The earlier
single combined movie (`docs/media/framework-overview.mp4`) remains the historical release until the final
series audio exists.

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
holds static frames, and keeps each scene's whole clip at natural speed. It writes to a temporary
`.part.mp4`, validates it with ffprobe (1920×1080, audio stream, no subtitle track, length, chapter
count), and only then replaces the canonical file. The resulting `episode-N.render.json` records the
media hash, the narration-manifest hash and the producing source-file hashes. The file is named
`episode-N.mp4` only when every clip exists; otherwise it is `episode-N-PREVIEW.mp4`.

## Narration synthesis (not yet approved)

`tts_execute.py` is prepared for approval review and has not been executed. It defaults to a dry run.
A billable run requires the approved manifest hash, an approval reference and a machine-local credential
file path. The credential reaches `curl` only through stdin. The run respects the cumulative budget:
$13.40 already reserved plus $0.20 per attempt, at most $20.00, with 21 clips projected to $17.60.
