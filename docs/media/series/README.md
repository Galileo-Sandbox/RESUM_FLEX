# RESUM_FLEX video series (four episodes)

**Current delivery: speech-aligned captions at 1.1× playback.**
Each episode opens on its complete first slide and has a descriptive filename.
The current revision uses the existing calm `sage` recordings at **1.1× speed with
pitch preserved**, with captions timed from the spoken words. No new speech-synthesis request
or scientific experiment was made.

<!-- CURRENT_DELIVERY_TABLE -->
| Episode | Canonical file | Length | sha256 (prefix) |
|---|---|---|---|
| 1 · Surrogate Modelling and Optimization | `episode-1-surrogate-modelling-and-optimization.mp4` | 5:19.267 | `14ac3349ff13` |
| 2 · The Liquid-Argon Optical Map | `episode-2-liquid-argon-optical-map.mp4` | 8:05.667 | `ed3fec5cac12` |
| 3 · Read the Results, Decide What to Try Next | `episode-3-read-the-results-decide-what-to-try-next.mp4` | 2:39.600 | `f81653d84269` |
| 4 · Work with the Research Agent | `episode-4-work-with-the-research-agent.mp4` | 4:36.633 | `b3c85e45c761` |

Total length: **20:41.2**. Full hashes and exact chapter times are in
`episode-N.render.json`; processed-audio checks are in `episode-N.audio.json`.

**Chapter start times:**

- **Episode 1:** 0:00.0 Cover · 0:31.3 Events and rates · 1:20.5 CNP · 2:30.9 MFGP · 3:40.8 Active learning with IVR.
- **Episode 2:** 0:00.0 Cover · 0:15.8 Question · 0:59.2 Hit records vs detected photons · 1:50.2 Model · 2:41.8 Data · 3:42.0 Checks · 4:55.2 Result · 6:11.5 Uncertainty · 7:15.2 What was checked.
- **Episode 3:** 0:00.0 Cover · 0:13.0 Baseline · 0:49.9 One change · 1:30.7 Fair comparison · 1:49.4 What changed.
- **Episode 4:** 0:00.0 Cover · 0:13.1 Turn 1 · 0:49.5 Turn 2 · 1:15.8 Turn 3 · 1:37.4 Turn 4 · 2:04.2 Capabilities · 3:29.0 Responsibilities · 3:59.5 Get started.
<!-- END_CURRENT_DELIVERY_TABLE -->

## Captions and narration

The 27 original recordings contain **2,778 normalized spoken words** (numbers and
acronyms written as spoken), grouped into
**178 caption cards of at most two lines**. A local speech model measured the word locations in
the original recordings. The actual 1.1× audio was measured separately, so timing
is checked against the processed sound rather than assumed from division by 1.1.

Four complete cards were missing from the previous encoded videos. The correction
also makes the 30 fps frame sequence exact: each card is shown on the intended
frames instead of depending on a rounded sparse-image boundary.

The final checks distinguish two kinds of evidence:

- The actual capture plan is replayed for every output frame and checked against
  the measured spoken-word intervals.
- One frame decoded from the final MP4 is checked for each of the 178 cards,
  including the four formerly missing cards. This is not full-frame OCR of every
  video frame.

A separate, audio-only recognizer checked four complete clips and low-confidence
windows elsewhere. It was not a complete independent transcription or a human
listening review. Word times are acoustic-model estimates. The
[alignment evidence](../../evidence/video-series/caption-alignment/README.md)
records the exact method, coverage and limits.

The original synthesis request is preserved in
[narration-manifest.json](narration-manifest.json). A recorded article correction
(`takes the saved S1 run`) follows the actual recording; see
[transcription-corrections.json](transcription-corrections.json). Numerical results
and scientific explanations are unchanged.

## Audio and verification

- Voice: stock `sage`, `gpt-4o-mini-tts-2025-03-20`, using the calm instructions in
  [audio-profile.json](audio-profile.json).
- Each complete source clip is processed with pitch-preserving `atempo=1.1`, then
  level-matched and limited. Pauses are sped up with the speech; words are not cut.
- The delivery target remains **−20 LUFS**, with true peak at most **−1.5 dBTP**.
  Current audio receipts bind the original MP3, processed waveform and final media.
- The original clips remain in [clip-cache-manifest.json](clip-cache-manifest.json).
  This revision does **not** copy the old AAC track: its duration changes with the
  requested speed. Earlier statements about identical AAC packets describe the
  previous cover-only correction.
- The cumulative text-to-speech reservation remains **$19.00 of the $20.00 authorization**:
  28 original attempts, 27 completed, with one retry. No new synthesis was needed.

Each `episode-N.render.json` records the current filename, media hash, tempo,
chapter times and producing source hashes. Its `episode-N.audio.json` binds the
actual processed audio and measured checks. Caption coverage and decoded-pixel
reports are linked from the alignment evidence. Earlier producer receipts and
failed intermediate diagnostics are preserved as history, not treated as current
verification.

Every visual and final video export was produced by an actual Claude Opus 5.5
session. Codex handles the independent checks, documentation and release workflow.
The [release checks](../../evidence/video-series/reviews/caption-release-checks.md)
and [independent source review](../../evidence/video-series/reviews/caption-final-close.md)
record the final tests and their limits. The production history is in
[PRODUCTION.md](PRODUCTION.md).

**Retrieving the files:**
- The MP4s are not in Git. They live in `media_root/series/` under the scratch root named in the
  machine-local, ignored `storage.local.toml`.
- To print the folder from a checkout:
  `python -c "import sys; sys.path.insert(0, 'scripts/video_series'); from storage import project_dir; print(project_dir('media_root', 'series'))"`
- Check any copy against the `sha256` in `episode-N.render.json`.

Each filename includes the episode number and its title. On your local computer, use the
following template, replacing `SERVER` with your SSH host and `/path/to/media` with the
configured `media_root`:

```bash
mkdir -p ~/Downloads/resum-videos
scp \
  'SERVER:/path/to/media/series/episode-1-surrogate-modelling-and-optimization.mp4' \
  'SERVER:/path/to/media/series/episode-2-liquid-argon-optical-map.mp4' \
  'SERVER:/path/to/media/series/episode-3-read-the-results-decide-what-to-try-next.mp4' \
  'SERVER:/path/to/media/series/episode-4-work-with-the-research-agent.mp4' \
  ~/Downloads/resum-videos/
```

The explicit paths exclude previews and older exports. The filenames are identical on
every deployment; only the host and configured media directory change.


## Previous deliveries

- [Before speech-aligned captions](history/before-caption-alignment/): the titled
  1.0× delivery. Its hashes, chapter times, audio-copy claims and browser evidence
  describe those older files.
- [Intermediate 1.1× exports](history/caption-alignment-concat25/): superseded
  assembly using a 25 Hz image time base, before exact 30 fps frame assembly.
- [Before full first-frame covers and titles](history/before-titled-covers/): the
  original `episode-N.mp4` files.
- Earlier silent previews and the [single combined overview](../framework-overview.md)
  are historical material.

## Episodes and chapters

| Episode | Purpose | Chapters |
|---|---|---|
| 1 · Surrogate Modelling and Optimization (CNP → MFGP → Active Learning) | The complete S1 example: simulated events, CNP event probabilities, MFGP rate curve with uncertainty, and IVR choosing the next simulation | Cover · Events and rates · CNP · MFGP · Active learning with IVR |
| 2 · The Liquid-Argon Optical Map | The fixed real-data development pilot: what is counted, the MLP and its rate, the data split and kept-apart checks, the result and its uncertainty. Not a reproduction of Ann's benchmark | Cover · Question · Hit records vs detected photons · Model · Data · Checks · Result · Uncertainty · What was checked |
| 3 · Read the Results, Decide What to Try Next | Read the saved S1 baseline, change only the training sampling seed, compare fairly: higher grid error, no winner from one seed pair | Cover · Baseline · One change · Fair comparison · What changed |
| 4 · Work with the Research Agent | Edited replay of a recorded Claude Code session (run, inspect only, propose only, run + compare from one request), what you can ask for, and who decides what | Cover · Turn 1 · Turn 2 · Turn 3 · Turn 4 · Capabilities · Responsibilities · Get started |

Each MP4 carries these chapters in its metadata, and captions are burned in (English, at most two lines,
inside the bottom 150 px). The exact chapter start times are in `episode-N.render.json`.

## Production files

`scripts/video_series/` contains the scene builders, speech alignment and export
checks. The ignored `storage.local.toml` supplies this machine's directories:

- `media_root/series/`: final MP4s;
- `media_root/series-audio/`: original narration clips;
- `cache_root/series-tempo/`: processed 1.1× audio;
- `cache_root/series-frames/`: captured frames;
- `proofs_root/series/`: visual checks.

Final exports require verified word alignment and the actual processed-audio
identity. Heuristic character or pause timing is only available for previews.
The exporter writes a temporary `.part.mp4`, checks it, and then replaces the
canonical file. The current export settings and measured results are recorded in
the episode receipts; `python scripts/video_series/episode.py --help` lists the
production options.

The frozen TTS request manifest must not be regenerated to mark clips as cached.
The separate cache manifest records those existing clips. Replaying alignment or
rendering uses local audio and does not require a new speech API request.

The [final browser check](browser-playback.json) binds all four current media hashes.
Firefox 161 loaded, played and sought through each file with audio present and no
player error. This is a muted playback check, not a listening assessment. The
local Chromium build lacks H.264/AAC support; its recorded unsupported-codec
failures are retained and are not counted as successful playback.
