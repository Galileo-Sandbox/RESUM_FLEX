# RESUM_FLEX framework overview

[Play with captions](framework-overview.html) · [MP4](framework-overview.mp4) ·
[Transcript](framework-overview-transcript.md) · [Captions](framework-overview.vtt) ·
[Storyboard](framework-overview-storyboard.md)

See what to ask Codex or Claude Code, what the agent runs, and how to read the results.
The walkthrough uses short flow diagrams and actual saved plots. Example prompts are
labeled as examples; the real-data request is an English translation of the user's request.

The video follows three examples:

- [General minimal example](../general-minimal-example.md): run a small study, read its
  plots, and inspect the saved results without launching another run.
- [Synthetic detector example](../lar-complete-example.md): train a baseline, suggest
  another model, run the saved suggestion, and compare the results.
- [Real-data pilot](../lar-real-pilot.md): prepare a fixed development subset, train,
  predict, check the results, and run it again. This example requires data access.

The real pilot's model did worse than a constant prediction based on the training average:
its average error was about 0.70 detected photons per 1,000 simulated photons, versus 0.51.
Its predictive intervals contained 27 of 32 observed validation rates (84.375%, against a
nominal 95.45%). This is a small development check with different settings from Ann's original
study; her original numerical outputs are unavailable. No final test was evaluated.

Model selection, final testing, recovery and report export in the decision diagram apply to
the synthetic example. The real-pilot command is a fixed check. A request for a suggestion
alone does not run it; a user can also authorize several steps together.

## Voice and authorship

The narration is **AI-generated**, using OpenAI `sage` with
`gpt-4o-mini-tts-2025-03-20`. Its conversational voice instructions come from the original
SIDERIUS video. Speech stays at its natural speed; the measured audio controls the scene
lengths. There is no fixed video-length target, silence trimming or speed adjustment.

Claude Opus 5.5 authored the narration, storyboard, flow layouts and renderer changes in
session `664798d2-3aab-4b9a-9e63-7300e1ea89a5`. Integration incorporated the user's wording
preferences, independent review, verified results, plot-unit conversion and the explicit
speech-cache tool. [Authorship record](../evidence/video-natural/authorship.json) ·
[Independent pre-render review](../evidence/video-natural/review-pre-render.md).

The original SIDERIUS request used the model alias `gpt-4o-mini-tts`. Several alias and
December-snapshot requests timed out here; the March snapshot returned the approved opening
successfully. This records the configuration used, without asserting the cause of the earlier
timeouts. [Reference voice settings](../evidence/video-natural/voice-reference.json).

## Saved evidence

- General plots: `docs/images/s1-*.png` and the saved general-example records.
- Synthetic model comparison: [recorded results](../evidence/phase04c/).
- Real pilot: [cohort, arithmetic and repeat-run checks](../evidence/real-pilot/).
- Video plot units: [conversion record](framework-assets/lar-real-pilot.provenance.json).
  Its rates and saved predictive bounds are shown per 1,000 photons. The tutorial's original
  percentage plot remains unchanged.
- Figure origins: [asset provenance](framework-assets/PROVENANCE.md).

Earlier movies remain in [phase 04c](archive/phase04c/README.md) and
[phase 03b](archive/phase03b/README.md). They retain their original speech and historical labels.

## Rebuild the video

This is a maintainer operation; watching the video requires no development tools.
Rendering needs Python with Pillow and FFmpeg/FFprobe. The checked-in audio cache allows an
**offline** rebuild without credentials or new API calls:

```bash
FRAMEWORK_FFMPEG_DIR=/path/to/ffmpeg/bin python scripts/render_framework_overview.py \
  --audio-cache docs/media/framework-audio/manifest.json
```

`--stills-only` renders one preview image per narrated beat without audio or FFmpeg.
Edit `SCENES` in `scripts/render_framework_overview.py`; exact narration text, voice settings
and clip checksums must match the manifest. A mismatch stops the render rather than spending
money or substituting a voice. [Cached audio](framework-audio/manifest.json).

When narration changes, first inspect the synthesis dry run:

```bash
python scripts/synthesize_framework_narration.py
```

New synthesis requires `curl`, `OPENAI_API_KEY` and explicit spending authorization. Add
`--synthesize --budget-usd 20` only within that authorization. The key is passed to curl on
standard input, not in its command arguments or logs. Clips are reused by content hash, and
failed requests are not retried automatically. The [cost ledger](framework-audio/cost-ledger.json)
contains conservative request reservations, including timeouts; these are not provider bills.

The speech model is scheduled to retire on January 6, 2027. Existing cached clips and offline
rendering remain usable; new synthesis will need a reviewed replacement after that date.
[OpenAI speech API reference](https://developers.openai.com/api/reference/python/resources/audio/subresources/speech/methods/create).

Captions share the measured clip boundaries. Within a spoken beat, short caption cues use
approximate character-based timing; they are not word-aligned transcripts. Byte-identical
video output across different font and FFmpeg versions is not promised.
