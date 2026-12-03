# RESUM_FLEX framework overview

> **Historical.** This single combined movie is kept as the earlier release video. The current videos are
> the [four-episode series](series/README.md).

[Play with captions](framework-overview.html) · [MP4](framework-overview.mp4) ·
[Transcript](framework-overview-transcript.md) · [Captions](framework-overview.vtt) ·
[Storyboard](framework-overview-storyboard.md)

This walkthrough is for particle-physics researchers familiar with Monte Carlo simulation,
without assuming knowledge of the ML implementation. A cover and visual agenda introduce
three parts: the complete toolkit pipeline, a real LAr development pilot, and agent operations.
English subtitles are burned into the MP4, so downloaded copies display them without a player
setting. The optional VTT track is off by default to avoid duplicate captions.

The general example starts from binary simulation events. A conditional neural process (CNP)
learns event probabilities from context outcomes; a three-level multi-fidelity Gaussian process
(MFGP) combines network estimates and raw event fractions into a rate curve. Integrated variance
reduction (IVR) chooses three new simulations while the CNP stays fixed. Actual reconstruction,
rate and acquisition plots show what was learned. The saved 23.9% decrease is predictive
integrated variance, not an accuracy improvement. The analytical truth is a diagnostic, not a
training label. See the [complete minimal example](../general-minimal-example.md).

The real LAr pilot then follows emitted photons through binary detection labels, per-photon
network probabilities and averaged voxel rates. It does not run the CNP/MFGP/IVR pipeline.
The diagrams show the actual real-pilot inputs (voxel centre, photon emission offset and
momentum), the training/checkpoint/development/test roles, and the application's donor-input
scoring protocol. The result plot distinguishes the predictive mean from the predictive
interval; a separate diagram explains last-layer uncertainty and binomial count noise.
The latter is the scorer's count approximation, not an exact likelihood for heterogeneous
photon-specific probabilities. Earlier-layer uncertainty, finite donor Monte Carlo error and
model mismatch are not a complete part of that error budget.

The worked cohort has 64 training voxels and 16 checkpoint-validation voxels, each with
1,500 photons. Eight further voxels receive input-only predictions. Held-out development scoring uses 32 HF voxels with 5,000 photons each; it is not the final test.
There were 191 detected photons among those 160,000 validation photons. A constant fitted
from training alone (123 detections / 96,000 photons) beat the small network: average errors
were 0.51 versus 0.70 detected photons per 1,000 simulated photons. The model's predictive
intervals covered 27/32 observed fractions, against a nominal 95.45%. This result neither
qualifies a detector model nor reproduces Ann's unavailable benchmark.

Two separate examples show additional supported work:

- The [general minimal example](../general-minimal-example.md) demonstrates GP reconstruction
  and IVR acquisition on an analytical toy. Those stages do not run in the LAr support-model pilot.
- The [synthetic LAr research example](../lar-study-comparison.md) demonstrates a saved model
  proposal, execution and paired comparison. Its 24-voxel development result is synthetic;
  it is not evidence that changing the model improves the real optical map.

Start with the [synthetic tutorial](../lar-complete-example.md) without collaborator-data
access, or run the [real pilot](../lar-real-pilot.md) with the required NERSC access.
Example prompts are labeled; the actual real-data request is translated into English.
The real-pilot command is a fixed check, not an implemented autonomous real-data tuning loop.
Users may request an individual operation or authorize a complete supported workflow.

## Chapters

The movie runs **12:22** (741.628 seconds). The title is visible from the first frame;
the visual contents start at 0:19.

| Time | Topic |
| --- | --- |
| 0:00 | Cover and three-part contents |
| 0:37 | Minimal example: event probability and marginal rate |
| 1:23 | CNP: context events, target prediction and reconstruction |
| 2:25 | MFGP: three evidence levels and the rate curve |
| 3:33 | IVR: the next simulation, three actual picks and uncertainty |
| 4:44 | LAr: photons, detection labels and voxel rates |
| 5:29 | Event-model inputs and averaging |
| 6:14 | Real data: training, checkpoint and validation cohorts |
| 7:14 | Donor-input predictions and count scoring |
| 8:24 | Model versus training-only constant baseline |
| 9:42 | Last-layer uncertainty and count noise |
| 10:37 | Agent checks and a separate synthetic follow-up |
| 11:45 | Commands and tutorials to start with |

## Voice and authorship

The narration is **AI-generated**, using OpenAI `sage` with
`gpt-4o-mini-tts-2025-03-20`. Its conversational voice instructions come from the original
SIDERIUS video. Speech stays at its natural speed; the measured audio controls the scene
lengths. There is no fixed video-length target, silence trimming or speed adjustment.

Claude Opus 5.5 authored the narration, storyboard, flow layouts and renderer changes in
session `664798d2-3aab-4b9a-9e63-7300e1ea89a5`. Integration incorporated the user's wording
preferences, independent review, verified results, plot-unit conversion and the explicit
speech-cache tool. [Current revision evidence](../evidence/video-readable/README.md) ·
[Scientific storyboard review](../evidence/video-readable/science-review-final.md).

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

The superseded [LAr-focused draft](archive/domain-draft/README.md) lacked a complete minimal-example
walkthrough and burned-in captions. The superseded [generic natural-voice draft](archive/generic-natural-draft/README.md)
was rejected by the user for insufficient scientific detail. Earlier movies remain in [phase 04c](archive/phase04c/README.md) and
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

Each scene has one uninterrupted cached speech clip. Scene lengths are measured from audio;
progressive visual beats and short caption cues within scenes use approximate character-based
timing. They are not word-aligned transcripts, and playback checks assess their readability. Byte-identical
video output across different font and FFmpeg versions is not promised.
