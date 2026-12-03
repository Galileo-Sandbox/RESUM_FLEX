# Caption alignment and 1.1× delivery: release checks

The current media identities are in the series render receipts. This review concerns
the final speech-aligned exports, not the earlier sparse-frame or 25 Hz concat
attempts. Historical receipts remain unchanged in the explicitly named history
folders.

## Independent caption verification

- All four current media SHA-256 values match the independent
  [rendered coverage](../caption-alignment/rendered-coverage.json) and
  [decoded caption samples](../caption-alignment/decoded-caption-samples.json).
- Every frame of the actual capture plan was replayed, and all 2,778 measured spoken
  words are covered at their actual placement offsets in the final 1.1× audio.
- All 178 cards have a matching sample decoded from the final MP4. This checks one
  frame per card; it is not every-frame OCR or a full human listening assessment.
- The recorded article correction follows the original speech. Scientific results,
  example commands and study scope are unchanged.

## Code and documentation

- 80 targeted regression cases passed: caption alignment 33, pause contract 28,
  verified audio-copy source 11, and mastering 8. Temporary audio cache writes used
  normal filesystem approval; no user media was modified by the tests.
- Repository-wide Ruff passed.
- The required framework smoke run passed every stage (15.4 s).
- 177 local links in the public index, release guide, video guide and general/LAr
  tutorials resolved. Their video links lead to the current series index.
- The series index matches all four final filenames, media hashes, tempo and chapter
  times. The total duration is 20:41.2. Earlier 1.0× durations and identical-AAC
  statements are explicitly historical.
- No new MP4, audio recording, raw array or model-weight file is added to Git. Media
  and model caches remain in scratch. No new TTS request was made.

The tests run were:

```bash
python -m pytest tests/test_video_series_caption_alignment.py \
  tests/test_video_series_pause_contract.py tests/test_video_series_audio_copy.py \
  tests/test_video_series_master.py -q --tb=short
ruff check .
python scripts/smoke.py
```

Use `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` when rerunning these checks.

## Independent source review

The [final independent Claude Opus 5.5 review](caption-final-close.md) reports PASS
with no remaining blocker. Its four source hashes match this release. The reviewer
independently reran the 28 pause-contract tests and checked the updated Episode 2
audio record. This was a source and evidence review, not a listening assessment.
The earlier conditional reviews describe intermediate work and are not the final
verdict.

The [final browser check](../../../media/series/browser-playback.json) binds all four current media hashes.
Firefox 161 loaded, played and sought through each file with audio present and no
player error. This is a muted playback check, not a listening assessment. The
local Chromium build lacks H.264/AAC support; its recorded unsupported-codec
failures are retained and are not counted as successful playback.
