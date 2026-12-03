# Independent close-out: near-minimum pause record and caption alignment guards

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.
I am independent of author session `96fce23f`.

**Checkout:** `/tmp/resum-video-caption-alignment` (HEAD `728c784`, plus working tree).

**Scope:** source closure of the four fixes from `review-e2-candidate.md` and the two guards from `review-caption-speed.md`, plus a read of the updated E2 audio receipt. No edits, encodes, ASR, TTS or listening.

## Source reviewed (post-verification source)
| File | sha256 |
|---|---|
| `scripts/video_series/audio_master.py` | `150fda42974b0e69404f0eb32c7574adade4cf096e50ba6229e29a758ea5a646` |
| `scripts/video_series/episode.py` | `9fa77723be3f5924c801a00174cfbd30eca049f635d12a0b92b3a5d0154fb082` |
| `scripts/video_series/caption_alignment.py` | `ed8971789fe8fa0a4b88574ba09bb6a5610e416a59d6a6a144fc99296da93890` |
| `tests/test_video_series_pause_contract.py` | `99e2853d0578072df01829a27b1b8bf10faa6f9a920968beda1c129d015ffe2c` |

## Verdict: PASS. No remaining blocker.
1. **One source for the detector minimum.** `pauses()` uses `MIN_PAUSE_FRAMES` (line 211; constant at line 82).
2. **Comment corrected.** `NEAR_MIN_EXTRA_FRAMES = 1` now reads "an unmatched pause may be at most one 10 ms frame above the minimum" (line 83).
3. **Constants frozen.** The test asserts `(MIN_PAUSE_FRAMES, NEAR_MIN_EXTRA_FRAMES) == (25, 1)` (test line 125), alongside the existing frozen limits.
4. **Paired run recorded.** `other_quiet_run_s` is the other signal's unfiltered quiet run, extended beyond the interval (lines 491–523). The positive test asserts `[1.01, 1.25]` (test line 193).
   - The updated E2 receipt records `e2-result`: interval 13.78–14.03 s, one switched frame (WAV −0.00, AAC +0.23 dB relative to the gate), `other_quiet_run_s` `[13.79, 14.03]`, `near_minimum_gate_marginal: true`.
   - All final-AAC checks in that receipt are true.
5. **Processed audio bound to the measured audio.** Before mastering at tempo ≠ 1, `episode.py` (lines 676–682) calls `caption_alignment.validate_processed_audio` (lines 137–174) and exits if it fails. The check requires:
   - `verification.json` `passed`;
   - current hashes for the alignment, the accelerated measurements and the manifest;
   - `playback_speed == 1.1`;
   - full word coverage for the scene;
   - the processed WAV's sha256 equal to the measured accelerated waveform.
6. **No heuristic fallback through `--audio-from`.** Line 560 is now `aligned=not args.heuristic_timing`, and `--heuristic-timing` is still refused in final mode.

**Tests:** `tests/test_video_series_pause_contract.py`, 28 passed (my run).

## Receipt identity (kept distinct)
`docs/media/series/episode-2.audio.json` keeps two separate identities:
- `producing_source_sha256`, the export's source: `audio_master.py` `3e0526de…`;
- `verification.verifying_source_sha256`, the current reviewed source above: `audio_master.py` `150fda42…`.

The re-verification also records `media_sha256_unchanged: true`, `mastered_wav_bit_identical_to_export: true` and `previous_audio_receipt_sha256` `f5a37685…`. The MP4 was not re-exported.

## Not covered
- Other episodes' updated receipts.
- Codex's full formal suite beyond the file above.
- Decoded caption pixels; the 178-card audits are as reported to me, not re-run.
- Any listening judgement.
