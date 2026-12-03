<!-- Local checkout path normalized for publication; original review retained locally. -->

# Independent audio-gate close-out review

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.
I am independent of author session `96fce23f`.

**Prior report:** `review-final-audio.md`, unchanged.

**Scope:** read-only review of the candidate source, tests and docs listed below. I also ran:
- the two series audio test files, 25 tests, all passing;
- a numerical, read-only pass of `explain_pause_moves` over the existing Episode 1 diagnostic WAV/AAC.

**Not done:** no encode, render or media edit; no API, keys or collaborator raw data; no listening claim.

## Candidate reviewed
**Not yet committed.** `HEAD` is `03a4770fc4e68c13b645b40c0db801586c4f46de`, with these working-tree changes on top:

| File | sha256 |
|---|---|
| `scripts/video_series/audio_master.py` | `45079e240d589c5ec5b4895247be26ab417f3747f69949132168bd476cce8065` |
| `scripts/video_series/episode.py` | `02a23fee6697d7322c7d0eb88dd25d9c9495b3a94fdcb91bd27445750537497b` |
| `tests/test_video_series_master.py` | `158fb87d67a4feae16e3f10bf2032843162fd114acd48198f20a755ab183f5e9` |
| `docs/media/series/audio-plan.md` | `1be7e85c71cb1f85af62eb0e4d2eff527bde7558762433ef6cc0c593ebb0a603` |
| `docs/media/series/PRODUCTION.md` | `c3b05d1520eb59558e3521f2e03ab021f2a12a6a2dde58b1b916e5be0e0de514` |

Also part of the candidate:
- `tests/test_video_series_pause_contract.py` (modified);
- `scripts/video_series/reverify_audio.py` (new; I did not review it as a gate);
- the E2, E3 and E4 `audio.json` receipt updates, still being re-verified by the author.

**Pending binding:** the commit hash, the re-verified E2/E3/E4 receipts, and the actual Episode 1 export with its receipt. No final Episode 1 MP4 is claimed here.

## Verdict: PASS (source and evidence) for the criteria in `review-final-audio.md`
Episode 1 may be exported under this contract. Its release still requires the actual final export gates to pass and record the move as described below.

### Episode 1 gate-marginal pause contract
- **Positive control** (`test_gate_marginal_breath_lowered_by_codec_is_accepted_and_recorded`):
  - a single frame 0.02 dB above the gate is lowered by 0.5 dB, and the move is accepted;
  - the test asserts the moved boundary (1.3 → 1.4 s), the one switched frame (+0.02 / −0.48 dB relative to the gate), equal speech edges, and that the raw AAC pause list is kept.
- **Negative controls, each refused, with the reason asserted:**
  - speech deleted for 50, 100 and 150 ms after a pause end (also when combined with the codec-like flip) and before a pause start;
  - a segment displaced by 10 and 30 ms;
  - speech near a boundary attenuated by 3 and 6 dB;
  - a pause removed, and a pause inserted;
  - a switched frame 3 dB above the gate.

  Speech completeness or pause-count equality fails in each of these, so no real cut or shift is accepted.
- **Frozen constants:**
  - `test_contract_constants_are_frozen` pins `GATE_MARGIN_DB` 1.0, `CODEC_LEVEL_DB` 1.5, `SPEECH_DB` 6.0 and `SPEECH_FLOOR_DB` 3.0, together with PCM 20 ms, AAC 50 ms and the −1.5 dBTP ceiling;
  - the receipt records them under `final_aac.pause_contract_limits`, and PRODUCTION.md Milestone 8d states them.
- **Raw crossings kept:**
  - `raw_pauses_within_tolerance` / `raw_pauses_within_50ms` and the per-clip `pauses_within_50ms_final_aac` are kept and never overwritten;
  - each clip also records `pause_intervals_final_aac_s` and `accepted_as_gate_marginal`;
  - every moved boundary carries its switched frames, levels relative to the gate, and both speech edges;
  - there is an episode-level `accepted_gate_marginal_moves` count.
- **Direct evidence, by gating rather than a waiver:**
  - export requires `pauses_within_tolerance_or_gate_marginal`, `pause_counts_equal` and `speech_frames_complete` for all clips;
  - zero-lag alignment, duration, loudness and true-peak checks are unchanged;
  - the PCM stage keeps the strict 20 ms check with no exception.
- **My own numerical check** on the existing E1 diagnostic AAC, with the candidate function:
  - only e1-cnp has a moved boundary: 25.66 → 25.77 s, switched frame +0.02 / −0.48 dB relative to the gate, speech edge 25.79 s in both;
  - all five clips are accepted with speech complete: the largest speech-frame change is 1.26 dB (e1-ivr), and speech stays at least 5.16 dB above the gate.
  - This matches Milestone 8c. The diagnostic file is not the final export, so the actual export must reproduce this record.

### Episode 4 deadband record-keeping
- **Full failed first pass kept:**
  - `first_pass_without_deadband` holds the limiter passes, PCM checks and each clip's raw pause intervals and largest shift;
  - the receipt carries it next to `pause_failures_without_deadband`.
- **Applied-gain statistics:**
  - `limited_sample_fraction` and `reduced_over_1dB_fraction` now come from the gain actually applied (`g_orig`), and the maximum reduction is taken from the applied gain;
  - the pre-deadband detector metrics are kept under explicit names, with an `activity_note` explaining them.
- **Tests:**
  - a forced PCM failure triggers the deadband pass and records the first pass;
  - with no failure there is no deadband, and the WAV bytes are identical to a limiter without one;
  - the activity fractions match the applied gain;
  - the deadband only removes reductions under 0.05 dB from samples the limiter already reduced.

### Documentation
`audio-plan.md` §3 and §5 now state:
- the −20 LUFS fallback as the final target;
- 8× detection with the closed-loop WAV re-check;
- the deadband retry;
- the final-AAC contract, worded as *gate-threshold instability of the pause detector* and "not a listening judgement".

The earlier 4×/−18 analysis is explicitly labelled historical. PRODUCTION.md Milestones 8c and 8d document the contract, the frozen limits, the raw-record fields and the tests. Two minor follow-ups, not blocking:
- Milestone 8c is still labelled "(under review)";
- older milestone text (around line 367) still cites "−18 ± 0.5 LUFS" as history.

Update the label when committing.

## Remaining before release (not reviewer approvals)
1. Commit the candidate. Its hash must bind the source hashes above, or any change must be re-reviewed.
2. Finish re-verifying the E2, E3 and E4 receipts without re-encoding their MP4s.
3. Export Episode 1 with all final gates passing, and record the e1-cnp move in its receipt as above.
4. Run the independent cross-surface check of the final Episode 1 video.

None of this certifies how the audio sounds.
