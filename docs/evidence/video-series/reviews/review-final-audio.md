<!-- Local checkout path normalized for publication; original review retained locally. -->

# Independent audio-gate review (initial): Episode 1 AAC pause and Episode 4 deadband

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.
I am independent of author session `96fce23f`.

**Scope:**
- Read-only: `scripts/video_series/{audio_master.py,episode.py}` (working tree, uncommitted, in progress); `tests/test_video_series_master.py`; `docs/media/series/{audio-plan.md,PRODUCTION.md}`; and the E4 audio receipt.
- The public text and tool results only from `finish-e1-e4.jsonl`.
- One measurement of my own: 10 ms frame levels of `e1-cnp` in `cache/series-audio-verify/diag-e1.{wav,m4a}` and the source clip. It is numpy analysis only: no encode, no render, no edits.

**Not covered:**
- Listening: I make no claim about how any of this sounds.
- API and keys, raw collaborator data, and any science or narration changes.

**Status:**
- **E4 deadband: acceptable, with two record-keeping fixes.**
- **E1: PENDING.** The gate-marginal predicate exists only as uncommitted, in-progress code with no tests, so I cannot pass it yet.

## 1. Independent confirmation of the E1 evidence
On the 10 ms frames of `e1-cnp` (clip start 89.2 s; gain +12.0 dB; pause gate −33.0 dBFS), my measurements match the author's description:

| Frame | Source / WAV − gate | AAC − gate |
|---|---|---|
| 25.66 s | **+0.02 dB** | −0.48 dB |
| 25.67–25.76 s | −0.6 to −2.8 dB (below the gate in both) | — |
| 25.77 s | +1.13 dB | +0.25 dB |
| 25.79 s (true onset) | +17.16 dB | +17.14 dB |

- The detected pauses are 24.89–25.66 s in the source and the WAV, and 24.89–25.77 s in the AAC. The pause start (24.89 s) is identical.
- So the 110 ms move comes from **one** frame crossing the gate: a frame 0.02 dB above it becomes 0.48 dB below. The next frame above the gate is 25.77 s.
- The true speech onset (25.79 s, +17 dB) is unchanged within 0.02 dB.
- Across the whole clip, 10 frames switch quiet/not-quiet between WAV and AAC; all of them lie within 0.72 dB of the gate.
- Every frame ≥ 10 dB above the gate changes by at most 0.57 dB.
- The AAC does lower the soft lead-in (25.60–25.77 s) by about 0.3–0.8 dB. That is a real but small spectral loss, not a time cut. This is a level/timing check only, not a judgement of how it sounds.

**Conclusion:** the evidence fits threshold instability at the pause detector's gate. It does not show any removal or displacement of speech.

## 2. E4 deadband retry (`master()`, `DEADBAND_DB = 0.05`)
**Acceptable:**
- It runs only when the strict PCM 20 ms check fails, and it is strictly less processing: gain reductions under 0.05 dB are skipped.
- The 20 ms pause check is unchanged. True peak is re-measured in the same closed loop: the E4 receipt shows −1.9 dBTP in both passes, and the final AAC −1.8 dBTP with all checks true.
- The author reports, from their own tool output, that E2 and E3 remaster bit-identically with deadband 0. I did not re-run that.

**Required before final:**
1. **Keep the failed first pass in the receipt.** It currently keeps only the failing clip's file name (`pause_failures_without_deadband`), and `rep["limited_wav"]` is overwritten by the second pass. Record the first pass's per-clip `max_pause_boundary_shift_s` and the moved intervals, so the raw failure stays auditable.
2. **Make the limiter-activity fractions true for the deadband pass.** `limited_sample_fraction` and `reduced_over_1dB_fraction` are computed from the oversampled gain *before* the deadband. For the deadband pass, either compute them from the gain actually applied (`g_orig`) or label them as the pre-deadband detector gain.
3. **Add a unit test for the deadband path.** A forced PCM pause failure should trigger the second pass, which must be recorded. With no failure, the output must be bit-identical to deadband 0.

## 3. E1 gate-marginal pause rule: initial review of the draft (`explain_pause_moves`, Milestone 8c)
**Sound design:**
- The strict 20 ms PCM check keeps no exception.
- The raw 50 ms AAC result is preserved as a reported field (`raw_pauses_within_tolerance`) and is not overwritten.
- A move is accepted only if all of these hold:
  - the pause count is equal;
  - every frame that switches quiet/not-quiet lies within 1 dB of the gate and changes by at most 1.5 dB;
  - at least one frame switches;
  - the nearest speech edge (gate + 6 dB) is in the same place within 20 ms;
  - clip-wide speech is complete: every frame ≥ gate + 6 dB changes by at most 1.5 dB and stays ≥ gate + 3 dB.
- The frame-by-frame comparison over the whole clip would catch a cut or displacement of speech of a frame or more.
- On my numbers, the E1 case satisfies every condition.

**Acceptance criteria for the final review (all required):**
1. **Committed source and test.** Final code committed, with a unit test of `explain_pause_moves` that includes **negative controls on synthetic or historical clips**. Each must be refused:
   - deleting 50–150 ms of speech next to a pause boundary;
   - displacing a clip segment by ≥ 10 ms;
   - attenuating speech near a boundary by ≥ 3 dB;
   - inserting or removing a pause (the count changes).

   And one positive control: a single frame just above the gate lowered by about 0.5 dB is accepted.
2. **Constants frozen up front.** `GATE_MARGIN_DB = 1.0`, `CODEC_LEVEL_DB = 1.5`, `SPEECH_DB = 6`, `SPEECH_FLOOR_DB = 3` must be fixed before the E1 re-export and recorded in the receipt and in `PRODUCTION.md`. These margins came from measurements on Episodes 1–3, so they must not be tuned again after the E1 result.
3. **The receipt for each accepted move** records:
   - the raw boundary times and the shift;
   - each switched frame's level relative to the gate in WAV and AAC;
   - both speech-edge times;
   - the clip's speech-completeness statistics;
   - an episode-level count of accepted moves.

   The E1 entry must show the 25.66 → 25.77 s move with the +0.02 / −0.48 dB frame.
4. **Applied the same way to every episode.** E2, E3 and E4 must be re-verified under the same rule, still pass, and have no accepted moves unless the receipt reports them.
5. **Unchanged constraints:**
   - zero-lag alignment;
   - AAC sample-length tolerance;
   - loudness and true-peak gates;
   - PCM-strict, gain-stage and duration checks still required.
6. **Documentation wording.** Describe the rule as *gate-threshold instability of the pause detector*, not as a waiver. The docs must not say timing or audio is "unchanged" for that boundary, and must make no claim about how it sounds.
7. **Optional but recommended:** report a per-clip alignment lag as well. The current `alignment_lag` uses only the first 20 s of the track. The frame-wise completeness check already covers displacements of a frame or more, so this is not required.

## 4. Documentation mismatches (fix before final)
`audio-plan.md` §3 still describes a **4×** limiter, the −18 LUFS target and a "−18 ± 0.5 LUFS" final check. The code and Milestones 8 and 8a use **8×**, a closed-loop re-check of the written WAV, and the −20 LUFS fallback. Update or annotate those lines.

**Next step:** a final review of the exact committed source, tests, receipts and report.
