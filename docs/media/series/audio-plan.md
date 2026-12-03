# Narration audio plan (for production review before any synthesis)

**Status:** analysis and code preparation only. No synthesis, no API request, no credential access.
`narration-manifest.json` still carries the old instructions and has not been switched to the
candidate profile. Scientific narration words are unchanged.

## 1. What the existing Sage clips measure

There are 57 existing clips in `docs/media/framework-audio/`. All were synthesized with the old
"brisk, lively, noticeably quicker" instruction (sha256 1c349290…). Measurements use ffmpeg `ebur128`
(BS.1770 integrated loudness, LRA, true peak) and silence detection at −45 dBFS for pauses of at least
0.25 s; script `scripts/video_series/audio_analysis.py`. Full tables are in
`proofs_root/series-audio-analysis/clip-loudness.{md,json}`.

| Group | n | Integrated LUFS min / max (spread) | True peak max | LRA | Short-term p90−p10 (median) | Rate (chars/s, median) |
|---|---|---|---|---|---|---|
| All clips | 57 | −31.1 / −24.1 (7.0 LU) | −3.8 dBTP | 0.6–20.1 | 1.7 LU | 13.5 |
| Old single movie | 13 | −30.2 / −24.1 (6.1 LU) | −3.8 dBTP | 2.3–5.8 | 3.6 LU | 14.1 |
| Planned series reuse | 6 | −28.4 / −24.1 (4.3 LU) | −3.8 dBTP | 3.2–4.7 | 3.65 LU | 14.0 |
| Clips ≥ 10 s | 19 | −30.2 / −24.1 (6.1 LU) | −3.8 dBTP | 1.4–5.8 | 3.4 LU | 13.9 |

**The six planned reuse clips:**

| Scene | Duration | Integrated loudness | True peak | LRA |
|---|---|---|---|---|
| e1-events | 44.2 s | −26.8 LUFS | −8.0 dBTP | 4.7 LU |
| e1-mfgp | 66.2 s | −27.6 LUFS | −7.1 dBTP | 3.4 LU |
| e2-question | 43.8 s | −26.1 LUFS | −6.8 dBTP | 3.2 LU |
| e2-data | 58.4 s | −24.1 LUFS | −3.8 dBTP | 4.1 LU |
| e2-checks | 68.2 s | −28.4 LUFS | −7.6 dBTP | 3.9 LU |
| e4-start | 35.8 s | −27.9 LUFS | −5.5 dBTP | 4.1 LU |

**Pauses** inside long clips: 9–27 per clip, median 0.31–0.48 s, longest 0.58–1.51 s.

**Interpretation:**
- The audible loudness changes come from jumps between clips (up to 6.1 LU), not from dynamics inside a
  clip (short-term spread about 3–4 LU). Neither the old renderer nor the current `episode.py` levels
  anything: the old movie measures −27.6 LUFS with LRA 7.1 LU, and the Episode 2 preview −26.0 LUFS with
  LRA 7.2 LU.
- Speech peaks are sharp. The peak-to-loudness ratio of long clips is 16.9–22.4 dB (median 20.0).
- **Limitations:**
  - 38 of the 57 clips are shorter than 10 s. Their LRA (up to 20.1 LU on a 3.4 s clip) and gated
    loudness are not reliable.
  - Loudness numbers say nothing about naturalness or exaggeration; those need listening.

## 2. Proposed delivery instructions (exact candidate text)

Stored in [audio-profile.json](audio-profile.json) (instructions sha256 2b08e174…). Model
`gpt-4o-mini-tts-2025-03-20` and stock voice `sage` are unchanged.

> Calm, natural explanation to a particle-physics colleague, like walking a peer through a study at
> their desk. Use a relaxed, conversational pace with natural pauses at commas and full stops. Keep a
> steady, even tone and volume from start to finish. No promotional energy, no theatrical emphasis and
> no exaggerated enthusiasm. Read numbers, symbols and acronyms plainly and clearly.

The old "brisk, lively pace, noticeably quicker than a typical documentary narrator" and "product
explainer" wording is removed.

## 3. Mastering (scripts/video_series/audio_master.py), as used for the final series

1. **Per clip:** apply one static gain that brings its integrated loudness to the target. This removes
   clip-to-clip jumps and keeps each clip's own phrasing.
   - The plan proposed −18 LUFS.
   - The final series uses the documented **−20 LUFS fallback**: at −18, the calm clips needed limiting
     on more than 1% of speech blocks; see "Applied after synthesis" below.
2. **Assemble** the whole episode as the timeline does: lead silence + whole clip + tail silence.
3. **True-peak safety only:**
   - The limiter is a look-ahead limiter at −2.0 dBTP. It detects peaks on the **8×** oversampled signal
     (192 kHz, the rate of ffmpeg's true-peak meter).
   - The gain is applied to the original samples, so unlimited audio passes through bit-for-bit.
   - A closed loop re-measures the written WAV and lowers the threshold if its true peak is above
     −1.7 dBTP. The final ceiling is −1.5 dBTP after AAC.
   - If the strict PCM pause check fails, the limiting is redone once with a 0.05 dB deadband, which is
     strictly less processing.
   - Details: PRODUCTION.md Milestones 8, 8a and 8c.
   - There is no compressor, no dynamic loudnorm or dynaudnorm and no tempo change; pauses are untouched.
4. **Verify,** refusing the export otherwise:
   - sample-exact duration;
   - true peak ≤ −1.5 dBTP;
   - episode integrated loudness within ±0.5 LU of the target;
   - every scene within ±1 LU;
   - every clip's pauses, detected at −45 dBFS shifted by that clip's gain, checked in two measured
     stages: after the static gain (exactly identical) and in the written, limited output (same count,
     every boundary within 20 ms, i.e. two 10 ms analysis frames; no exception).
   - The final AAC stage is in section 5.

*Historical (planning analysis, before synthesis):* the measurements below used 4× true peak and the
old brisk clips. The prototype used the earlier 4× limiter that resampled the whole programme (replaced
in Milestone 8). They remain as the record of how −18 LUFS was first chosen.

**Why −18 LUFS:** measured on the existing long clips, with a −1.5 dBTP ceiling, using 4× true peak per
10 ms block (`limit_need.json`):

| Target | Speech blocks needing limiting (median / worst clip) | Largest reduction (median / worst) |
|---|---|---|
| −16 LUFS | 2.1% / 2.6% | 5.4 / 7.9 dB |
| −18 LUFS | 0.5% / 0.9% | 3.4 / 5.9 dB |
| −20 LUFS | 0.06% / 0.4% | 1.4 / 3.9 dB |
| −23 LUFS | 0% / 0.16% | 0 / 0.9 dB |

−18 LUFS is a normal online speech level that touches under 1% of speech blocks. −16 would limit noticeably
more, and −23 (broadcast) would sound quiet next to typical web video. **Fallback:** −20 LUFS if the
new recordings need limiting on more than 1% of blocks or more than 6 dB anywhere.

**Prototype result on the 13 old-movie clips** (`prototype-master-18.json`, `.wav` and `.m4a` in
proofs_root/series-audio-analysis/):

| | Raw concatenation | Mastered | After AAC 160k |
|---|---|---|---|
| Integrated loudness | −27.5 LUFS | −18.2 LUFS | −18.3 LUFS |
| LRA | 7.2 LU | 4.1 LU | — |
| True peak | −3.8 dBTP | −1.7 dBTP | −1.5 dBTP |

- Clip-to-clip spread: 6.1 → 0.2 LU.
- Duration sample-exact.
- Pauses after gain: all 224 identical. After the limiter, measured on the written file: 224/224
  pauses kept in all 13 clips. In 3 clips a boundary moved by 10–20 ms, the largest exactly 20 ms at
  the end of a 0.43 s pause in e1-mfgp: the limiter's release lowers the next word's first frame
  below the threshold. This is within the stated tolerance, not identical.
- Samples reduced by more than 1 dB: 0.93%; largest reduction 6.4 dB, on isolated transients.

**Applied after synthesis (PRODUCTION.md Milestone 8a):**
- On the 26 calm clips at −18 LUFS, the worst clip needs limiting on 1.02% of speech blocks (more than 1%;
  worst reduction 5.5 dB). The fallback is therefore applied: **all four episodes are mastered to −20 LUFS**
  (worst 0.23%, 3.5 dB).
- The limiter detector now runs at 8× (192 kHz, the rate of the ffmpeg meter) with a closed-loop re-check
  of the written WAV.

## 4. Reuse and budget

The instructions are part of every request hash, so **no old clip matches a calm-style request.** Mixing
the six old brisk clips with 21 calm clips would bring back exactly the tone and loudness mismatch
reported. Dry run (`scripts/video_series/audio_plan.py` → `audio-plan-dryrun.json`), checked against the
current manifest, the historical ledger, and any series-executor ledger
(`budget.reserved_usd`, the same rule as the executor guard; no series ledger exists today):

| Option | New requests | Characters | Projected reservation | Headroom |
|---|---|---|---|---|
| **A (recommended): all 27 clips in the calm style** | 27 | 16,278 | $13.40 + $5.40 = **$18.80** | $1.20 (6 retries) |
| B: keep 6 old brisk clips + 21 calm (superseded) | 21 | 11,798 | $17.60 | $2.40 (not recommended: inconsistent tone) |

The old 21-missing / 6-reused plan is superseded. Nothing is sent until production review accepts the
exact instruction text above, the manifest is regenerated with it (all clips new), and the executor
runs with that manifest's hash and an approval reference.

## 5. Final checks per episode (after synthesis)

- ffprobe and ebur128 on the exported MP4: integrated loudness within ±0.5 LU of the target (−20 LUFS for
  the final series), true peak ≤ −1.5 dBTP, LRA reported.
- Final-AAC pauses: within 50 ms. A larger move counts only as **gate-threshold instability of the pause
  detector**, under the contract in PRODUCTION.md Milestone 8c:
  - the frames that switch are within 1 dB of the gate;
  - the speech edge is at the same place within 20 ms;
  - the speech is complete;
  - the pause counts are equal.

  The raw result is kept in the receipt. This is a level and timing check, not a listening judgement.
- Per-scene loudness within ±1 LU. Audio and video durations equal. No subtitle track (captions are
  burned in).
- Speaking rate per new clip (characters per second) compared with the old median of 13.5 chars/s.
- Pause counts and longest pauses per clip, before and after the limiter (tolerance 20 ms). Beat timing
  is re-measured from the new audio; no speed-up.
- A human listening pass for calmness and natural emphasis. The numbers above cannot certify that.
