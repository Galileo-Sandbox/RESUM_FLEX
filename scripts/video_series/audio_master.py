#!/usr/bin/env python3
"""Reproducible narration mastering for the series (ffmpeg + numpy).

Mastering itself makes no tempo, cut or pause edit. The series' 1.1x playback is a separate,
earlier step on each whole clip (tempo_clip: pitch-preserving ffmpeg atempo, checked against the
measured accelerated audio before mastering); mastering then works on those processed clips.

Plan (one episode = one track):
  1. Per clip: measure integrated loudness I (EBU R128 / BS.1770, ffmpeg ebur128) and apply ONE
     static gain to TARGET_LUFS. This removes the clip-to-clip jumps the old movie had (6.1 LU)
     while leaving each clip's own phrasing, emphasis and pauses untouched (no compressor, no
     dynamic loudnorm, no dynaudnorm).
  2. Assemble the episode exactly as the timeline does (lead silence + whole clip + tail silence).
  3. True-peak safety only: a look-ahead peak limiter detecting on the 8x oversampled signal and
     applying its gain to the original samples (LIMIT_DBTP, closed-loop re-check of the written
     WAV, deadband retry; see true_peak_limit and master).
  4. Verify, and refuse the export otherwise: sample-exact duration; true peak <= ceiling;
     episode I within ±0.5 LU of target; every scene's I within ±1 LU of target; the pause
     structure of every clip unchanged (silencedetect at a gain-shifted threshold).

usage (prototype on the existing old-movie clips, writes to proofs_root/series-audio-analysis/):
  python scripts/video_series/audio_master.py --prototype
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from storage import project_dir  # noqa: E402
from timeline import ffbin  # noqa: E402

TARGET_LUFS = -18.0
CEILING_DBTP = -1.5
PAUSE_TOL_S = 0.02  # pause-boundary tolerance after limiting: two 10 ms analysis frames
# Final AAC stage: lossy coding moves quiet word tails (about -34 dB, at the -45 dBFS + gain
# gate) by up to 40 ms in measured tests, while onsets and sample alignment are unchanged; timing
# itself is proven by a zero-lag cross-correlation against the mastered WAV.
AAC_PAUSE_TOL_S = 0.05
LIMIT_DBTP = -2.0  # limiter works 0.5 dB below the ceiling: headroom for resampling and AAC
OVERSAMPLE = (
    8  # limiter detector: 8 x 24 kHz = 192 kHz, the rate of ffmpeg's ebur128 true-peak meter
)
WAV_TP_TARGET = (
    LIMIT_DBTP + 0.3
)  # closed loop: measured true peak of the written WAV must not exceed this
LIMIT_ITERATIONS = 4
DEADBAND_DB = 0.05  # retry only: skip limiter reductions below this (release tails), see master()
SR = 24000
# Final-AAC pause contract (PRODUCTION.md Milestone 8c). A pause boundary that moves by more than
# AAC_PAUSE_TOL_S between the source and the decoded AAC is accepted only as gate-threshold
# instability, never as a blanket waiver, and only when ALL of these hold:
#   * same number of pauses (no pause appears or disappears);
#   * every 10 ms frame between the two boundary positions whose quiet/not-quiet call differs
#     ("flipped frame") lies within GATE_MARGIN_DB of the gate in the mastered WAV and changed level
#     by at most CODEC_LEVEL_DB in the AAC (a cut would change it by tens of dB);
#   * there is at least one flipped frame (a move with no flip is unexplained);
#   * the neighbouring speech edge (first frame >= gate + SPEECH_DB after a pause end, last such
#     frame before a pause start) is at the same place in the WAV and the AAC within PAUSE_TOL_S;
#   * the clip's speech is complete: every WAV frame >= gate + SPEECH_DB stays >= gate +
#     SPEECH_FLOOR_DB in the AAC and changes by at most CODEC_LEVEL_DB.
# The PCM (limited WAV) stage keeps the strict PAUSE_TOL_S with no exception. Every raw crossing
# and every moved boundary is recorded in the audio receipt.
GATE_MARGIN_DB = 1.0
CODEC_LEVEL_DB = 1.5  # measured on Episodes 1-3: speech frames change <= 1.26 dB, flips <= 1.32 dB
SPEECH_DB = 6.0
SPEECH_FLOOR_DB = 3.0
# Near-minimum pause contract (final AAC only): a pause may appear or disappear only if it is at
# the detector's minimum length (MIN_PAUSE_FRAMES, +1 frame), every frame whose quiet/not-quiet
# call differs lies within GATE_MARGIN_DB of the gate and changed by at most CODEC_LEVEL_DB, and
# the other signal is still quiet over the interval apart from those frames (a run of at least
# MIN_PAUSE_FRAMES - 1 frames). Raw counts and intervals are always recorded.
MIN_PAUSE_FRAMES = 25  # pauses(): >= 0.25 s of 10 ms frames below the gate
NEAR_MIN_EXTRA_FRAMES = 1  # an unmatched pause may be at most one 10 ms frame above the minimum


def run(*args, capture=True):
    return subprocess.run([str(a) for a in args], capture_output=capture, text=True, check=True)


def measure(path_or_args):
    """Integrated loudness, LRA and true peak of a file (or of an ffmpeg input spec list)."""
    inp = ["-i", str(path_or_args)] if isinstance(path_or_args, (str, Path)) else path_or_args
    err = subprocess.run(
        [
            ffbin("ffmpeg"),
            "-hide_banner",
            "-nostats",
            *inp,
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    ).stderr
    s = err[err.rfind("Summary:") :]
    return {
        "I": float(re.search(r"I:\s*(-?[\d.]+) LUFS", s).group(1)),
        "LRA": float(re.search(r"LRA:\s*(-?[\d.]+) LU", s).group(1)),
        "TP": float(re.search(r"True peak:\s*Peak:\s*(-?[\d.]+) dBFS", s, re.S).group(1)),
    }


def decode(path):
    raw = subprocess.run(
        [
            ffbin("ffmpeg"),
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def write_wav(x, path):
    subprocess.run(
        [
            ffbin("ffmpeg"),
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            str(SR),
            "-ac",
            "1",
            "-i",
            "-",
            "-c:a",
            "pcm_s24le",
            str(path),
        ],
        input=x.astype(np.float32).tobytes(),
        check=True,
    )


def tempo_clip(path, tempo):
    """Pitch-preserving tempo change of one whole clip (ffmpeg atempo, WSOLA), cached by content.

    Returns the source path unchanged for tempo 1.0. Otherwise the clip is decoded at SR and
    written once to cache_root/series-tempo/<source sha256[:16]>-x<tempo>.wav (pcm_s24le); the
    result is reused while the source bytes are the same. No gain, filter or cut is applied: the
    voice, wording and pauses stay, only played faster (duration / tempo).
    """
    import hashlib

    if tempo == 1.0:
        return Path(path)
    src = Path(path)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    out = project_dir("cache_root", "series-tempo") / f"{sha[:16]}-x{tempo:g}.wav"
    if not out.is_file():
        tmp = out.with_suffix(".part.wav")
        run(
            ffbin("ffmpeg"),
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-af",
            f"aresample={SR},atempo={tempo:g}",
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-c:a",
            "pcm_s24le",
            str(tmp),
        )
        tmp.replace(out)
    return out


def pauses(x, thr_db):
    """Pause intervals (>= 0.25 s below thr_db, 10 ms frames) inside the clip, in seconds."""
    f = SR // 100
    n = len(x) // f
    rms = np.sqrt((x[: n * f].reshape(n, f) ** 2).mean(1) + 1e-20)
    quiet = 20 * np.log10(rms) < thr_db
    out, start = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if i - start >= MIN_PAUSE_FRAMES and start > 0 and i < n:
                out.append((start / 100, i / 100))
            start = None
    return out


def true_peak_limit(
    x,
    ceiling_db=LIMIT_DBTP,
    lookahead_ms=2.0,
    release_ms=60.0,
    oversample=OVERSAMPLE,
    deadband_db=0.0,
):
    """Look-ahead true-peak limiter.

    The gain is computed on the oversampled signal (inter-sample peaks; 8x = 192 kHz, the rate of
    ffmpeg's ebur128 true-peak meter that the export gate uses), reduced to one gain per
    original sample (minimum over that sample's oversampled neighbourhood) and applied to the
    ORIGINAL samples. Where the limiter is inactive the audio passes through bit-for-bit: an earlier
    version resampled the whole programme up and down, whose filter attenuated near-Nyquist breath
    and sibilant energy by 0.3-0.7 dB (measured on e1-cnp) even with no limiting.
    """
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    from scipy.signal import resample_poly

    os_ = oversample
    up = resample_poly(x, os_, 1)
    c = 10 ** (ceiling_db / 20)
    la = int(os_ * SR * lookahead_ms / 1000)
    need = np.minimum(1.0, c / np.maximum(maximum_filter1d(np.abs(up), size=2 * la + 1), 1e-12))
    g = np.empty_like(need)  # instant attack (look-ahead), smooth release
    a = np.exp(-1.0 / (os_ * SR * release_ms / 1000))
    cur = 1.0
    for i, v in enumerate(need):
        cur = v if v < cur else v + (cur - v) * a
        g[i] = cur
    n = len(x)
    gs = np.ones(n * os_)
    gs[: min(len(g), n * os_)] = g[: n * os_]
    # conservative: minimum over each original sample and its neighbours
    g_orig = minimum_filter1d(gs.reshape(n, os_).min(axis=1), size=3)
    if deadband_db > 0:
        # reductions smaller than deadband_db (release tails) are not applied: those samples pass
        # through bit-for-bit. Peaks can rise by at most deadband_db; the caller re-measures them.
        g_orig[g_orig > 10 ** (-deadband_db / 20)] = 1.0
    y = x * g_orig
    # activity: [0, 1] = the gain actually applied to the original samples (after any deadband);
    # [2, 3] = the oversampled detector gain before the deadband (the earlier, pre-deadband metric)
    frac = (
        float((g_orig < 0.999).mean()),  # applied: any reduction, including release tails
        float((g_orig < 10 ** (-1 / 20)).mean()),  # applied: reduced by more than 1 dB
        float((g < 0.999).mean()),
        float((g < 10 ** (-1 / 20)).mean()),
    )
    return y, frac, float(20 * np.log10(g_orig.min()))


def same_pauses(a, b, tol):
    """Same number of pauses and every start/end within tol seconds."""
    return len(a) == len(b) and all(
        abs(x[0] - y[0]) <= tol + 1e-9 and abs(x[1] - y[1]) <= tol + 1e-9  # 1e-9: float frame times
        for x, y in zip(a, b, strict=True)
    )


def master(clips, leads, tails, out_wav, target=TARGET_LUFS, scene_samples=None):
    """Master whole clips into one track and verify the written result.

    clips: audio paths; leads: silence seconds before each clip; tails: silence seconds after it,
    or scene_samples: the exact sample length of each scene (the tail absorbs the remainder, so
    clip start times never move). One static gain per clip, then true-peak limiting of the track.
    """
    parts, rep = (
        [],
        {
            "target_LUFS": target,
            "ceiling_dBTP": CEILING_DBTP,
            "pause_tolerance_s": PAUSE_TOL_S,
            "sample_rate": SR,
            "clips": [],
        },
    )
    off = 0
    for k, (p, lead, tail) in enumerate(zip(clips, leads, tails, strict=True)):
        m = measure(p)
        g = target - m["I"]
        x = decode(p)
        before = pauses(x, -45.0)
        y = x * 10 ** (g / 20)
        ls = int(round(lead * SR))
        ts = (
            (scene_samples[k] - ls - len(x)) if scene_samples is not None else int(round(tail * SR))
        )
        if ts < 0:
            raise SystemExit(f"{Path(p).name}: clip longer than its scene slot by {-ts} samples")
        rep["clips"].append(
            {
                "file": Path(p).name,
                "I_before": m["I"],
                "TP_before": m["TP"],
                "gain_dB": round(g, 2),
                "samples": len(x),
                "start_sample": off + ls,
                "lead_samples": ls,
                "tail_samples": ts,
                "pauses": len(before),
                "pause_intervals_s": before,
                "pauses_unchanged_after_gain": same_pauses(before, pauses(y, -45.0 + g), 1e-9),
            }
        )
        parts += [np.zeros(ls), y, np.zeros(ts)]
        off += ls + len(x) + ts
    track = np.concatenate(parts)
    expected = sum(scene_samples) if scene_samples is not None else off
    # closed loop on the gate's own meter: applying one gain per original sample cannot place every
    # inter-sample peak exactly, so if ffmpeg measures the written WAV above WAV_TP_TARGET the
    # limiter threshold is lowered by the measured excess and the track is limited again (from the
    # unlimited track, never cumulatively). The ceiling itself is never changed.
    # Second loop (deadband): if the strict PCM pause check fails, the whole limiting is redone once
    # with DEADBAND_DB, i.e. release-tail reductions under 0.05 dB are not applied. This is strictly
    # less processing; the pause check itself is unchanged. Episodes that pass without it are
    # bit-identical to the version without the deadband.
    rep["limiter_passes"] = []
    for deadband in (0.0, DEADBAND_DB):
        threshold = LIMIT_DBTP
        for _ in range(LIMIT_ITERATIONS):
            lim, frac, maxred = true_peak_limit(track, ceiling_db=threshold, deadband_db=deadband)
            assert len(lim) == len(track) == expected
            write_wav(lim, out_wav)
            tp = measure(out_wav)["TP"]
            rep["limiter_passes"].append(
                {
                    "threshold_dBTP": round(threshold, 2),
                    "deadband_dB": deadband,
                    "measured_TP_dBTP": tp,
                }
            )
            if tp <= WAV_TP_TARGET:
                break
            threshold -= tp - WAV_TP_TARGET + 0.05
        rep.update(
            samples=len(lim),
            duration_s=len(lim) / SR,
            limiter_deadband_dB=deadband,
            limited_sample_fraction=round(frac[0], 5),
            reduced_over_1dB_fraction=round(frac[1], 5),
            detector_gain_reduced_fraction_pre_deadband=round(frac[2], 5),
            detector_gain_over_1dB_fraction_pre_deadband=round(frac[3], 5),
            max_limiter_reduction_dB=round(maxred, 2),
        )
        final = decode(out_wav)
        rep["limited_wav"] = verify_segments(final, measure(out_wav), rep, target, expected)
        if rep["limited_wav"]["checks"]["pauses_within_tolerance"]:
            break
        if deadband == 0.0:
            # keep the failed strict first pass auditable: its passes, checks and every clip's raw
            # pause intervals and largest shift (the second pass overwrites rep["limited_wav"])
            rep["pause_failures_without_deadband"] = [
                c["file"] for c in rep["limited_wav"]["clips"] if not c["pauses_within_tolerance"]
            ]
            rep["first_pass_without_deadband"] = {
                "limiter_passes": list(rep["limiter_passes"]),
                "limited_sample_fraction": rep["limited_sample_fraction"],
                "reduced_over_1dB_fraction": rep["reduced_over_1dB_fraction"],
                "checks": rep["limited_wav"]["checks"],
                "clips": rep["limited_wav"]["clips"],
            }
    rep["episode"] = rep["limited_wav"]["whole"]
    rep["checks"] = rep["limited_wav"]["checks"] | {
        "pauses_unchanged_after_gain": all(c["pauses_unchanged_after_gain"] for c in rep["clips"])
    }
    return rep


def verify_segments(
    pcm, whole, rep, target, expected_samples, length_tol_samples=0, pause_tol=PAUSE_TOL_S
):
    """Per-clip loudness and pause checks on a decoded track (limited WAV or final AAC)."""
    out = {"whole": whole, "decoded_samples": len(pcm), "clips": []}
    tmp_dir = project_dir("cache_root", "series-audio-verify")
    for c in rep["clips"]:
        seg = pcm[c["start_sample"] : c["start_sample"] + c["samples"]]
        g = c["gain_dB"]
        out_p = pauses(seg, -45.0 + g)
        before = [tuple(v) for v in c["pause_intervals_s"]]
        shift = (
            max(
                (
                    abs(x - y)
                    for b, o in zip(before, out_p, strict=True)
                    for x, y in zip(b, o, strict=True)
                ),
                default=0.0,
            )
            if len(before) == len(out_p)
            else None
        )
        tmp = tmp_dir / f"segment-{os.getpid()}.wav"  # per process: parallel exports
        write_wav(seg, tmp)
        seg_i = measure(tmp)["I"]
        tmp.unlink()
        out["clips"].append(
            {
                "file": c["file"],
                "I": seg_i,
                "pauses": len(out_p),
                "pause_intervals_s": [list(v) for v in out_p],
                "pauses_within_tolerance": same_pauses(before, out_p, pause_tol),
                "max_pause_boundary_shift_s": None if shift is None else round(shift, 3),
            }
        )
    ia = [c["I"] for c in out["clips"]]
    out["pause_tolerance_s"] = pause_tol
    out["checks"] = {
        "duration_samples_ok": abs(len(pcm) - expected_samples) <= length_tol_samples,
        "true_peak_ok": whole["TP"] <= CEILING_DBTP + 0.05,
        "episode_I_within_0.5LU": abs(whole["I"] - target) <= 0.5,
        "clips_within_1LU": max(abs(v - target) for v in ia) <= 1.0,
        "clip_I_spread_LU": round(max(ia) - min(ia), 2),
        "pauses_within_tolerance": all(c["pauses_within_tolerance"] for c in out["clips"]),
    }
    return out


def alignment_lag(reference, test, max_lag=2048, window_s=20.0):
    """Sample lag of test relative to reference (FFT cross-correlation, first speech window)."""
    from scipy.signal import correlate

    start = int(np.argmax(np.abs(reference) > 1e-3))
    n = int(window_s * SR)
    a, b = reference[start : start + n], test[start : start + n]
    m = min(len(a), len(b))
    c = correlate(b[:m], a[:m], mode="full", method="fft")
    mid = m - 1
    return int(np.argmax(c[mid - max_lag : mid + max_lag + 1]) - max_lag)


def frame_levels(x):
    """RMS level (dBFS) of each 10 ms frame, exactly as pauses() computes it."""
    f = SR // 100
    n = len(x) // f
    return 20 * np.log10(np.sqrt((x[: n * f].reshape(n, f) ** 2).mean(1) + 1e-20))


def match_pauses(ref_pauses, test_pauses):
    """Pair pauses that overlap in time, in order: (pairs, unmatched_ref, unmatched_test)."""
    pairs, used, un_ref = [], set(), []
    j0 = 0
    for r_ in ref_pauses:
        hit = None
        for j in range(j0, len(test_pauses)):
            t = test_pauses[j]
            if t[0] < r_[1] and r_[0] < t[1]:
                hit = j
                break
            if t[0] >= r_[1]:
                break
        if hit is None:
            un_ref.append(r_)
        else:
            pairs.append((r_, test_pauses[hit]))
            used.add(hit)
            j0 = hit + 1
    un_test = [t for j, t in enumerate(test_pauses) if j not in used]
    return pairs, un_ref, un_test


def near_min_pause_change(interval, lr, lt, thr_db, side):
    """Is one unmatched pause a near-minimum gate-threshold change? interval in seconds;
    side "reference" (pause vanished in the AAC) or "aac" (pause appeared in the AAC)."""
    a, b = int(round(interval[0] * 100)), int(round(interval[1] * 100))
    m = min(len(lr), len(lt))
    a, b = max(0, a), min(b, m)
    length = b - a
    quiet_r, quiet_t = lr[a:b] < thr_db, lt[a:b] < thr_db
    flips = [a + i for i in range(length) if quiet_r[i] != quiet_t[i]]
    other_quiet = quiet_t if side == "reference" else quiet_r
    run = best = 0
    best_end = a
    for i, q in enumerate(other_quiet):
        run = run + 1 if q else 0
        if run > best:
            best, best_end = run, a + i + 1
    # the same quiet run in the other, unfiltered signal, extended beyond the interval
    other_full = (lt if side == "reference" else lr)[:m] < thr_db
    run_s, run_e = best_end - best, best_end
    if best:
        while run_s > 0 and other_full[run_s - 1]:
            run_s -= 1
        while run_e < m and other_full[run_e]:
            run_e += 1
    ok = (
        MIN_PAUSE_FRAMES <= length <= MIN_PAUSE_FRAMES + NEAR_MIN_EXTRA_FRAMES
        and bool(flips)
        and all(abs(lr[i] - thr_db) <= GATE_MARGIN_DB for i in flips)
        and all(abs(lt[i] - lr[i]) <= CODEC_LEVEL_DB for i in flips)
        and best >= MIN_PAUSE_FRAMES - 1
    )
    return {
        "interval_s": [interval[0], interval[1]],
        "present_in": side,
        "length_frames": length,
        "flipped_frames": [
            {
                "t_s": i / 100,
                "wav_minus_gate_dB": round(float(lr[i] - thr_db), 2),
                "aac_minus_gate_dB": round(float(lt[i] - thr_db), 2),
            }
            for i in flips
        ],
        "longest_quiet_run_other_frames": best,
        "other_quiet_run_s": [run_s / 100, run_e / 100] if best else None,
        "near_minimum_gate_marginal": ok,
    }


def explain_pause_moves(ref_seg, test_seg, thr_db, ref_pauses, tol=AAC_PAUSE_TOL_S):
    """Classify pause boundaries that moved by more than tol (see the contract above SR).

    ref_seg: the mastered WAV segment of one clip; test_seg: the decoded AAC segment;
    ref_pauses: the clip's reference pause intervals (s); thr_db: the clip's gate (dBFS).
    """
    lr, lt = frame_levels(ref_seg), frame_levels(test_seg)
    m = min(len(lr), len(lt))
    lr, lt = lr[:m], lt[:m]
    test_pauses = pauses(test_seg, thr_db)
    speech = lr >= thr_db + SPEECH_DB
    if speech.any():
        change = float(np.abs(lt - lr)[speech].max())
        floor = float((lt - thr_db)[speech].min())
    else:
        change, floor = 0.0, float("inf")
    complete = {
        "speech_frames": int(speech.sum()),
        "max_speech_level_change_dB": round(change, 3),
        "min_speech_above_gate_dB": round(floor, 2),
        "ok": change <= CODEC_LEVEL_DB and floor >= SPEECH_FLOOR_DB,
    }
    quiet_r, quiet_t = lr < thr_db, lt < thr_db
    edge_tol = int(round(PAUSE_TOL_S * 100))

    def speech_edge(levels, kind, lo, hi):
        idx = np.flatnonzero(levels >= thr_db + SPEECH_DB)
        if kind == "end":
            after = idx[idx >= hi]
            return int(after[0]) if len(after) else None
        before = idx[idx < lo]
        return int(before[-1]) if len(before) else None

    moved = []
    count_equal = len(ref_pauses) == len(test_pauses)
    pairs, un_ref, un_test = match_pauses([tuple(v) for v in ref_pauses], test_pauses)
    count_changes = [near_min_pause_change(v, lr, lt, thr_db, "reference") for v in un_ref] + [
        near_min_pause_change(v, lr, lt, thr_db, "aac") for v in un_test
    ]
    # every matched pair is checked the same way as before
    for k, (r, t) in enumerate(pairs):
        for j, kind in enumerate(("start", "end")):
            rb, tb = float(r[j]), float(t[j])
            if abs(rb - tb) <= tol + 1e-9:
                continue
            lo, hi = int(round(min(rb, tb) * 100)), int(round(max(rb, tb) * 100))
            flips = [i for i in range(lo, min(hi, m)) if quiet_r[i] != quiet_t[i]]
            er, et = speech_edge(lr, kind, lo, hi), speech_edge(lt, kind, lo, hi)
            ok = (
                bool(flips)
                and all(abs(lr[i] - thr_db) <= GATE_MARGIN_DB for i in flips)
                and all(abs(lt[i] - lr[i]) <= CODEC_LEVEL_DB for i in flips)
                and er is not None
                and et is not None
                and abs(er - et) <= edge_tol
            )
            moved.append(
                {
                    "pause_index": k,
                    "boundary": kind,
                    "reference_s": rb,
                    "aac_s": tb,
                    "shift_s": round(tb - rb, 3),
                    "flipped_frames": [
                        {
                            "t_s": i / 100,
                            "wav_minus_gate_dB": round(float(lr[i] - thr_db), 2),
                            "aac_minus_gate_dB": round(float(lt[i] - thr_db), 2),
                        }
                        for i in flips
                    ],
                    "speech_edge_wav_s": None if er is None else er / 100,
                    "speech_edge_aac_s": None if et is None else et / 100,
                    "gate_marginal": ok,
                }
            )
    return {
        "gate_dBFS": round(thr_db, 2),
        "pauses_reference_s": [list(v) for v in ref_pauses],
        "pauses_aac_s": [list(v) for v in test_pauses],
        "pause_count_equal": count_equal,
        "pause_count_changes": count_changes,
        "moved_boundaries": moved,
        "speech_completeness": complete,
        "accepted": complete["ok"]
        and all(v["gate_marginal"] for v in moved)
        and all(c["near_minimum_gate_marginal"] for c in count_changes),
    }


def verify_final_media(path, rep, target, reference_wav):
    """Decode the exported file's audio (AAC) and repeat every check on what viewers will hear."""
    pcm = decode(path)
    # AAC decoding may differ from the WAV length by encoder framing: allow one 1024-sample frame
    out = verify_segments(
        pcm,
        measure(path),
        rep,
        target,
        rep["samples"],
        length_tol_samples=1024,
        pause_tol=AAC_PAUSE_TOL_S,
    )
    ref = decode(reference_wav)
    out["alignment_lag_samples"] = alignment_lag(ref, pcm)
    out["checks"]["sample_alignment_zero_lag"] = out["alignment_lag_samples"] == 0
    # raw 50 ms comparison is kept (reported, not gating); the gate is the contract above SR
    out["raw_pauses_within_tolerance"] = out["checks"].pop("pauses_within_tolerance")
    for c, oc in zip(rep["clips"], out["clips"], strict=True):
        a, b = c["start_sample"], c["start_sample"] + c["samples"]
        oc["pause_contract"] = explain_pause_moves(
            ref[a:b], pcm[a:b], -45.0 + c["gain_dB"], [tuple(v) for v in c["pause_intervals_s"]]
        )
    for oc in out["clips"]:
        oc["accepted_as_gate_marginal"] = (not oc["pauses_within_tolerance"]) and oc[
            "pause_contract"
        ]["accepted"]
    out["accepted_gate_marginal_moves"] = sum(
        len(oc["pause_contract"]["moved_boundaries"])
        for oc in out["clips"]
        if oc["accepted_as_gate_marginal"]
    )
    out["checks"]["pauses_within_tolerance_or_gate_marginal"] = all(
        oc["pauses_within_tolerance"] or oc["pause_contract"]["accepted"] for oc in out["clips"]
    )
    out["raw_pause_counts_equal"] = all(
        oc["pause_contract"]["pause_count_equal"] for oc in out["clips"]
    )  # reported, not gating
    out["accepted_near_minimum_pause_changes"] = sum(
        len(oc["pause_contract"]["pause_count_changes"]) for oc in out["clips"]
    )
    out["checks"]["pause_counts_equal_or_near_minimum"] = all(
        oc["pause_contract"]["pause_count_equal"]
        or all(c["near_minimum_gate_marginal"] for c in oc["pause_contract"]["pause_count_changes"])
        for oc in out["clips"]
    )
    out["checks"]["speech_frames_complete"] = all(
        oc["pause_contract"]["speech_completeness"]["ok"] for oc in out["clips"]
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prototype", action="store_true", help="master the 13 existing old-movie clips"
    )
    ap.add_argument("--target", type=float, default=TARGET_LUFS)
    args = ap.parse_args()
    if not args.prototype:
        ap.error("only --prototype is available here; episode.py calls master() for real exports")
    old = HERE.parents[1] / "docs/media/framework-audio"
    clips = [old / c["file"] for c in json.loads((old / "manifest.json").read_text())["clips"]]
    out = project_dir("proofs_root", "series-audio-analysis")
    raw = out / "prototype-old-movie-raw.wav"
    # raw reference: same order and gaps, no processing
    parts = []
    for p in clips:
        parts += [np.zeros(int(0.7 * SR)), decode(p), np.zeros(int(1.0 * SR))]
    write_wav(np.concatenate(parts), raw)
    rep = master(
        clips,
        [0.7] * len(clips),
        [1.0] * len(clips),
        out / f"prototype-old-movie-mastered{int(args.target)}.wav",
        args.target,
    )
    rep["raw_reference"] = measure(raw)
    (out / f"prototype-master{int(args.target)}.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(
        json.dumps(
            {
                k: rep[k]
                for k in (
                    "raw_reference",
                    "episode",
                    "limited_sample_fraction",
                    "reduced_over_1dB_fraction",
                    "max_limiter_reduction_dB",
                    "checks",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
