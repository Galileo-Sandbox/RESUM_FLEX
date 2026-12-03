#!/usr/bin/env python3
"""Reproducible narration mastering for the series (ffmpeg + numpy; no tempo or pause edits).

Plan (one episode = one track):
  1. Per clip: measure integrated loudness I (EBU R128 / BS.1770, ffmpeg ebur128) and apply ONE
     static gain to TARGET_LUFS. This removes the clip-to-clip jumps the old movie had (6.1 LU)
     while leaving each clip's own phrasing, emphasis and pauses untouched (no compressor, no
     dynamic loudnorm, no dynaudnorm).
  2. Assemble the episode exactly as the timeline does (lead silence + whole clip + tail silence).
  3. True-peak safety only: 4x oversample, a fast look-ahead peak limiter at CEILING_DBTP (acts on
     isolated transients; measured need at -18 LUFS: <1 % of 10 ms speech blocks), back to 24 kHz.
  4. Verify, and refuse the export otherwise: sample-exact duration; true peak <= ceiling;
     episode I within ±0.5 LU of target; every scene's I within ±1 LU of target; the pause
     structure of every clip unchanged (silencedetect at a gain-shifted threshold).

usage (prototype on the existing old-movie clips, writes to proofs_root/series-audio-analysis/):
  python scripts/video_series/audio_master.py --prototype
"""

from __future__ import annotations

import argparse
import json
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
LIMIT_DBTP = -2.0  # limiter works 0.5 dB below the ceiling: headroom for resampling and AAC
SR = 24000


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
            if i - start >= 25 and start > 0 and i < n:
                out.append((start / 100, i / 100))
            start = None
    return out


def true_peak_limit(x, ceiling_db=LIMIT_DBTP, lookahead_ms=2.0, release_ms=60.0):
    """Look-ahead peak limiter on the 4x-oversampled signal (true-peak safe); unity elsewhere."""
    from scipy.ndimage import maximum_filter1d
    from scipy.signal import resample_poly

    up = resample_poly(x, 4, 1)
    c = 10 ** (ceiling_db / 20)
    la = int(4 * SR * lookahead_ms / 1000)
    need = np.minimum(1.0, c / np.maximum(maximum_filter1d(np.abs(up), size=2 * la + 1), 1e-12))
    g = np.empty_like(need)  # instant attack (look-ahead), smooth release
    a = np.exp(-1.0 / (4 * SR * release_ms / 1000))
    cur = 1.0
    for i, v in enumerate(need):
        cur = v if v < cur else v + (cur - v) * a
        g[i] = cur
    y = resample_poly(up * g, 1, 4)[: len(x)]
    touched = float((g < 0.999).mean())  # any reduction, including release tails
    over1db = float((g < 10 ** (-1 / 20)).mean())  # reduced by more than 1 dB
    return y, (touched, over1db), float(20 * np.log10(g.min()))


def same_pauses(a, b, tol):
    """Same number of pauses and every start/end within tol seconds."""
    return len(a) == len(b) and all(
        abs(x[0] - y[0]) <= tol + 1e-9 and abs(x[1] - y[1]) <= tol + 1e-9  # 1e-9: float frame times
        for x, y in zip(a, b, strict=True)
    )


def master(clips, leads, tails, out_wav, target=TARGET_LUFS):
    """clips: audio paths; leads/tails: silence seconds per clip. Returns the verification report."""  # noqa: E501
    parts, rep = [], {"target_LUFS": target, "ceiling_dBTP": CEILING_DBTP, "clips": []}
    source_pauses = []
    for p, lead, tail in zip(clips, leads, tails, strict=True):
        m = measure(p)
        g = target - m["I"]
        x = decode(p)
        before = pauses(x, -45.0)
        y = x * 10 ** (g / 20)
        after = pauses(y, -45.0 + g)
        same = same_pauses(before, after, 1e-9)
        rep["clips"].append(
            {
                "file": Path(p).name,
                "I_before": m["I"],
                "gain_dB": round(g, 2),
                "samples": len(x),
                "pauses": len(before),
                "pauses_unchanged_after_gain": same,
            }
        )
        source_pauses.append((before, g))
        parts += [np.zeros(int(round(lead * SR))), y, np.zeros(int(round(tail * SR)))]
    track = np.concatenate(parts)
    lim, frac, maxred = true_peak_limit(track)
    assert len(lim) == len(track)
    write_wav(lim, out_wav)
    m = measure(out_wav)
    rep.update(
        samples=len(lim),
        duration_s=len(lim) / SR,
        limited_sample_fraction=round(frac[0], 5),
        reduced_over_1dB_fraction=round(frac[1], 5),
        max_limiter_reduction_dB=round(maxred, 2),
        episode=m,
    )
    # per-clip loudness and pauses measured on the WRITTEN, limited output
    final = decode(out_wav)
    assert len(final) == len(lim), "written file length differs"
    off = 0
    for c, (before, g), lead, tail in zip(rep["clips"], source_pauses, leads, tails, strict=True):
        a = off + int(round(lead * SR))
        seg = final[a : a + c["samples"]]
        out_p = pauses(seg, -45.0 + g)
        c["pauses_after_limiter"] = len(out_p)
        c["pauses_unchanged_after_limiter"] = same_pauses(before, out_p, PAUSE_TOL_S)
        c["max_pause_boundary_shift_s"] = (
            round(
                max(
                    (
                        abs(x - y)
                        for b, o in zip(before, out_p, strict=False)
                        for x, y in zip(b, o, strict=True)
                    ),
                    default=0.0,
                ),
                3,
            )
            if len(before) == len(out_p)
            else None
        )
        tmp = Path(out_wav).with_suffix(".seg.wav")
        write_wav(seg, tmp)
        c["I_after"] = measure(tmp)["I"]
        tmp.unlink()
        off = a + c["samples"] + int(round(tail * SR))
    ia = [c["I_after"] for c in rep["clips"]]
    rep["checks"] = {
        "duration_sample_exact": len(lim)
        == sum(
            int(round(ld * SR)) + c["samples"] + int(round(tl * SR))
            for c, ld, tl in zip(rep["clips"], leads, tails, strict=True)
        ),
        "true_peak_ok": m["TP"] <= CEILING_DBTP + 0.05,
        "episode_I_within_0.5LU": abs(m["I"] - target) <= 0.5,
        "scenes_within_1LU": max(abs(v - target) for v in ia) <= 1.0,
        "pauses_unchanged_after_gain": all(c["pauses_unchanged_after_gain"] for c in rep["clips"]),
        "pauses_unchanged_after_limiter_within_tolerance": all(
            c["pauses_unchanged_after_limiter"] for c in rep["clips"]
        ),
        "pause_tolerance_s": PAUSE_TOL_S,
        "clip_I_spread_after_LU": round(max(ia) - min(ia), 2),
    }
    return rep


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
