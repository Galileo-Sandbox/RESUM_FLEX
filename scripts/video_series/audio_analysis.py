#!/usr/bin/env python3
"""Measure the existing Sage narration clips (ffmpeg/ffprobe only; no ASR, no model download).

For every MP3 in docs/media/framework-audio/ it records:
  * EBU R128 / ITU-R BS.1770 (ffmpeg `ebur128=peak=true`): integrated loudness I (LUFS),
    loudness range LRA (LU) and true peak (dBTP);
  * the distribution of short-term loudness S (3 s window, 100 ms steps) over speech frames,
    to see how much loudness moves INSIDE a clip;
  * pauses (silencedetect at -45 dBFS, at least 0.25 s): count, total, median and longest;
  * speaking rate: recorded request characters (cost ledger) / duration, and / speech-only time.
Clips in the old single-movie manifest and the six clips planned for reuse in the series are
flagged. Writes JSON + Markdown to proofs_root/series-audio-analysis/.

usage: python scripts/video_series/audio_analysis.py
"""

from __future__ import annotations

import json
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from storage import project_dir  # noqa: E402
from timeline import ffbin  # noqa: E402

OLD = REPO / "docs/media/framework-audio"
SERIES = REPO / "docs/media/series/narration-manifest.json"


def ebur128(path):
    err = subprocess.run(
        [
            ffbin("ffmpeg"),
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    ).stderr
    frames = [
        (float(t), float(m), float(s))
        for t, m, s in re.findall(
            r"t:\s*([\d.]+)\s+TARGET:.*?M:\s*(-?[\d.]+)\s+S:\s*(-?[\d.]+)", err
        )
    ]
    summ = err[err.rfind("Summary:") :]
    i = float(re.search(r"I:\s*(-?[\d.]+) LUFS", summ).group(1))
    lra = float(re.search(r"LRA:\s*(-?[\d.]+) LU", summ).group(1))
    tp = float(re.search(r"True peak:\s*Peak:\s*(-?[\d.]+) dBFS", summ, re.S).group(1))
    return i, lra, tp, frames


def pauses(path, dur):
    err = subprocess.run(
        [
            ffbin("ffmpeg"),
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "silencedetect=noise=-45dB:d=0.25",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    ).stderr
    s = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", err)]
    e = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    inner = [
        (a, b) for a, b in zip(s, e, strict=False) if a > 0.05 and b < dur - 0.05
    ]  # exclude lead/tail
    lens = [b - a for a, b in inner]
    edge = sum(b - max(a, 0) for a, b in zip(s, e, strict=False)) - sum(lens)
    return lens, edge


def duration(path):
    return float(
        subprocess.run(
            [
                ffbin("ffprobe"),
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, max(0, round(q * (len(v) - 1))))] if v else None


def main():
    ledger = json.loads((OLD / "cost-ledger.json").read_text())
    chars = {
        a["clip"]: a["characters"] for a in ledger["attempts"] if a.get("status") == "completed"
    }
    instr = {
        a["clip"]: a.get("instructions_sha256", "")
        for a in ledger["attempts"]
        if a.get("status") == "completed"
    }
    old_manifest = {c["file"] for c in json.loads((OLD / "manifest.json").read_text())["clips"]}
    series = json.loads(SERIES.read_text())
    reuse = {
        sc["clip"]["file"]: sc["id"]
        for ep in series["episodes"]
        for sc in ep["scenes"]
        if sc["clip"]["status"] == "reuse"
    }
    rows = []
    for f in sorted(OLD.glob("*.mp3")):
        dur = duration(f)
        i, lra, tp, frames = ebur128(f)
        # speech frames: short-term window fully inside the clip and within 20 LU of the integrated level  # noqa: E501
        sp = [s for t, m, s in frames if t >= 3.0 and s > i - 20]
        lens, edge = pauses(f, dur)
        n = chars.get(f.name)
        speech_t = dur - sum(lens) - edge
        rows.append(
            {
                "file": f.name,
                "duration_s": round(dur, 2),
                "I_LUFS": i,
                "LRA_LU": lra,
                "TP_dBTP": tp,
                "S_p10": pct(sp, 0.10),
                "S_p50": pct(sp, 0.50),
                "S_p90": pct(sp, 0.90),
                "S_p90_minus_p10": round(pct(sp, 0.90) - pct(sp, 0.10), 1) if sp else None,
                "pauses": len(lens),
                "pause_total_s": round(sum(lens), 2),
                "pause_median_s": round(st.median(lens), 2) if lens else None,
                "pause_max_s": round(max(lens), 2) if lens else None,
                "chars": n,
                "chars_per_s": round(n / dur, 2) if n else None,
                "chars_per_speech_s": round(n / speech_t, 2) if n and speech_t > 0 else None,
                "instructions_sha256": instr.get(f.name, "")[:12],
                "in_old_movie": f.name in old_manifest,
                "series_reuse_scene": reuse.get(f.name),
                "short_clip": dur < 10.0,
            }
        )
    out = project_dir("proofs_root", "series-audio-analysis")
    (out / "clip-loudness.json").write_text(json.dumps(rows, indent=1) + "\n")

    def spread(sel, key):
        v = [r[key] for r in sel if r[key] is not None]
        return (min(v), max(v), round(max(v) - min(v), 2), round(st.median(v), 2)) if v else None

    groups = {
        "all clips": rows,
        "old single movie (13)": [r for r in rows if r["in_old_movie"]],
        "planned series reuse (6)": [r for r in rows if r["series_reuse_scene"]],
        "clips >= 10 s": [r for r in rows if not r["short_clip"]],
    }
    md = [
        "# Existing Sage clip measurements",
        "",
        "Measured with ffmpeg ebur128 (BS.1770, true peak) and silencedetect (-45 dBFS, >= 0.25 s).",  # noqa: E501
        "All clips were synthesized with the old instruction (sha256 1c349290...).",
        "",
        "| group | n | I LUFS min / max / spread / median | true peak dBTP max | LRA LU min / max | "  # noqa: E501
        "short-term S p90-p10 median | chars/s median |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, sel in groups.items():
        Iv, TP, L = spread(sel, "I_LUFS"), spread(sel, "TP_dBTP"), spread(sel, "LRA_LU")
        sv, cr = spread(sel, "S_p90_minus_p10"), spread(sel, "chars_per_s")
        md.append(
            f"| {name} | {len(sel)} | {Iv[0]} / {Iv[1]} / {Iv[2]} / {Iv[3]} | {TP[1]} | {L[0]} / {L[1]} | "  # noqa: E501
            f"{sv[3] if sv else '-'} | {cr[3] if cr else '-'} |"
        )
    md += [
        "",
        "## Per clip (old-movie and reuse clips first)",
        "",
        "| file | scene (reuse) | dur s | I LUFS | TP dBTP | LRA LU | S p10/p50/p90 | pauses (n, median, max s) | chars/s |",  # noqa: E501
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(
        rows, key=lambda r: (not r["series_reuse_scene"], not r["in_old_movie"], r["file"])
    ):
        md.append(
            f"| {r['file'][:10]}… | {r['series_reuse_scene'] or ('old movie' if r['in_old_movie'] else '')} | "  # noqa: E501
            f"{r['duration_s']} | {r['I_LUFS']} | {r['TP_dBTP']} | {r['LRA_LU']} | "
            f"{r['S_p10']}/{r['S_p50']}/{r['S_p90']} | {r['pauses']}, {r['pause_median_s']}, {r['pause_max_s']} | "  # noqa: E501
            f"{r['chars_per_s']} |"
        )
    (out / "clip-loudness.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12]))
    print("wrote", out / "clip-loudness.json", out / "clip-loudness.md")


if __name__ == "__main__":
    main()
