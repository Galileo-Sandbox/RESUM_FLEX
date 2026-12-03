"""How much true-peak limiting would each loudness target need? (numpy/scipy on decoded PCM)

For each clip >= 10 s: apply the static gain that brings its integrated loudness to the target,
estimate true peak with 4x polyphase oversampling, and count 10 ms blocks whose peak exceeds the
ceiling (-1.5 dBTP), plus the largest required reduction. Writes limit-need.json next to the
clip measurements (proofs_root/series-audio-analysis/)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from storage import project_dir  # noqa: E402
from timeline import ffbin  # noqa: E402

OLD = HERE.parents[1] / "docs/media/framework-audio"
CEIL = -1.5
TARGETS = (-16.0, -18.0, -20.0, -23.0)


def pcm(path):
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
            "24000",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def main():
    out = project_dir("proofs_root", "series-audio-analysis")
    rows = json.loads((out / "clip-loudness.json").read_text())
    res = []
    for r in rows:
        if r["duration_s"] < 10:
            continue
        x = resample_poly(pcm(OLD / r["file"]), 4, 1)
        blk = 960 * 4 // 10 * 1  # 10 ms at 96 kHz
        n = len(x) // blk
        peaks = np.abs(x[: n * blk]).reshape(n, blk).max(1)
        pk_db = 20 * np.log10(np.maximum(peaks, 1e-12))
        speech = pk_db > pk_db.max() - 40
        rec = {
            "file": r["file"][:12],
            "scene": r["series_reuse_scene"],
            "I": r["I_LUFS"],
            "true_peak_est": round(float(pk_db.max()), 2),
        }
        for t in TARGETS:
            g = t - r["I_LUFS"]
            over = pk_db + g - CEIL
            rec[str(t)] = {
                "gain_dB": round(g, 1),
                "pct_speech_blocks_limited": round(
                    100 * float((over > 0).sum()) / max(1, int(speech.sum())), 2
                ),
                "max_reduction_dB": round(float(max(0.0, over.max())), 1),
            }
        res.append(rec)
    (out / "limit-need.json").write_text(json.dumps(res, indent=1) + "\n")
    for t in TARGETS:
        p = [r[str(t)]["pct_speech_blocks_limited"] for r in res]
        m = [r[str(t)]["max_reduction_dB"] for r in res]
        print(
            f"target {t:+.0f} LUFS: limited speech blocks median {np.median(p):.2f}% max {max(p):.2f}%; "  # noqa: E501
            f"max reduction median {np.median(m):.1f} dB, worst {max(m):.1f} dB"
        )
    print("wrote", out / "limit-need.json")


def calm():
    """Same measurement on the adopted calm series clips (media_root/series-audio, listed in
    docs/media/series/clip-cache-manifest.json): the audio plan's -20 LUFS fallback rule
    (more than 1% of speech blocks limited, or more than 6 dB anywhere, at -18 LUFS).
    Writes limit-need-calm.json."""
    man = json.loads((HERE.parents[1] / "docs/media/series/clip-cache-manifest.json").read_text())
    cache = project_dir("media_root", "series-audio")
    res = []
    for r in man["clips"]:
        if not r["present"] or r["duration_s"] < 10:
            continue
        x = resample_poly(pcm(cache / f"{r['request_sha256']}.mp3"), 4, 1)
        blk = 384  # 10 ms at 96 kHz
        n = len(x) // blk
        pk = 20 * np.log10(np.maximum(np.abs(x[: n * blk]).reshape(n, blk).max(1), 1e-12))
        speech = pk > pk.max() - 40
        rec = {"scene": r["scene"], "request_sha256": r["request_sha256"], "I": r["I_LUFS"]}
        for t in (-18.0, -20.0):
            over = pk + t - r["I_LUFS"] - CEIL
            rec[str(t)] = {
                "pct_speech_blocks_limited": round(
                    100 * float((over > 0).sum()) / max(1, int(speech.sum())), 2
                ),
                "max_reduction_dB": round(float(max(0.0, over.max())), 1),
            }
        res.append(rec)
    summary = {}
    for t in ("-18.0", "-20.0"):
        p = [r[t]["pct_speech_blocks_limited"] for r in res]
        m = [r[t]["max_reduction_dB"] for r in res]
        summary[t] = {
            "clips": len(res),
            "pct_median": float(np.median(p)),
            "pct_worst": max(p),
            "reduction_median_dB": float(np.median(m)),
            "reduction_worst_dB": max(m),
            "fallback_rule_triggered": max(p) > 1.0 or max(m) > 6.0,
        }
        print(t, summary[t])
    out = project_dir("proofs_root", "series-audio-analysis") / "limit-need-calm.json"
    out.write_text(json.dumps({"summary": summary, "clips": res}, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    calm() if sys.argv[1:] == ["calm"] else main()
