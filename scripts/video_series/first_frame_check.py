#!/usr/bin/env python3
"""Verify the first-frame fix: each renamed episode MP4 against its historical episode-N.mp4.

For every episode (1-4) it records in docs/media/series/first-frame-fix.json:
  * both files' sha256; streams, codecs, duration and chapter titles/starts (must be equal);
  * the AAC stream: packet-level hash (stream copy) and decoded-PCM hash, old vs new (equal);
  * scene records: every scene except the opening cover must keep its html sha256 and frame count
    (identical captured frames); the cover keeps its frame count (same timing);
  * decoded frames 0, 0.1, 0.5, 1 and 2 s of the new file and frame 0 of the old one, saved under
    proofs_root/series-first-frame/{before,after}/ with sha256 and a pixel standard deviation;
  * PSNR of the new against the old video after the cover scene (re-encoded with the same settings).
No media is written; the MP4s are only read.

usage: python scripts/video_series/first_frame_check.py
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SERIES = HERE.parents[1] / "docs/media/series"
sys.path.insert(0, str(HERE))
import timeline as TL  # noqa: E402
from naming import episode_filename  # noqa: E402
from storage import project_dir  # noqa: E402

FF, FP = TL.ffbin("ffmpeg"), TL.ffbin("ffprobe")
EARLY = (0.1, 0.5, 1.0, 2.0)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(*a) -> str:
    return subprocess.run([*map(str, a)], capture_output=True, text=True, check=True).stdout


def probe(p: Path) -> dict:
    info = json.loads(
        run(
            FP,
            "-v",
            "error",
            "-show_entries",
            "stream=index,codec_type,codec_name,profile,width,height,sample_rate,channels,"
            "bit_rate,nb_frames,duration:format=duration",
            "-show_chapters",
            "-of",
            "json",
            p,
        )
    )
    return {
        "streams": [
            {
                k: s.get(k)
                for k in (
                    "codec_type",
                    "codec_name",
                    "profile",
                    "width",
                    "height",
                    "sample_rate",
                    "channels",
                    "nb_frames",
                    "duration",
                )
            }
            for s in info["streams"]
        ],
        "duration_s": float(info["format"]["duration"]),
        "chapters": [
            [c["tags"].get("title"), round(float(c["start_time"]), 3)] for c in info["chapters"]
        ],
    }


def audio_hashes(p: Path) -> dict:
    packets = run(
        FF,
        "-v",
        "error",
        "-i",
        p,
        "-map",
        "0:a",
        "-c",
        "copy",
        "-f",
        "streamhash",
        "-hash",
        "sha256",
        "-",
    ).strip()
    pcm = run(
        FF, "-v", "error", "-i", p, "-map", "0:a", "-f", "hash", "-hash", "sha256", "-"
    ).strip()
    return {"aac_packets": packets.split("=", 1)[-1], "decoded_pcm": pcm.split("=", 1)[-1]}


def frame(p: Path, t: float, out: Path) -> dict:
    args = (
        [FF, "-v", "error", "-y"] + (["-ss", f"{t:.3f}"] if t else []) + ["-i", p, "-frames:v", "1"]
    )
    subprocess.run([*map(str, args), str(out)], check=True)
    raw = subprocess.run(
        [FF, "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True,
        check=True,
    ).stdout
    g = np.frombuffer(raw, np.uint8).astype(float)
    return {
        "t_s": t,
        "png": f"proofs_root/series-first-frame/{out.parent.name}/{out.name}",
        "png_sha256": sha(out),
        "gray_std": round(float(g.std()), 2),
    }


def psnr_after(new: Path, old: Path, start: float) -> float:
    err = subprocess.run(
        [
            FF,
            "-v",
            "info",
            "-i",
            str(new),
            "-i",
            str(old),
            "-lavfi",
            f"[0:v]trim=start={start},setpts=PTS-STARTPTS[a];"
            f"[1:v]trim=start={start},setpts=PTS-STARTPTS[b];[a][b]psnr",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    m = re.findall(r"average:([\d.inf]+)", err)
    return float(m[-1]) if m and m[-1] != "inf" else float("inf")


def psnr_json(v: float):
    """JSON has no infinity: pixel-identical video is recorded as the string "inf"."""
    return "inf" if v == float("inf") else round(v, 2)


def main():
    media = project_dir("media_root", "series")
    before = project_dir("proofs_root", "series-first-frame/before")
    after = project_dir("proofs_root", "series-first-frame/after")
    rows = []
    for n in (1, 2, 3, 4):
        old_p, new_p = media / f"episode-{n}.mp4", media / episode_filename(n)
        old_rec = json.loads(
            (SERIES / "history" / "before-titled-covers" / f"episode-{n}.render.json").read_text()
        )
        new_rec = json.loads((SERIES / f"episode-{n}.render.json").read_text())
        po, pn = probe(old_p), probe(new_p)
        ao, an = audio_hashes(old_p), audio_hashes(new_p)
        so = {s["id"]: s for s in old_rec["scenes"]}
        cover_id = new_rec["scenes"][0]["id"]
        scenes = [
            {
                "id": s["id"],
                "output_frames_equal": s["output_frames"] == so[s["id"]]["output_frames"],
                "html_equal": s["html_sha256"] == so[s["id"]]["html_sha256"],
            }
            for s in new_rec["scenes"]
        ]
        cover_len = new_rec["scenes"][0]["output_frames"] / 30
        row = {
            "episode": n,
            "historical": {
                "file": f"media_root/series/{old_p.name}",
                "sha256": sha(old_p),
                "render_receipt": f"docs/media/series/history/before-titled-covers/episode-{n}.render.json",  # noqa: E501
            },
            "new": {
                "file": f"media_root/series/{new_p.name}",
                "sha256": sha(new_p),
                "render_receipt": f"docs/media/series/episode-{n}.render.json",
            },
            "new_sha256_matches_render_receipt": sha(new_p) == new_rec["sha256"],
            "historical_sha256_matches_archived_receipt": sha(old_p) == old_rec["sha256"],
            "duration_s": {"historical": po["duration_s"], "new": pn["duration_s"]},
            "streams_equal": [(s["codec_type"], s["codec_name"]) for s in po["streams"]]
            == [(s["codec_type"], s["codec_name"]) for s in pn["streams"]],
            "streams_new": pn["streams"],
            "chapters_equal": po["chapters"] == pn["chapters"],
            "audio": {
                "historical": ao,
                "new": an,
                "aac_packets_identical": ao["aac_packets"] == an["aac_packets"],
                "decoded_pcm_identical": ao["decoded_pcm"] == an["decoded_pcm"],
            },
            "cover_scene": cover_id,
            "scenes": scenes,
            "non_cover_scenes_identical_html_and_frames": all(
                s["html_equal"] and s["output_frames_equal"] for s in scenes if s["id"] != cover_id
            ),
            "non_cover_scenes_same_frame_counts": all(
                s["output_frames_equal"] for s in scenes if s["id"] != cover_id
            ),
            "html_note": (
                "a scene html may differ from the historical one only because it embeds the "
                "absolute path of the checkout's build images (<image href>); the decoded video "
                "after the cover is then compared directly (psnr_after_cover_dB, inf = identical)"
            ),
            "cover_frames_equal": scenes[0]["output_frames_equal"],
            "frame0_before": frame(old_p, 0, before / f"e{n}-frame0.png"),
            "frames_after": [
                frame(new_p, t, after / (f"e{n}-frame0.png" if t == 0 else f"e{n}-t{t:g}.png"))
                for t in (0.0, *EARLY)
            ],
            "psnr_after_cover_dB": psnr_json(psnr_after(new_p, old_p, cover_len)),
            "psnr_after_cover_from_s": round(cover_len, 3),
        }
        row["pass"] = (
            row["new_sha256_matches_render_receipt"]
            and row["historical_sha256_matches_archived_receipt"]
            and abs(po["duration_s"] - pn["duration_s"]) < 0.001
            and row["streams_equal"]
            and row["chapters_equal"]
            and row["audio"]["aac_packets_identical"]
            and row["audio"]["decoded_pcm_identical"]
            and row["non_cover_scenes_same_frame_counts"]
            and row["cover_frames_equal"]
            and (
                row["non_cover_scenes_identical_html_and_frames"]
                or row["psnr_after_cover_dB"] == "inf"
            )
            and (row["psnr_after_cover_dB"] == "inf" or row["psnr_after_cover_dB"] >= 40)
        )
        rows.append(row)
        print(
            n,
            json.dumps(
                {k: row[k] for k in ("pass", "psnr_after_cover_dB", "chapters_equal")}
                | {
                    "audio": row["audio"]["aac_packets_identical"],
                    "frame0_std": [
                        row["frame0_before"]["gray_std"],
                        row["frames_after"][0]["gray_std"],
                    ],
                }
            ),
        )
    src = {f.name: sha(f) for f in sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.mjs"))}
    out = {
        "fix": "opening cover complete from the first decoded frame; descriptive episode filenames",
        "cause": "every element of each opening cover was wrapped in an entrance reveal starting at 0.1-3.05 s, "  # noqa: E501
        "so decoded frame 0 showed only the background",
        "change": "episode.opening_cover() removes the entrance reveals of the first (cover) scene only; layout, "  # noqa: E501
        "text, timing and later scenes are unchanged. The video is re-encoded with the same settings "  # noqa: E501
        "(libx264 crf 18, 30 fps, yuv420p); the AAC stream is copied unchanged from the historical "
        "episode-N.mp4 (--audio-from).",
        "historical_files_kept": "media_root/series/episode-N.mp4 and their receipts "
        "(docs/media/series/history/before-titled-covers/)",
        "audio_copy_proof": "each episode-N.audio.json / render.json carries audio_copy (from "
        "audio_copy.validate_source + verify_copy; for these four files run as post-render "
        "validation, see audio_copy.stage)",
        "review_status": "new exports; not covered by the earlier independent audio, cross-surface or "  # noqa: E501
        "browser-playback reviews, which concern the historical files",
        "producer": "Claude Opus 5.5 (claude-opus-5-5), session 96fce23f-1de9-44f5-ade9-c40cfeb1428a",  # noqa: E501
        "verifying_source_sha256": src,
        "all_pass": all(r["pass"] for r in rows),
        "episodes": rows,
    }
    (SERIES / "first-frame-fix.json").write_text(json.dumps(out, indent=1) + "\n")
    print("all_pass", out["all_pass"])
    sys.exit(0 if out["all_pass"] else 1)


if __name__ == "__main__":
    main()
