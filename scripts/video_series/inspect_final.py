#!/usr/bin/env python3
"""Decode representative frames from a final episode MP4 for visual inspection.

Writes PNGs to proofs_root/series-final/eN/ and prints their paths:
  * cover + agenda (end of the cover scene), first frame, middle, last frame;
  * the moment showing the longest caption card (two lines);
  * one moment late in every scene (after its reveals);
  * extra times given with --at (seconds).
It also lists the file's streams: captions must be burned in, so no subtitle stream may exist.

usage: python scripts/video_series/inspect_final.py N [--at 12.5 80]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import timeline as TL  # noqa: E402
from storage import project_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--at", type=float, nargs="*", default=[])
    args = ap.parse_args()
    rec = json.loads((REPO / f"docs/media/series/episode-{args.n}.render.json").read_text())
    mp4 = project_dir("media_root", "series") / Path(rec["file"]).name
    streams = json.loads(
        subprocess.run(
            [
                TL.ffbin("ffprobe"),
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "json",
                str(mp4),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )["streams"]
    kinds = [s["codec_type"] for s in streams]
    print("streams:", kinds, "| subtitle stream present:", "subtitle" in kinds)
    ep = TL.episode(args.n)
    length = rec["length_s"]
    times = {"first": 0.0, "middle": length / 2, "last": length - 0.6}
    cover = ep["scenes"][0]
    times["cover-agenda"] = cover["start"] + cover["length"] - 1.2
    longest = max(
        (
            (sc["start"] + c[0], c[1], len(c[2]), sc["id"])
            for sc in ep["scenes"]
            for c in sc["captions"]
        ),
        key=lambda v: v[2],
    )
    times["longest-caption"] = (
        longest[0]
        + longest[1]
        + ep["scenes"][[s["id"] for s in ep["scenes"]].index(longest[3])]["start"]
    ) / 2
    for sc in ep["scenes"][1:]:
        times[f"{sc['id']}-late"] = sc["start"] + sc["length"] - 1.5
    for t in args.at:
        times[f"at-{t:g}"] = t
    out = project_dir("proofs_root", "series-final") / f"e{args.n}"
    out.mkdir(parents=True, exist_ok=True)
    for name, t in times.items():
        f = out / f"{name}.png"
        subprocess.run(
            [
                TL.ffbin("ffmpeg"),
                "-v",
                "error",
                "-y",
                "-ss",
                f"{t:.3f}",
                "-i",
                str(mp4),
                "-frames:v",
                "1",
                str(f),
            ],
            check=True,
        )
        print(f"{t:8.2f}s  {f}")


if __name__ == "__main__":
    main()
