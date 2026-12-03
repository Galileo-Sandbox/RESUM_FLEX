"""One command to rebuild every proof: python src/render_all.py [--only stills|motion]

Outputs go to proofs_root/visual-redesign (the workspace `out/` link points there); motion
frames and Chromium profiles go to cache_root/visual-redesign. Roots come from the ignored
machine-local RESUM_FLEX storage.local.toml (see storage.py); nothing is written to HOME.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from storage import project_dir  # noqa: E402


def tool(name, patterns):
    found = shutil.which(name)
    if found:
        return found
    for pat in patterns:
        hits = sorted(glob.glob(os.path.expanduser(pat)))
        if hits:
            return hits[-1]
    sys.exit(f"{name} not found (looked on PATH and {patterns})")


NODE = tool("node", ["~/.nvm/versions/node/*/bin/node"])
FFMPEG = tool("ffmpeg", ["~/.cache/rattler/cache/cached-envs-v0/ffmpeg-*/bin/ffmpeg"])
PY = sys.executable


def run(*cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


ap = argparse.ArgumentParser()
ap.add_argument("--only", choices=["stills", "motion"])
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--seconds", type=float, default=10.0)
args = ap.parse_args()
proofs, cache = project_dir("proofs_root"), project_dir("cache_root")

for stem in ("cover", "capabilities", "interaction"):
    run(PY, here / f"{stem}.py")
if args.only != "motion":
    for stem in ("cover", "capabilities", "interaction"):
        run(NODE, here / "capture.mjs", here / f"{stem}.html", proofs, "still", 99, f"{stem}.png")
if args.only != "stills":
    run(PY, here / "motion.py")
    frames = cache / "motion-frames"
    shutil.rmtree(frames, ignore_errors=True)
    run(
        NODE,
        here / "capture.mjs",
        here / "motion.html",
        frames,
        "frames",
        0,
        args.seconds,
        args.fps,
    )
    run(
        FFMPEG,
        "-v",
        "error",
        "-y",
        "-framerate",
        args.fps,
        "-i",
        frames / "f%04d.png",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        proofs / "motion-proof.mp4",
    )
    print("wrote", proofs / "motion-proof.mp4")
