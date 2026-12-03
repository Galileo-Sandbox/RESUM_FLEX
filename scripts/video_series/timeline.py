"""Episode timelines from the narration manifest and actual audio.

Final exports use the verified word alignment (below). For a scene whose whole clip exists, the
clip's measured duration sets the scene length. LEGACY / previews only: without alignment, beat
starts are placed on measured pauses in that audio (ffmpeg silencedetect), choosing the pause
sequence closest to the beats' text proportions; that heuristic is not evidence of speech timing.
For a pending clip the length is an ESTIMATE (characters / CPS) and the scene is flagged
`pending`; such timelines may only produce clearly labelled previews.
Audio is never trimmed or cut inside a clip.

Speech-aligned timing (final exports): `episode(n, aligned=True)` replaces the pause heuristic with
caption-card and beat times from the verified forced word alignment of the ORIGINAL clip audio
(caption_alignment.load_scene_alignment). All times returned here are in source seconds
(original clip time plus the scene lead); episode.py divides every time by the playback tempo
(e.g. 1.1) together with the time-stretched audio.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
MANIFEST = REPO / "docs/media/series/narration-manifest.json"
OLD_CACHE = REPO / "docs/media/framework-audio"
LEAD, TAIL = 0.7, 1.0  # silence before / after each scene's clip (seconds)
COVER_LEAD = 1.6  # covers: let the title settle before the voice starts
EST_CPS = 13.5  # pending-clip estimate (reused clips measure 13.1-13.9 chars/s)
CAP_SIZE, CAP_WIDTH = 40, 1480


def ffbin(name):
    return (
        shutil.which(name)
        or sorted(
            glob.glob(
                os.path.expanduser(f"~/.cache/rattler/cache/cached-envs-v0/ffmpeg-*/bin/{name}")
            )
        )[-1]
    )


def clip_path(clip):
    from storage import project_dir

    if clip["status"] == "reuse":
        return OLD_CACHE / clip["file"]
    p = project_dir("media_root", "series-audio") / clip["file"]
    return p if p.is_file() else None


@cache
def measure_audio(path: str):
    dur = float(
        subprocess.run(
            [
                ffbin("ffprobe"),
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    err = subprocess.run(
        [
            ffbin("ffmpeg"),
            "-hide_banner",
            "-i",
            path,
            "-af",
            "silencedetect=noise=-35dB:d=0.16",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    ).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    pauses = [(s, e) for s, e in zip(starts, ends, strict=False) if s > 0.05 and e < dur - 0.05]
    return dur, pauses


def place_beats(texts, dur, pauses):
    """Start time of each beat inside the clip: pick len-1 increasing pauses (ends) closest to the
    expected text-proportional boundaries (dynamic programming). Falls back to proportions."""
    n = len(texts)
    lens = [len(t) + 1 for t in texts]
    tot = sum(lens)
    expect = [dur * sum(lens[:k]) / tot for k in range(1, n)]
    cand = [e - 0.08 for _, e in pauses]  # speech resumes at the end of a pause
    if len(cand) < n - 1:
        return [0.0] + expect, False
    INF = float("inf")
    m = len(cand)
    # dp[k][j]: best cost placing boundary k on candidate j
    dp = [[INF] * m for _ in range(n - 1)]
    back = [[-1] * m for _ in range(n - 1)]
    for j in range(m):
        dp[0][j] = (cand[j] - expect[0]) ** 2
    for k in range(1, n - 1):
        best, bj = INF, -1
        for j in range(m):
            if j - 1 >= 0 and dp[k - 1][j - 1] < best:
                best, bj = dp[k - 1][j - 1], j - 1
            if best < INF:
                dp[k][j] = best + (cand[j] - expect[k]) ** 2
                back[k][j] = bj
    j = min(range(m), key=lambda q: dp[n - 2][q])
    picks = []
    for k in range(n - 2, -1, -1):
        picks.append(cand[j])
        j = back[k][j]
    return [0.0] + picks[::-1], True


@cache
def _font():
    from PIL import ImageFont

    return ImageFont.truetype("/usr/share/fonts/truetype/ubuntu/Ubuntu-M.ttf", CAP_SIZE)


def wrap(text, width=CAP_WIDTH):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if _font().getlength(t) <= width:
            cur = t
        else:
            out.append(cur)
            cur = w
    out.append(cur)
    return out


def caption_cards(text):
    """Split a beat caption into cards of at most two lines, at clause boundaries when possible."""
    if len(wrap(text)) <= 2:
        return [text]
    mid = len(text) / 2
    cuts = [m.end() for m in re.finditer(r"[,;:.?!]\s", text)] or [
        m.end() for m in re.finditer(r"\s", text)
    ]
    cut = min(cuts, key=lambda c: abs(c - mid))
    return caption_cards(text[:cut].strip()) + caption_cards(text[cut:].strip())


def _aligned(sc, path):
    """Speech-aligned (beat starts, cards) in source clip seconds: a thin adapter over
    caption_alignment.load_scene_alignment, which owns all alignment validation (audio and
    manifest hashes, review status, transcript and word coverage) and fails closed. The producer
    adds only its rendering constraints: one start per manifest beat and at most two caption lines.
    """
    import caption_alignment as CA

    try:
        a = CA.load_scene_alignment(sc["id"], Path(path), MANIFEST)
    except (KeyError, ValueError) as e:
        raise SystemExit(f"alignment: {sc['id']}: {e}") from e
    beats = [float(b["start"]) for b in a["beats"]]
    cards = [(float(c["start"]), float(c["end"]), c["text"]) for c in a["captions"]]
    if len(beats) != len(sc["beats"]):
        raise SystemExit(f"alignment: {sc['id']}: {len(beats)} beat starts for {len(sc['beats'])}")
    for *_, c in cards:
        if len(wrap(c)) > 2:
            raise SystemExit(f"alignment: {sc['id']}: card needs more than two lines: {c!r}")
    return beats, cards


def episode(n, aligned=False):
    """aligned: use verified speech alignment for every scene and refuse any scene without it
    (final exports). Otherwise beats and cards come from the pause heuristic (previews only)."""
    man = json.loads(MANIFEST.read_text())
    ep = next(e for e in man["episodes"] if e["n"] == n)
    t = 0.0
    scenes = []
    for sc in ep["scenes"]:
        clip = sc["clip"]
        path = clip_path(clip)
        lead = COVER_LEAD if sc["id"].endswith("-cover") else LEAD
        texts = [b["caption"] for b in sc["beats"]]
        timing = None
        if path is not None:
            dur, pauses = measure_audio(str(path))
            if aligned:
                timing = _aligned(sc, path)
            if timing is None:
                starts, measured = place_beats(texts, dur, pauses)
            pending = False
        else:
            if aligned:
                raise SystemExit(f"scene {sc['id']}: clip missing; final export refused")
            dur = clip["characters"] / EST_CPS
            starts, measured, pending = place_beats(texts, dur, [])[0], False, True
        caps = []
        if timing is not None:
            starts, cards = timing
            measured = "word_alignment"
            caps = [[round(lead + c0, 4), round(lead + c1, 4), c] for c0, c1, c in cards]
        else:
            ends = starts[1:] + [dur]
            for txt, b0, b1 in zip(texts, starts, ends, strict=False):
                cards = caption_cards(txt)
                w = sum(len(c) for c in cards)
                c0 = b0
                for c in cards:
                    c1 = c0 + (b1 - b0) * len(c) / w
                    caps.append([round(lead + c0, 3), round(lead + c1, 3), c])
                    c0 = c1
        length = lead + dur + TAIL
        scenes.append(
            {
                "id": sc["id"],
                "title": sc["title"],
                "start": round(t, 3),
                "length": round(length, 3),
                "lead": lead,
                "clip_s": round(dur, 3),
                "audio": str(path) if path else None,
                "pending": pending,
                "beat_times_measured": measured,
                "beats": [round(lead + s, 3) for s in starts],
                "captions": caps,
            }
        )
        t += length
    return {
        "n": n,
        "title": ep["title"],
        "subtitle": ep["subtitle"],
        "scenes": scenes,
        "length": round(t, 3),
    }


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(HERE))
    e = episode(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    for s in e["scenes"]:
        print(
            f"{s['id']:16s} start {s['start']:7.2f}  len {s['length']:6.2f}  "
            f"{'PENDING(est)' if s['pending'] else 'audio'}  measured={s['beat_times_measured']}  "
            f"beats={len(s['beats'])} cards={len(s['captions'])}"
        )
    print("episode length", e["length"])
