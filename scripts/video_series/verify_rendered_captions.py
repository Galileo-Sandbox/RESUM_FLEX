"""Read-only audit of the actual sparse capture plans and assembled speech positions.

Every output frame is checked against the sampled frame held by the concat plan.
Every measured word in the actual accelerated speech must be shown by its caption.
This does not render images and does not claim a human watched the whole episode.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import re
from pathlib import Path

from caption_alignment import file_sha256


def active_card(captions, t):
    return next((i for i, (a, b, _) in enumerate(captions) if a <= t < b), None)


def check_capture_plan(captions, plan, frame_count, fps=30):
    frames = [int(round(t * fps)) for t, _ in plan]
    if not frames or frames[0] != 0 or frames != sorted(set(frames)):
        raise ValueError("Capture plan has missing origin, duplicate or unordered frames")
    for frame in range(frame_count):
        held = frames[bisect.bisect_right(frames, frame) - 1]
        if active_card(captions, held / fps) != active_card(captions, frame / fps):
            raise ValueError(f"Output frame {frame} holds the wrong caption from frame {held}")
    return frames


def audit_episode(n, root, media_root, cache_root):
    docs = root / "docs/media/series"
    render = json.loads((docs / f"episode-{n}.render.json").read_text())
    audio = json.loads((docs / f"episode-{n}.audio.json").read_text())
    alignment = json.loads((docs / "caption-alignment.json").read_text())
    accelerated = json.loads(
        (
            root / "docs/evidence/video-series/caption-alignment/accelerated-word-measurements.json"
        ).read_text()
    )
    if render["preview"] or render.get("tempo") != 1.1:
        raise ValueError("Expected a final 1.1x release with speech-aligned captions")
    video = media_root / "series" / Path(render["file"]).name
    if file_sha256(video) != render["sha256"] or audio["media_sha256"] != render["sha256"]:
        raise ValueError("Video and producer receipts do not match")
    audio_by_scene = {c["scene"]: c for c in audio["clips"]}
    frame_offset, checks = 0, []
    for produced in render["scenes"]:
        sid = produced["id"]
        path = root / "scripts/video_series/build" / f"e{n}" / f"{sid}.html"
        html = path.read_text()
        digest = hashlib.sha256(html.encode()).hexdigest()
        if digest != produced["html_sha256"]:
            raise ValueError(f"{sid}: HTML changed since the video was rendered")
        captions = json.loads(re.search(r"const CAPS = (.*?); const CAM", html).group(1))
        measured = alignment["scenes"][sid]
        if len(captions) != len(measured["captions"]):
            raise ValueError(f"{sid}: missing rendered caption cards")
        folder = cache_root / "series-frames" / f"{sid}-{digest[:12]}"
        plan = json.loads((folder / "plan.json").read_text())
        if len(plan) != produced["captured_frames"]:
            raise ValueError(f"{sid}: capture list differs from the producing receipt")
        for _, filename in plan:
            if not (folder / filename).is_file():
                raise ValueError(f"{sid}: capture source is missing")
        frames = check_capture_plan(captions, plan, produced["output_frames"])
        origin = frame_offset / 30
        if produced.get("final_start_frame", frame_offset) != frame_offset:
            raise ValueError(f"{sid}: cumulative frame offset differs")
        speech_start = audio_by_scene[sid]["start_s"]
        words = accelerated["scenes"][sid]["words"]
        for index, (shown, expected) in enumerate(zip(captions, measured["captions"], strict=True)):
            if " ".join(shown[2].split()) != " ".join(expected["text"].split()):
                raise ValueError(f"{sid}: displayed text differs from acoustic caption card")
            for boundary, name in [(0, "start"), (1, "end")]:
                delta = origin + shown[boundary] - (speech_start + expected[name] / 1.1)
                if abs(delta) > 0.00025:
                    raise ValueError(f"{sid}: caption and actual audio use different origins")
            for word in words[expected["word_start"] : expected["word_end"]]:
                start, end = speech_start + word["start"], speech_start + word["end"]
                if origin + shown[0] > start or origin + shown[1] < end:
                    raise ValueError(f"{sid}: measured spoken word extends beyond its caption")
                first = max(0, math.ceil((start - origin) * 30))
                last = min(produced["output_frames"] - 1, math.floor((end - origin) * 30))
                for frame in range(first, last + 1):
                    held = frames[bisect.bisect_right(frames, frame) - 1]
                    if active_card(captions, held / 30) != index:
                        raise ValueError(f"{sid}: spoken word has no correct displayed caption")
        checks.append(
            {
                "scene": sid,
                "output_frames": produced["output_frames"],
                "captions": len(captions),
                "words": len(words),
                "actual_audio_start_s": speech_start,
                "frame_offset": frame_offset,
                "every_frame_has_expected_caption": True,
                "every_spoken_word_has_correct_caption": True,
            }
        )
        frame_offset += produced["output_frames"]
    return {"episode": n, "media_sha256": render["sha256"], "passed": True, "scenes": checks}


def main():
    from storage import roots

    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = roots()
    report = {
        "scope": "Actual capture-plan replay and assembled-audio acoustic word coverage",
        "episodes": [
            audit_episode(n, root, Path(config["media_root"]), Path(config["cache_root"]))
            for n in args.episode or [1, 2, 3, 4]
        ],
    }
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print("PASS:", len(report["episodes"]), "rendered episodes")


if __name__ == "__main__":
    main()
