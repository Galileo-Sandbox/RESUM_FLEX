"""Compare a decoded MP4 subtitle-band sample from every card with its captured source.

All image bytes are read into memory. No images or video are generated or saved.
This supplements the exhaustive capture-plan audit with actual encoded-pixel evidence.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from caption_alignment import file_sha256
from PIL import Image


def compare_band(actual, expected, wrong=None):
    delta = actual.astype(np.float32) - expected.astype(np.float32)
    mse = float(np.mean(delta**2))
    psnr = 99.0 if mse == 0 else 10 * math.log10(255**2 / mse)
    result = {"mse": mse, "psnr_dB": psnr, "correct_band_visible": psnr >= 30.0}
    if wrong is not None:
        wrong_mse = float(np.mean((actual.astype(np.float32) - wrong.astype(np.float32)) ** 2))
        ratio = mse / max(wrong_mse, 1e-9)
        result.update(wrong_card_mse=wrong_mse, correct_to_wrong_mse_ratio=ratio)
        result["correct_band_visible"] &= ratio < 0.3
    return result


def verify_episode(n, root, media_root, cache_root, ffmpeg):
    rec = json.loads((root / f"docs/media/series/episode-{n}.render.json").read_text())
    video = media_root / "series" / Path(rec["file"]).name
    if rec.get("tempo") != 1.1 or file_sha256(video) != rec["sha256"]:
        raise ValueError("Expected a bound final 1.1x video")
    samples, offset = [], 0
    for scene in rec["scenes"]:
        sid = scene["id"]
        hp = root / f"scripts/video_series/build/e{n}/{sid}.html"
        if file_sha256(hp) != scene["html_sha256"]:
            raise ValueError("Rendered HTML has changed")
        caps = json.loads(re.search(r"const CAPS = (.*?); const CAM", hp.read_text()).group(1))
        folder = cache_root / "series-frames" / f"{sid}-{scene['html_sha256'][:12]}"
        plan = json.loads((folder / "plan.json").read_text())
        indices = [int(round(t * 30)) for t, _ in plan]
        local = []
        for i, (a, b, text) in enumerate(caps):
            frame = int((a + b) * 15)
            held = bisect.bisect_right(indices, frame) - 1
            local.append(
                {
                    "scene": sid,
                    "card": i,
                    "text": text,
                    "global_frame": offset + frame,
                    "path": folder / plan[held][1],
                }
            )
        for i, item in enumerate(local):
            other = local[i - 1] if i else (local[1] if len(local) > 1 else None)
            item["wrong_path"] = other["path"] if other else None
        samples.extend(local)
        offset += scene["output_frames"]
    selector = "+".join(f"eq(n,{s['global_frame']})" for s in samples)
    command = [
        ffmpeg,
        "-xerror",
        "-v",
        "error",
        "-i",
        str(video),
        "-vf",
        f"select='{selector}',crop=1920:150:0:930,format=gray",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    if len(raw) != len(samples) * 1920 * 150:
        raise ValueError("Decoder did not return every requested subtitle sample")
    arrays = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 150, 1920)
    results = []
    for sample, actual in zip(samples, arrays, strict=True):
        with Image.open(sample["path"]) as im:
            expected = np.asarray(im.convert("L").crop((0, 930, 1920, 1080)))
        wrong = None
        if sample["wrong_path"]:
            with Image.open(sample["wrong_path"]) as im:
                wrong = np.asarray(im.convert("L").crop((0, 930, 1920, 1080)))
        result = compare_band(actual, expected, wrong)
        results.append(
            {k: v for k, v in sample.items() if k not in ("path", "wrong_path")} | result
        )
    return {
        "episode": n,
        "media_sha256": rec["sha256"],
        "passed": all(r["correct_band_visible"] for r in results),
        "scope": "One decoded subtitle-band frame per caption card, not OCR of every frame",
        "cards": results,
    }


def main():
    import timeline as tl
    from storage import roots

    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", action="append", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = roots()
    rows = [
        verify_episode(
            n, root, Path(config["media_root"]), Path(config["cache_root"]), tl.ffbin("ffmpeg")
        )
        for n in args.episode or [1, 2, 3, 4]
    ]
    args.output.write_text(json.dumps({"episodes": rows}, indent=1) + "\n")
    passed = all(r["passed"] for r in rows)
    print("PASS" if passed else "FAIL", sum(len(r["cards"]) for r in rows), "decoded caption cards")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
