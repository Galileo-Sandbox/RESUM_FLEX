#!/usr/bin/env python3
"""Burned-in caption coverage of a final episode MP4, measured on the encoded frames.

For every caption card of the episode (the aligned, tempo-mapped cards the export rendered):
  * the card's first, middle and last frame are decoded from the MP4 (global frame index =
    the scene's final_start_frame + the card's local frame, from episode.caption_frames);
  * the caption band (bottom 180 px) of each decoded frame must match the band of the browser
    frame captured for that instant (the PNG that carried exactly this card) within
    BAND_TOL grey levels, i.e. the encoded video shows this card at that time;
  * the band must contain the dark caption box, and the first frame's band must differ from the
    frame before it (the caption actually changes at the card start).
Writes docs/media/series/caption-coverage-eN.json and saves the frames of the audited
previously-missing cues to proofs_root/series-caption-coverage/eN/. Reads media only.

usage: python scripts/video_series/caption_coverage_check.py N
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import episode as E  # noqa: E402
import timeline as TL  # noqa: E402
from storage import project_dir  # noqa: E402

BAND = (900, 1080)  # caption safe-area band (rows)
BAND_TOL = 6.0  # mean absolute grey difference allowed between encoded and captured band
AUDITED = {("e1-cover", 1), ("e1-mfgp", 9), ("e1-ivr", 13), ("e3-cover", 1)}


def gray_band(raw: bytes) -> np.ndarray:
    a = np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3).astype(float)
    return a[BAND[0] : BAND[1]].mean(axis=2)


def decode_frames(mp4: Path, idx: list[int], chunk: int = 60) -> dict[int, bytes]:
    """Decode the given frame indices (rgb24), in chunks: ffmpeg cannot parse very long select
    expressions. Returns {index: raw rgb24 frame}."""
    want, out, size = sorted(set(idx)), {}, 1920 * 1080 * 3
    for c0 in range(0, len(want), chunk):
        part = want[c0 : c0 + chunk]
        sel = "+".join(f"eq(n\\,{i})" for i in part)
        raw = subprocess.run(
            [
                TL.ffbin("ffmpeg"),
                "-v",
                "error",
                "-i",
                str(mp4),
                "-vf",
                f"select={sel}",
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            capture_output=True,
            check=True,
        ).stdout
        if len(raw) != len(part) * size:
            raise SystemExit("decoder did not return every requested frame")
        out.update({i: raw[k * size : (k + 1) * size] for k, i in enumerate(part)})
    return out


def png_band(path: Path) -> np.ndarray:
    raw = subprocess.run(
        [
            TL.ffbin("ffmpeg"),
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return gray_band(raw)


def main():
    n = int(sys.argv[1])
    rec = json.loads((E.SERIES_DOCS / f"episode-{n}.render.json").read_text())
    mp4 = project_dir("media_root", "series") / Path(rec["file"]).name
    tempo = rec["tempo"]
    ep = TL.episode(n, aligned=True)
    F, G = E.global_frames([s["length"] for s in ep["scenes"]], tempo)
    frames_root = project_dir("cache_root", "series-frames")
    proofs = project_dir("proofs_root", f"series-caption-coverage/e{n}")
    cards, want = [], []
    for k, (sc, srec) in enumerate(zip(ep["scenes"], rec["scenes"], strict=True)):
        assert srec["id"] == sc["id"] and srec["final_start_frame"] == G[k]
        _, _, f = E.retime("", None, sc, tempo, F[k], G[k], G[k + 1])
        nf = G[k + 1] - G[k]
        _, spans = E.caption_frames(f["captions"], nf)
        fdir = frames_root / f"{sc['id']}-{srec['html_sha256'][:12]}"
        kept = sorted(int(p.stem[1:]) for p in fdir.glob("f*.png"))
        for c, ((a, b, text), (ia, ib)) in enumerate(zip(f["captions"], spans, strict=True)):
            local = [ia, (ia + ib - 1) // 2, ib - 1]
            held = [max(i for i in kept if i <= j) for j in local]  # PNG shown at that frame
            glob = [G[k] + j for j in local]
            cards.append(
                {
                    "scene": sc["id"],
                    "card": c,
                    "text": text,
                    "start_s": round(G[k] / 30 + a, 4),
                    "end_s": round(G[k] / 30 + b, 4),
                    "frames": glob,
                    "pngs": [str(fdir / f"f{i:05d}.png") for i in held],
                    "before": G[k] + ia - 1,
                }
            )
            want += glob + ([G[k] + ia - 1] if G[k] + ia > 0 else [])
    dec = decode_frames(mp4, want)
    bad = []
    for cd in cards:
        bands = [gray_band(dec[i]) for i in cd["frames"]]
        refs = [png_band(Path(p)) for p in cd["pngs"]]
        diffs = [float(np.abs(x - r).mean()) for x, r in zip(bands, refs, strict=True)]
        box = [float((x < 80).mean()) for x in bands]  # dark caption box share of the band
        change = (
            float(np.abs(bands[0] - gray_band(dec[cd["before"]])).mean())
            if cd["before"] >= 0
            else None
        )
        cd.update(
            band_diff=[round(v, 2) for v in diffs],
            box_share=[round(v, 3) for v in box],
            start_change=None if change is None else round(change, 2),
        )
        cd["visible"] = (
            all(v <= BAND_TOL for v in diffs)
            and all(v > 0.02 for v in box)
            and (change is None or change > 1.0)
        )
        if not cd["visible"]:
            bad.append((cd["scene"], cd["card"]))
        if (cd["scene"], cd["card"]) in AUDITED:
            for tag, i in zip(("start", "mid", "end"), cd["frames"], strict=True):
                out = proofs / f"{cd['scene']}-card{cd['card']}-{tag}.png"
                subprocess.run(
                    [
                        TL.ffbin("ffmpeg"),
                        "-v",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        "1920x1080",
                        "-i",
                        "-",
                        str(out),
                    ],
                    input=dec[i],
                    check=True,
                )
            cd["audited_previously_missing"] = True
        del cd["pngs"]
    res = {
        "episode": n,
        "file": rec["file"],
        "media_sha256": hashlib.sha256(mp4.read_bytes()).hexdigest(),
        "tempo": tempo,
        "cards": len(cards),
        "visible": len(cards) - len(bad),
        "not_visible": bad,
        "band_rows": BAND,
        "band_tolerance_grey": BAND_TOL,
        "method": "decoded MP4 frames at each card's first/middle/last frame vs the captured browser frame "  # noqa: E501
        "for that instant (caption band); dark box present; band changes at the card start",
        "producer": "Claude Opus 5.5 (claude-opus-5-5), session 96fce23f-1de9-44f5-ade9-c40cfeb1428a",  # noqa: E501
        "all_visible": not bad,
        "card_checks": cards,
    }
    (E.SERIES_DOCS / f"caption-coverage-e{n}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(
        json.dumps(
            {k: res[k] for k in ("episode", "cards", "visible", "not_visible", "all_visible")}
        )
    )
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
