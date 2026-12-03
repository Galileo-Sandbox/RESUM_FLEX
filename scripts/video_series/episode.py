#!/usr/bin/env python3
"""Assemble one episode: scenes synced to narration beats, burned-in English captions, actual audio.

usage: python scripts/video_series/episode.py N [--stills]   (N = 1..4)

* Timeline: timeline.py (measured clip durations and pauses; pending clips are estimates).
* Frames: only frames whose content changes are captured (reveal intervals at 30 fps, caption
  switches, scene starts); static holds are repeated by the concat demuxer, not re-screenshotted.
  Frames are cached per scene under cache_root/series-frames/<scene>-<html hash>/.
* Audio: each scene = lead silence + its whole clip (never sped up or cut) + tail silence.
* Output: media_root/series/episode-N.mp4 only when every clip exists; otherwise
  episode-N-PREVIEW.mp4, watermarked "PREVIEW · narration pending" on the pending scenes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import timeline as TL  # noqa: E402
from storage import project_dir  # noqa: E402
from style import page  # noqa: E402

FPS = 30
NODE = None


def node():
    import glob, os, shutil
    return shutil.which("node") or sorted(glob.glob(os.path.expanduser("~/.nvm/versions/node/*/bin/node")))[-1]


def builders(n):
    import importlib
    return importlib.import_module(f"scenes_e{n}").BUILDERS


CAPTION_CSS = """
#cap{position:absolute;left:50%;bottom:24px;transform:translateX(-50%);max-width:1640px;
 background:rgba(31,34,64,0.9);color:#fff;font-family:RF;font-weight:500;font-size:40px;line-height:1.25;
 padding:12px 30px;border-radius:14px;text-align:center;white-space:pre;display:none}
#pend{position:absolute;right:40px;top:28px;font-family:RF;font-weight:700;font-size:20px;letter-spacing:2px;
 color:#b9862a;background:#fff7e6;border:2px solid #b9862a;border-radius:22px;padding:8px 18px}
"""


def scene_html(svg, scene, camera=None):
    """camera: optional [[t, scale, focus_x, focus_y], ...] keys (scene coordinates); the scene layer
    is magnified around the focus point while captions and badges stay fixed in the safe area."""
    caps = [[a, b, "\n".join(TL.wrap(t))] for a, b, t in scene["captions"]]
    pend = '<div id="pend">PREVIEW · NARRATION PENDING · ESTIMATED TIMING</div>' if scene["pending"] else ""
    body = f'<div class="scene" id="s">{svg}</div><div id="cap"></div>{pend}'
    script = f"""const CAPS = {json.dumps(caps)}; const CAM = {json.dumps(camera or [])};
const ease2 = p => p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
function camera(t) {{
  if (!CAM.length) return null;
  if (t <= CAM[0][0]) return CAM[0].slice(1);
  for (let i = 0; i < CAM.length - 1; i++) {{
    const [t0, s0, x0, y0] = CAM[i], [t1, s1, x1, y1] = CAM[i + 1];
    if (t <= t1) {{ const e = ease2((t - t0) / (t1 - t0)); return [s0 + (s1 - s0) * e, x0 + (x1 - x0) * e, y0 + (y1 - y0) * e]; }}
  }}
  return CAM[CAM.length - 1].slice(1);
}}
window.renderAt = t => {{
  const S = document.getElementById('s');
  animate(S, t, true);
  const k = camera(t);
  if (k) {{ S.style.transformOrigin = '0 0'; S.style.transform = `translate(${{960 - k[1] * k[0]}}px, ${{540 - k[2] * k[0]}}px) scale(${{k[0]}})`; }}
  const c = CAPS.find(k => t >= k[0] && t < k[1]); const el = document.getElementById('cap');
  if (c) {{ el.textContent = c[2]; el.style.display = 'block'; }} else el.style.display = 'none';
  return frame();
}};"""
    html = page(body, script)
    return html.replace("</style>", CAPTION_CSS + "</style>", 1)


def frame_indices(svg, scene, camera=None):
    """Frames whose content can differ from the previous one (reveals, camera moves, captions)."""
    n = int(round(scene["length"] * FPS))
    keep = {0}
    for (a, *ka), (b, *kb) in zip(camera or [], (camera or [])[1:]):
        if ka != kb:
            keep.update(range(max(0, int(a * FPS)), min(n, int(b * FPS) + 2)))
    for t0, d in re.findall(r'data-a="([\d.]+) ([\d.]+) \w+"', svg):
        a, b = float(t0), float(t0) + float(d)
        keep.update(range(max(0, int(a * FPS)), min(n, int(b * FPS) + 2)))
    for a, b, _ in scene["captions"]:
        keep.update(i for i in (int(round(a * FPS)), int(round(b * FPS))) if 0 <= i < n)
    return sorted(i for i in keep if i < n), n


def validate(path, length, n_chapters):
    """ffprobe the new file before it replaces the canonical name."""
    out = subprocess.run([TL.ffbin("ffprobe"), "-v", "error", "-show_entries",
                          "stream=codec_type,codec_name,width,height,duration:format=duration",
                          "-show_chapters", "-of", "json", str(path)], capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    kinds = [s["codec_type"] for s in info["streams"]]
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert "audio" in kinds and "subtitle" not in kinds, kinds
    assert (v["width"], v["height"]) == (1920, 1080), v
    assert abs(float(info["format"]["duration"]) - length) < 0.1, (info["format"]["duration"], length)
    assert len(info["chapters"]) == n_chapters, len(info["chapters"])
    return {"streams": kinds, "video": f"{v['codec_name']} {v['width']}x{v['height']}",
            "duration_s": float(info["format"]["duration"]), "chapters": len(info["chapters"])}


def ffmpeg(*args):
    subprocess.run([TL.ffbin("ffmpeg"), "-v", "error", "-y", *map(str, args)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--stills", action="store_true", help="only one representative still per scene")
    args = ap.parse_args()
    ep = TL.episode(args.n)
    B = builders(args.n)
    build = HERE / "build" / f"e{args.n}"
    build.mkdir(parents=True, exist_ok=True)
    frames_root = project_dir("cache_root", "series-frames")
    out_dir = project_dir("media_root", "series")
    proofs = project_dir("proofs_root", "series")
    concat, audio_parts, scene_rec = [], [], []
    for sc in ep["scenes"]:
        bt = sc["beats"]
        obj = B[sc["id"]](bt, sc["length"])
        camera = None
        if isinstance(obj, tuple):                                   # (svg, camera keys)
            obj, camera = obj
        svg = obj if isinstance(obj, str) else (obj.check() or obj.svg())
        html = scene_html(svg, sc, camera)
        h = hashlib.sha256(html.encode()).hexdigest()[:12]
        hp = build / f"{sc['id']}.html"
        hp.write_text(html)
        fdir = frames_root / f"{sc['id']}-{h}"
        fdir.mkdir(exist_ok=True)
        if args.stills:
            t = max(bt[-1] + 2.0, sc["length"] - TL.TAIL - 0.3)
            subprocess.run([node(), HERE / "capture.mjs", hp, proofs, "still", f"{t:.2f}", f"e{args.n}-{sc['id']}.png"], check=True)
            continue
        idx, n = frame_indices(svg, sc, camera)
        scene_rec.append({"id": sc["id"], "html_sha256": hashlib.sha256(html.encode()).hexdigest(),
                          "captured_frames": len(idx), "output_frames": n, "camera": bool(camera)})
        plan = [[i / FPS, f"f{i:05d}.png"] for i in idx]
        (fdir / "plan.json").write_text(json.dumps(plan))
        subprocess.run([node(), HERE / "capture.mjs", hp, fdir, "plan", fdir / "plan.json"], check=True)
        for k, i in enumerate(idx):
            nxt = idx[k + 1] if k + 1 < len(idx) else n
            concat.append(f"file '{fdir / f'f{i:05d}.png'}'\nduration {(nxt - i) / FPS:.6f}")
        audio_parts.append((sc, n / FPS))
    if args.stills:
        return
    concat.append(concat[-1].split("\n")[0])                      # concat demuxer: repeat last file
    work = frames_root / f"e{args.n}-assembly"
    work.mkdir(exist_ok=True)
    (work / "video.txt").write_text("\n".join(concat) + "\n")
    # audio: lead silence + whole clip + tail, scene by scene (exact frame-quantized scene length)
    pieces = []
    for k, (sc, length) in enumerate(audio_parts):
        wav = work / f"a{k:02d}.wav"
        if sc["audio"]:
            ffmpeg("-f", "lavfi", "-t", sc["lead"], "-i", "anullsrc=r=24000:cl=mono", "-i", sc["audio"],
                   "-filter_complex", f"[0][1]concat=n=2:v=0:a=1,aresample=24000,apad=whole_dur={length:.6f}",
                   "-ac", "1", "-ar", "24000", wav)
        else:
            ffmpeg("-f", "lavfi", "-t", f"{length:.6f}", "-i", "anullsrc=r=24000:cl=mono", wav)
        pieces.append(f"file '{wav}'")
    (work / "audio.txt").write_text("\n".join(pieces) + "\n")
    meta = [";FFMETADATA1", f"title=RESUM_FLEX Episode {args.n}: {ep['title']}"]
    t = 0.0
    chapters = []
    for sc, length in audio_parts:
        meta += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(t * 1000)}", f"END={int((t + length) * 1000)}", f"title={sc['title']}"]
        chapters.append({"id": sc["id"], "title": sc["title"], "start_s": round(t, 3), "pending": sc["pending"]})
        t += length
    (work / "chapters.txt").write_text("\n".join(meta) + "\n")
    pending = any(sc["pending"] for sc, _ in audio_parts)
    name = f"episode-{args.n}{'-PREVIEW' if pending else ''}.mp4"
    out = out_dir / name
    part = out_dir / (name[:-4] + ".part.mp4")                   # atomic export: never break a shared link
    part.unlink(missing_ok=True)
    ffmpeg("-f", "concat", "-safe", "0", "-i", work / "video.txt", "-f", "concat", "-safe", "0", "-i", work / "audio.txt",
           "-i", work / "chapters.txt", "-map", "0:v", "-map", "1:a", "-map_metadata", "2", "-map_chapters", "2",
           "-vf", f"fps={FPS},format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-c:a", "aac", "-b:a", "160k", "-t", f"{t:.3f}", "-movflags", "+faststart", part)
    probe = validate(part, t, len(chapters))
    import os
    os.replace(part, out)
    src = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
           for f in sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.mjs"))}
    rec = {"episode": args.n, "file": f"media_root/series/{name}", "preview": pending,
           "status": "PREVIEW: pending narration clips are silent, watermarked, estimated timing" if pending
           else "all narration clips present",
           "length_s": round(t, 3), "chapters": chapters, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
           "probe": probe, "captions": "burned into the video frames; no subtitle track",
           "narration_manifest_sha256": hashlib.sha256(TL.MANIFEST.read_bytes()).hexdigest(),
           "producing_source_sha256": src, "scenes": scene_rec,
           "producer": "Claude Opus 5.5 (claude-opus-5-5), session 96fce23f-1de9-44f5-ade9-c40cfeb1428a"}
    (HERE.parents[1] / "docs/media/series" / f"episode-{args.n}.render.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
