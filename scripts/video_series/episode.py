#!/usr/bin/env python3
"""Assemble one episode: scenes synced to narration beats, burned-in English captions, actual audio.

usage: python scripts/video_series/episode.py N [--stills]   (N = 1..4)
       python scripts/video_series/episode.py N --audio-from episode-N.mp4   (video-only fix)
       python scripts/video_series/episode.py N --record-audio-copy          (proof for an export)

* Timeline: timeline.py (measured clip durations and pauses; pending clips are estimates).
* Frames: only frames whose content changes are captured (reveal intervals at 30 fps, caption
  switches, scene starts); static holds are repeated as an image sequence, not re-screenshotted.
  Frames are cached per scene under cache_root/series-frames/<scene>-<html hash>/.
* Audio: each scene = lead silence + its whole clip (never sped up or cut) + tail silence.
* Opening cover: complete and readable from the first decoded frame (opening_cover()).
* Output: media_root/series/<naming.episode_filename(N)>, e.g.
  episode-1-surrogate-modelling-and-optimization.mp4, only when every clip exists; otherwise the
  same name with -PREVIEW, watermarked "PREVIEW · narration pending" on the pending scenes.
* --audio-from: a video-only correction. The AAC stream of an already verified export is copied
  unchanged (-c:a copy). audio_copy.validate_source() checks that file against its archived
  receipts before it is used, and audio_copy.verify_copy() checks the copied packets before the
  atomic replace; the proof is written to both receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audio_master as AM  # noqa: E402
import timeline as TL  # noqa: E402
from audio_copy import validate_source, verify_copy  # noqa: E402
from naming import episode_filename  # noqa: E402
from storage import project_dir  # noqa: E402
from style import page  # noqa: E402

FPS = 30
SERIES_TEMPO = 1.1  # playback speed of the narration and of every visual and caption time
SERIES_DOCS = HERE.parents[1] / "docs/media/series"
# receipts of the four exports before the titled-cover fix, archived byte for byte
AUDIO_COPY_ARCHIVE = SERIES_DOCS / "history" / "before-titled-covers"
NODE = None


def node():
    import glob
    import os
    import shutil

    return (
        shutil.which("node")
        or sorted(glob.glob(os.path.expanduser("~/.nvm/versions/node/*/bin/node")))[-1]
    )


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
    is magnified around the focus point while captions and badges stay fixed in the safe area."""  # noqa: E501
    caps = [[a, b, "\n".join(TL.wrap(t))] for a, b, t in scene["captions"]]
    pend = (
        '<div id="pend">PREVIEW · NARRATION PENDING · ESTIMATED TIMING</div>'
        if scene["pending"]
        else ""
    )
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
}};"""  # noqa: E501
    html = page(body, script)
    return html.replace("</style>", CAPTION_CSS + "</style>", 1)


ENTRANCES = ("fade", "rise", "left", "drop", "pop", "wipe", "draw")


def opening_cover(svg):
    """The opening cover is complete and readable from the very first decoded frame.

    Every entrance reveal on the cover (title, method line, contents, series strip and the
    right-hand picture) is made static, so frame 0 already shows the finished slide and it stays
    readable for the whole cover narration. Layout and content are unchanged; later scenes keep
    their reveals. The cover has no exit or dim animations; any left over is refused.
    """
    out = re.sub(r'\s*data-a="[\d.]+ [\d.]+ (?:' + "|".join(ENTRANCES) + ')"', "", svg)
    if "data-a=" in out:
        raise SystemExit("opening cover: a non-entrance animation remains; refusing to guess")
    return out


def global_frames(src_lengths, tempo, fps=FPS):
    """Source and final scene boundaries on the global frame grid.

    Source boundaries F are the published layout: each scene keeps round(length * fps) frames
    and F is their running sum. Final boundaries are G_k = round(F_k / tempo), rounded once on the
    global grid, so per-scene rounding never accumulates. Scene k then has G[k+1] - G[k] frames.
    """
    F = [0]
    for length in src_lengths:
        F.append(F[-1] + int(round(length * fps)))
    return F, [int(round(f / tempo)) for f in F]


def retime(svg, camera, scene, tempo, f0=0, g0=0, g1=None, fps=FPS):
    """Map a scene from source time to final time with ONE global origin.

    A time t inside source scene k (which starts at frame f0) is at global source time
    f0/fps + t; the final video plays the whole episode `tempo` times faster, so that instant is at
    global final time (f0/fps + t) / tempo, i.e. at (f0/fps + t)/tempo - g0/fps inside final scene
    k (which starts at frame g0 and ends at g1). Every reveal start, camera key, beat, caption
    boundary and the lead use this map; durations divide by tempo. The audio clip is placed by the
    same map (lead), so speech, captions and visuals share one clock.
    """
    if tempo == 1.0 and f0 == g0 and g1 is None:
        return svg, camera, scene

    def m(t):
        return (f0 / fps + t) / tempo - g0 / fps

    def f(mm):
        t0, d = m(float(mm.group(1))), float(mm.group(2)) / tempo
        return f'data-a="{max(t0, 0.0):.4f} {d:.4f} {mm.group(3)}"'

    svg = re.sub(r'data-a="([\d.]+) ([\d.]+) (\w+)"', f, svg)
    if camera:
        camera = [[m(k[0]), *k[1:]] for k in camera]
    g1 = g1 if g1 is not None else g0 + int(round(scene["length"] * fps / tempo))
    scene = dict(
        scene,
        start=round(g0 / fps, 4),
        length=round((g1 - g0) / fps, 6),
        lead=m(scene["lead"]),
        clip_s=round(scene["clip_s"] / tempo, 4),
        beats=[round(m(b), 4) for b in scene["beats"]],
        captions=[[round(m(a), 4), round(m(b), 4), c] for a, b, c in scene["captions"]],
        tempo=tempo,
    )
    return svg, camera, scene


def first_frame_at(t, fps=FPS):
    """Smallest frame index i whose time i / fps is >= t.

    The page shows caption card [a, b) at time t when t >= a and t < b (CAPS.find), and frame i
    is rendered at exactly i / fps. So a card is first visible at first_frame_at(a) and first
    hidden again at first_frame_at(b). Rounding instead (the earlier code) could sample a frame
    just before a, hold that caption-free frame until the next change and lose the card.
    """
    i = max(0, math.ceil(t * fps - 1e-6))
    while i > 0 and (i - 1) / fps >= t:
        i -= 1
    while i / fps < t:
        i += 1
    return i


def caption_frames(captions, n, fps=FPS):
    """Frame indices where the caption state changes, plus each card's visible frame range.

    Refuses a card that would cover no frame at all (it could never be seen in the video)."""
    keep, spans = set(), []
    for a, b, text in captions:
        ia, ib = first_frame_at(a, fps), first_frame_at(b, fps)
        if ia >= ib or ia >= n:
            raise SystemExit(f"caption card spans no video frame ({a:.3f}-{b:.3f} s): {text!r}")
        keep.update(i for i in (ia, ib) if 0 <= i < n)
        spans.append((ia, min(ib, n)))
    return keep, spans


def frame_indices(svg, scene, camera=None):
    """Frames whose content can differ from the previous one (reveals, camera moves, captions)."""
    n = int(round(scene["length"] * FPS))
    keep = {0}
    for (a, *ka), (b, *kb) in zip(camera or [], (camera or [])[1:], strict=False):
        if ka != kb:
            keep.update(range(max(0, int(a * FPS)), min(n, int(b * FPS) + 2)))
    for t0, d in re.findall(r'data-a="([\d.]+) ([\d.]+) \w+"', svg):
        a, b = float(t0), float(t0) + float(d)
        keep.update(range(max(0, int(a * FPS)), min(n, int(b * FPS) + 2)))
    keep.update(caption_frames(scene["captions"], n)[0])
    return sorted(i for i in keep if i < n), n


def validate(path, length, n_chapters):
    """ffprobe the new file before it replaces the canonical name."""
    out = subprocess.run(
        [
            TL.ffbin("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,duration:format=duration",
            "-show_chapters",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(out.stdout)
    kinds = [s["codec_type"] for s in info["streams"]]
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert "audio" in kinds and "subtitle" not in kinds, kinds
    assert (v["width"], v["height"]) == (1920, 1080), v
    assert abs(float(info["format"]["duration"]) - length) < 0.1, (
        info["format"]["duration"],
        length,
    )
    assert len(info["chapters"]) == n_chapters, len(info["chapters"])
    return {
        "streams": kinds,
        "video": f"{v['codec_name']} {v['width']}x{v['height']}",
        "duration_s": float(info["format"]["duration"]),
        "chapters": len(info["chapters"]),
    }


def ffmpeg(*args):
    subprocess.run([TL.ffbin("ffmpeg"), "-v", "error", "-y", *map(str, args)], check=True)


PAUSE_TOLERANCE_NOTE = (
    "Pause boundaries are compared at the -45 dBFS gate shifted by each clip's gain. Mastered PCM (WAV): "  # noqa: E501
    "20 ms, two 10 ms analysis frames; the limiter's release moved one boundary by 20 ms in the prototype. "  # noqa: E501
    "Final AAC: 50 ms; in measured tests lossy coding moved two pause starts by 40 ms because quiet word "  # noqa: E501
    "tails sit at the gate, while onsets and frame energies stayed within 0.2 dB and the decoded AAC "  # noqa: E501
    "aligns with the WAV at zero samples of lag (final_aac.alignment_lag_samples). A final-AAC boundary "  # noqa: E501
    "beyond 50 ms is accepted only as gate-threshold instability under the contract in PRODUCTION.md "  # noqa: E501
    "Milestone 8c (flipped frames within 1 dB of the gate, unchanged speech edges, complete speech, "  # noqa: E501
    "equal pause counts); raw results stay in raw_pauses_within_50ms and per-clip "
    "final_aac_pause_contract. The PCM stage has no such exception."  # noqa: E501
)


def receipt_clips(audio_parts, rep, final, tempo=1.0):
    """Per-clip receipt rows with explicit audio roles.

    * request_sha256: the synthesis request identity (the source MP3's file name);
    * source_audio_sha256: the exact bytes of that original MP3 (what the alignment binds);
    * processed_audio_*: the pitch-preserving tempo render of it that was actually mastered
      (audio_master.tempo_clip); equal to the source when tempo is 1.
    """
    rows = []
    for (sc, length), c, w, f in zip(
        audio_parts, rep["clips"], rep["limited_wav"]["clips"], final["clips"], strict=True
    ):
        src = Path(sc["audio"])
        processed = AM.tempo_clip(src, tempo)  # cached: returns the file that was mastered
        if processed.name != c["file"]:
            raise SystemExit(f"{sc['id']}: mastered {c['file']}, processed {processed.name}")
        rows.append(
            {
                "scene": sc["id"],
                "file": src.name,
                "request_sha256": src.stem,
                "source_audio_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                "tempo": tempo,
                "processed_audio_file": processed.name,
                "processed_audio_sha256": hashlib.sha256(processed.read_bytes()).hexdigest(),
                "processed_audio_method": "source" if tempo == 1.0 else f"ffmpeg atempo={tempo:g}",
                "scene_length_s": round(length, 3),
                "start_s": round(c["start_sample"] / AM.SR, 4),
                "source_I_LUFS": c["I_before"],
                "source_TP_dBTP": c["TP_before"],
                "static_gain_dB": c["gain_dB"],
                "pauses_source": c["pauses"],
                "pauses_unchanged_after_gain": c["pauses_unchanged_after_gain"],
                "pauses_limited_wav": w["pauses"],
                "pauses_within_20ms_limited_wav": w["pauses_within_tolerance"],
                "max_pause_shift_limited_wav_s": w["max_pause_boundary_shift_s"],
                "pauses_final_aac": f["pauses"],
                "pauses_within_50ms_final_aac": f[
                    "pauses_within_tolerance"
                ],  # raw, never overwritten
                "max_pause_shift_final_aac_s": f["max_pause_boundary_shift_s"],
                "pause_intervals_final_aac_s": f["pause_intervals_s"],
                "accepted_as_gate_marginal": f["accepted_as_gate_marginal"],
                "final_aac_pause_contract": f["pause_contract"],
                "I_limited_wav": w["I"],
                "I_final_aac": f["I"],
            }
        )
    return rows


def narration_provenance():
    """Approved request manifest (frozen) vs. the validated clip cache and the shared budget ledger."""  # noqa: E501
    cache_manifest = HERE.parents[1] / "docs/media/series/clip-cache-manifest.json"
    cm = json.loads(cache_manifest.read_text())
    return {
        "approved_request_manifest": "docs/media/series/narration-manifest.json",
        "approved_request_manifest_sha256": cm["narration_manifest_sha256"],
        "approved_request_manifest_note": (
            "frozen as approved before synthesis; not regenerated afterwards, so it still lists the clips "  # noqa: E501
            "as requests, not as cached files"  # noqa: E501
        ),
        "clip_cache_manifest": "docs/media/series/clip-cache-manifest.json",
        "clip_cache_manifest_sha256": hashlib.sha256(cache_manifest.read_bytes()).hexdigest(),
        "clips_valid": f"{cm['clips_valid']}/{cm['clips_total']}",
        "ledger_attempts": cm["ledger"]["attempts"],
        "ledger_by_status": cm["ledger"]["by_status"],
        "reserved_total_usd": cm["ledger"]["reserved_total_usd"],
        "authorized_total_usd": cm["ledger"]["authorized_total_usd"],
        "loudness_target_note": "-20 LUFS: the audio plan's documented fallback (see mastering.target_justification)",  # noqa: E501
    }


def audio_receipt(args, ep, audio_parts, rep, final, rec):
    """Portable per-episode audio evidence (no machine paths)."""
    from series_voice import profile_identity

    clips = receipt_clips(audio_parts, rep, final, args.tempo)
    ok = all(v is not False for v in final["checks"].values()) and all(
        v is not False for v in rep["checks"].values()
    )
    return {
        "episode": args.n,
        "media": rec["file"],
        "media_sha256": rec["sha256"],
        "final": ok,
        "narration_manifest_sha256": rec["narration_manifest_sha256"],
        "voice_profile": profile_identity(),
        "narration_provenance": narration_provenance(),
        "mastering": {
            "target_LUFS": args.target,
            "target_justification": args.target_justification or None,
            "true_peak_ceiling_dBTP": AM.CEILING_DBTP,
            "limiter_dBTP": AM.LIMIT_DBTP,
            "pause_tolerance_pcm_s": AM.PAUSE_TOL_S,
            "pause_tolerance_final_aac_s": AM.AAC_PAUSE_TOL_S,
            "pause_tolerance_note": PAUSE_TOLERANCE_NOTE,
            "method": "per whole clip: pitch-preserving tempo (ffmpeg atempo) when tempo != 1, "
            "then one static gain; episode true-peak limiter only; no compressor or pause edit",
            "tempo": args.tempo,
        },
        "limiter": {
            k: rep[k]
            for k in (
                "limited_sample_fraction",
                "reduced_over_1dB_fraction",
                "max_limiter_reduction_dB",
                "limiter_passes",
                "limiter_deadband_dB",
                "detector_gain_reduced_fraction_pre_deadband",
                "detector_gain_over_1dB_fraction_pre_deadband",
            )
        }
        | {
            "activity_note": "limited_sample_fraction / reduced_over_1dB_fraction: gain actually applied to "  # noqa: E501
            "the original samples (after any deadband); detector_*_pre_deadband: the "
            "oversampled detector gain before the deadband",  # noqa: E501
            "pause_failures_without_deadband": rep.get("pause_failures_without_deadband", []),
            "first_pass_without_deadband": rep.get("first_pass_without_deadband"),
        }
        | {"detector_oversample": AM.OVERSAMPLE, "wav_true_peak_target_dBTP": AM.WAV_TP_TARGET},
        "mastering_checks": rep["checks"],
        "limited_wav": {
            "whole": rep["limited_wav"]["whole"],
            "checks": rep["limited_wav"]["checks"],
        },
        "final_aac": {
            "whole": final["whole"],
            "decoded_samples": final["decoded_samples"],
            "alignment_lag_samples": final["alignment_lag_samples"],
            "expected_samples": rep["samples"],
            "checks": final["checks"],
            "raw_pauses_within_50ms": final["raw_pauses_within_tolerance"],
            "accepted_gate_marginal_moves": final["accepted_gate_marginal_moves"],
            "raw_pause_counts_equal": final.get("raw_pause_counts_equal"),
            "accepted_near_minimum_pause_changes": final.get("accepted_near_minimum_pause_changes"),
            "pause_contract": "PRODUCTION.md Milestone 8c; audio_master.explain_pause_moves",
            "pause_contract_limits": {
                "gate_margin_dB": AM.GATE_MARGIN_DB,
                "codec_level_dB": AM.CODEC_LEVEL_DB,
                "speech_dB": AM.SPEECH_DB,
                "speech_floor_dB": AM.SPEECH_FLOOR_DB,
                "speech_edge_tolerance_s": AM.PAUSE_TOL_S,
            },
        },
        "clips": clips,
        "producing_source_sha256": rec["producing_source_sha256"],
    }


def audio_copy_receipts(n, rec, proof, stage):
    """Receipts for a video-only correction whose AAC track was copied from a verified export.

    The audio checks were measured on that unchanged track in the earlier file; the copied packets
    are identical (proof). The receipt names the new media as current and the earlier file as the
    audio source, so the old media hash is never presented as the current one.
    """
    old_render = AUDIO_COPY_ARCHIVE / f"episode-{n}.render.json"
    old_audio_path = AUDIO_COPY_ARCHIVE / f"episode-{n}.audio.json"
    old = json.loads(old_render.read_text())
    prior = json.loads(old_audio_path.read_text())
    rel = lambda q: str(q.relative_to(HERE.parents[1]))  # noqa: E731
    copy = {
        "stage": stage,
        "audio_source": {
            "file": old["file"],
            "sha256": old["sha256"],
            "render_receipt": rel(old_render),
            "audio_receipt": rel(old_audio_path),
        },
        "proof": proof,
        "helper": "scripts/video_series/audio_copy.py (validate_source, verify_copy)",
    }
    rec.pop("audio_copied_from", None)  # superseded by the audio_copy proof
    rec["audio_copy"] = copy
    audio = {
        "episode": n,
        "media": rec["file"],
        "media_sha256": rec["sha256"],
        "final": prior["final"] and proof.get("audio_packets_unchanged") is True,
        "audio_track": "copied unchanged (-c:a copy) from audio_copy.audio_source; not re-mastered",
        "audio_copy": copy,
        "checks_measured_on": (
            "the identical AAC track inside audio_copy.audio_source.file; every field below "
            "except media/media_sha256 is carried over from that file's audio receipt"
        ),
    }
    for k, v in prior.items():
        if k not in audio and k not in ("media", "media_sha256"):
            audio[k] = v
    audio["prior_media"] = prior["media"]
    audio["prior_media_sha256"] = prior["media_sha256"]
    return rec, audio


def write_receipts(n, rec, audio=None):
    if audio is not None:
        (SERIES_DOCS / f"episode-{n}.audio.json").write_text(json.dumps(audio, indent=1) + "\n")
    (SERIES_DOCS / f"episode-{n}.render.json").write_text(json.dumps(rec, indent=1) + "\n")


def record_audio_copy(n):
    """Post-render validation of an already exported --audio-from candidate (no re-encode)."""
    rec = json.loads((SERIES_DOCS / f"episode-{n}.render.json").read_text())
    media = project_dir("media_root", "series")
    cand = media / Path(rec["file"]).name
    old = json.loads((AUDIO_COPY_ARCHIVE / f"episode-{n}.render.json").read_text())
    src = media / Path(old["file"]).name
    if hashlib.sha256(cand.read_bytes()).hexdigest() != rec["sha256"]:
        raise SystemExit(f"episode {n}: candidate differs from its render receipt; refusing")
    proof = validate_source(
        src,
        AUDIO_COPY_ARCHIVE / f"episode-{n}.render.json",
        AUDIO_COPY_ARCHIVE / f"episode-{n}.audio.json",
        episode=n,
        manifest_sha256=hashlib.sha256(TL.MANIFEST.read_bytes()).hexdigest(),
        length_s=rec["length_s"],
    )
    proof = verify_copy(src, cand, proof, ffmpeg=TL.ffbin("ffmpeg"))
    stage = (
        "post-render validation: the same validate_source/verify_copy checks run on the already "
        "exported file, without re-encoding; exports after this change run them before using the "
        "source and before the atomic replace"
    )
    rec, audio = audio_copy_receipts(n, rec, proof, stage)
    write_receipts(n, rec, audio)
    print(json.dumps({"episode": n, "file": rec["file"], "proof": proof}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--stills", action="store_true", help="only one representative still per scene")
    ap.add_argument(
        "--allow-preview",
        action="store_true",
        help="export a silent, watermarked PREVIEW when narration clips are missing",
    )
    ap.add_argument(
        "--prepare",
        action="store_true",
        help="capture frames, master the audio and run the PCM gates; write no media and no receipt",  # noqa: E501
    )
    ap.add_argument(
        "--audio-from",
        default="",
        help="copy the AAC stream unchanged (-c:a copy) from this already verified episode MP4 in "
        "media_root/series instead of mastering again; used for the first-frame fix",
    )
    ap.add_argument(
        "--record-audio-copy",
        action="store_true",
        help="validate an already exported --audio-from file (audio_copy) and write its receipts",
    )
    ap.add_argument(
        "--tempo",
        type=float,
        default=SERIES_TEMPO,
        help="playback speed (pitch-preserving atempo on each whole clip; all visual and caption "
        "times divide by it)",
    )
    ap.add_argument(
        "--heuristic-timing",
        action="store_true",
        help="for --prepare/--stills/--allow-preview only: pause-based beats and cards instead of "
        "the verified speech alignment (never allowed for a final export)",
    )
    ap.add_argument("--target", type=float, default=AM.TARGET_LUFS, help="mastering target (LUFS)")
    ap.add_argument(
        "--target-justification",
        default="",
        help="required when --target differs from -18: the measured series-wide reason",
    )
    args = ap.parse_args()
    if args.record_audio_copy:
        return record_audio_copy(args.n)
    if args.target != AM.TARGET_LUFS and not args.target_justification:
        raise SystemExit(
            "a non-default mastering target needs --target-justification (series-wide measurement)"
        )
    final_mode = not (args.stills or args.prepare or args.allow_preview)
    if args.audio_from and args.tempo != 1.0:
        raise SystemExit("--audio-from copies an existing track; it cannot change the tempo")
    if final_mode and args.heuristic_timing:
        raise SystemExit("--heuristic-timing is not speech timing evidence; final export refused")
    ep = TL.episode(args.n, aligned=not args.heuristic_timing)
    missing = [sc["id"] for sc in ep["scenes"] if not sc["audio"]]
    if missing and not (args.stills or args.allow_preview):
        raise SystemExit(
            f"episode {args.n}: narration clips missing for {missing}; final export refused "
            "(use --allow-preview for a silent, watermarked preview)"
        )
    B = builders(args.n)
    build = HERE / "build" / f"e{args.n}"
    build.mkdir(parents=True, exist_ok=True)
    frames_root = project_dir("cache_root", "series-frames")
    out_dir = project_dir("media_root", "series")
    proofs = project_dir("proofs_root", "series")
    concat, audio_parts, scene_rec = [], [], []
    F, G = global_frames([sc["length"] for sc in ep["scenes"]], args.tempo)
    # the 1.0x source layout as published before the caption-alignment fix (archived receipt)
    archive = SERIES_DOCS / "history" / "before-caption-alignment"
    published = archive / f"episode-{args.n}.render.json"
    if args.tempo != 1.0 and not published.is_file():
        raise SystemExit(f"episode {args.n}: no archived 1.0x layout receipt {published}")
    if published.is_file():  # the source layout must be the published one, frame for frame
        prec = json.loads(published.read_text())
        if all("source_frames" in s for s in prec["scenes"]):
            pub = [s["source_frames"] for s in prec["scenes"]]
        elif prec.get("tempo", 1.0) == 1.0:
            pub = [s["output_frames"] for s in prec["scenes"]]
        else:
            raise SystemExit(f"episode {args.n}: {published.name} has no 1.0x source frames")
        if pub != [b - a for a, b in zip(F, F[1:], strict=False)]:
            raise SystemExit(
                f"episode {args.n}: source scene frames differ from the published layout"
            )
    for k, sc in enumerate(ep["scenes"]):
        bt = sc["beats"]
        obj = B[sc["id"]](bt, sc["length"])
        camera = None
        if isinstance(obj, tuple):  # (svg, camera keys)
            obj, camera = obj
        svg = obj if isinstance(obj, str) else (obj.check() or obj.svg())
        if sc is ep["scenes"][0]:
            svg = opening_cover(svg)
        src_scene = sc
        svg, camera, sc = retime(svg, camera, sc, args.tempo, F[k], G[k], G[k + 1])
        html = scene_html(svg, sc, camera)
        h = hashlib.sha256(html.encode()).hexdigest()[:12]
        hp = build / f"{sc['id']}.html"
        hp.write_text(html)
        fdir = frames_root / f"{sc['id']}-{h}"
        fdir.mkdir(exist_ok=True)
        if args.stills:
            t = max(bt[-1] + 2.0, src_scene["length"] - TL.TAIL - 0.3) / args.tempo
            subprocess.run(
                [
                    node(),
                    HERE / "capture.mjs",
                    hp,
                    proofs,
                    "still",
                    f"{t:.2f}",
                    f"e{args.n}-{sc['id']}.png",
                ],
                check=True,
            )
            continue
        idx, n = frame_indices(svg, sc, camera)
        assert n == G[k + 1] - G[k], (sc["id"], n, G[k + 1] - G[k])
        scene_rec.append(
            {
                "id": sc["id"],
                "html_sha256": hashlib.sha256(html.encode()).hexdigest(),
                "captured_frames": len(idx),
                "output_frames": n,
                "source_frames": F[k + 1] - F[k],
                "final_start_frame": G[k],
                "camera": bool(camera),
                "timing_source": src_scene["beat_times_measured"],
                "caption_cards": len(sc["captions"]),
            }
        )
        plan = [[i / FPS, f"f{i:05d}.png"] for i in idx]
        (fdir / "plan.json").write_text(json.dumps(plan))
        subprocess.run(
            [node(), HERE / "capture.mjs", hp, fdir, "plan", fdir / "plan.json"], check=True
        )
        for k, i in enumerate(idx):
            nxt = idx[k + 1] if k + 1 < len(idx) else n
            concat.extend([fdir / f"f{i:05d}.png"] * (nxt - i))  # held frame, one per output frame
        audio_parts.append((sc, n / FPS))
    if args.stills:
        return
    work = frames_root / f"e{args.n}-assembly"
    work.mkdir(exist_ok=True)
    # Frame-exact video: output frame j is the PNG held at j, read as a 30 fps image sequence.
    # (The concat demuxer stamped every PNG on a 1/25 s grid; with the fps filter that moved
    # state changes by up to one frame and resampled 30 fps reveals.)
    import shutil

    seq = work / "frames-seq"
    shutil.rmtree(seq, ignore_errors=True)
    seq.mkdir()
    for j, png in enumerate(concat):
        (seq / f"f{j:06d}.png").symlink_to(png)
    assert len(concat) == sum(int(round(length * FPS)) for _, length in audio_parts)
    final_audio = not any(sc["pending"] for sc, _ in audio_parts)
    master_rep = None
    audio_src = out_dir / args.audio_from if args.audio_from else None
    if audio_src is not None and not (final_audio and audio_src.is_file()):
        raise SystemExit(f"--audio-from needs all clips and an existing file: {audio_src}")
    if final_audio and audio_src is None:
        # whole clips, one static gain each, placed at their measured timeline positions; scene slots are  # noqa: E501
        # the exact frame-quantized lengths (24000 Hz / 30 fps = 800 samples per frame)
        spf = AM.SR // FPS
        scene_samples = [int(round(length * FPS)) * spf for _, length in audio_parts]
        master_wav = work / "narration-mastered.wav"
        processed = [AM.tempo_clip(sc["audio"], args.tempo) for sc, _ in audio_parts]
        processed_proofs = []
        if args.tempo != 1.0:
            import caption_alignment as CA

            for (sc, _), wav in zip(audio_parts, processed, strict=True):
                try:
                    processed_proofs.append(CA.validate_processed_audio(sc["id"], wav, TL.MANIFEST))
                except (KeyError, ValueError) as e:
                    raise SystemExit(f"episode {args.n}: {sc['id']}: {e}; nothing exported") from e
        master_rep = AM.master(
            processed,
            [sc["lead"] for sc, _ in audio_parts],
            [0.0] * len(audio_parts),
            master_wav,
            args.target,
            scene_samples=scene_samples,
        )
        failed = [k for k, v in master_rep["checks"].items() if v is False]
        if failed:
            raise SystemExit(
                f"episode {args.n}: mastering checks failed {failed}; nothing exported"
            )
    if args.prepare:
        print(
            json.dumps(
                {
                    "prepared": args.n,
                    "mastered_wav": str(master_wav) if final_audio else None,
                    "mastering_checks": master_rep and master_rep["checks"],
                    "limiter_passes": master_rep and master_rep["limiter_passes"],
                },
                indent=1,
            )
        )
        return
    # audio: lead silence + whole clip + tail, scene by scene (exact frame-quantized scene length)
    pieces = []
    for k, (sc, length) in enumerate([] if final_audio else audio_parts):  # preview path only
        wav = work / f"a{k:02d}.wav"
        if sc["audio"]:
            ffmpeg(
                "-f",
                "lavfi",
                "-t",
                sc["lead"],
                "-i",
                "anullsrc=r=24000:cl=mono",
                "-i",
                sc["audio"],
                "-filter_complex",
                f"[0][1]concat=n=2:v=0:a=1,aresample=24000,apad=whole_dur={length:.6f}",
                "-ac",
                "1",
                "-ar",
                "24000",
                wav,
            )
        else:
            ffmpeg("-f", "lavfi", "-t", f"{length:.6f}", "-i", "anullsrc=r=24000:cl=mono", wav)
        pieces.append(f"file '{wav}'")
    (work / "audio.txt").write_text("\n".join(pieces) + "\n")
    if audio_src is not None:
        audio_input = ["-i", audio_src]
    elif final_audio:
        audio_input = ["-i", master_wav]
    else:
        audio_input = ["-f", "concat", "-safe", "0", "-i", work / "audio.txt"]
    audio_codec = ["-c:a", "copy"] if audio_src is not None else ["-c:a", "aac", "-b:a", "160k"]
    meta = [";FFMETADATA1", f"title=RESUM_FLEX Episode {args.n}: {ep['title']}"]
    t = 0.0
    chapters = []
    for sc, length in audio_parts:
        meta += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={int(t * 1000)}",
            f"END={int((t + length) * 1000)}",
            f"title={sc['title']}",
        ]
        chapters.append(
            {"id": sc["id"], "title": sc["title"], "start_s": round(t, 3), "pending": sc["pending"]}
        )
        t += length
    (work / "chapters.txt").write_text("\n".join(meta) + "\n")
    copy_proof = None
    if audio_src is not None:  # verify the source against its archived receipts before using it
        copy_proof = validate_source(
            audio_src,
            AUDIO_COPY_ARCHIVE / f"episode-{args.n}.render.json",
            AUDIO_COPY_ARCHIVE / f"episode-{args.n}.audio.json",
            episode=args.n,
            manifest_sha256=hashlib.sha256(TL.MANIFEST.read_bytes()).hexdigest(),
            length_s=round(t, 3),
        )
    pending = any(sc["pending"] for sc, _ in audio_parts)
    name = episode_filename(args.n, preview=pending)
    out = out_dir / name
    part = out_dir / (name[:-4] + ".part.mp4")  # atomic export: never break a shared link
    part.unlink(missing_ok=True)
    ffmpeg(
        "-framerate",
        str(FPS),
        "-i",
        seq / "f%06d.png",
        *audio_input,
        "-i",
        work / "chapters.txt",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map_metadata",
        "2",
        "-map_chapters",
        "2",
        "-vf",
        "format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        *audio_codec,
        "-t",
        f"{t:.3f}",
        "-movflags",
        "+faststart",
        part,
    )
    probe = validate(part, t, len(chapters))
    final_checks = None
    if copy_proof is not None:  # copied packets must equal the verified source before publishing
        try:
            copy_proof = verify_copy(audio_src, part, copy_proof, ffmpeg=TL.ffbin("ffmpeg"))
        except ValueError as e:
            part.unlink(missing_ok=True)
            raise SystemExit(f"episode {args.n}: {e}; canonical file unchanged") from e
    if final_audio and audio_src is None:
        final_checks = AM.verify_final_media(part, master_rep, args.target, master_wav)
        failed = [k for k, v in final_checks["checks"].items() if v is False]
        if failed:
            part.unlink(missing_ok=True)
            raise SystemExit(
                f"episode {args.n}: final AAC checks failed {failed}; canonical file unchanged"
            )
    import os

    os.replace(part, out)
    src = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.mjs"))
    }
    rec = {
        "episode": args.n,
        "file": f"media_root/series/{name}",
        "preview": pending,
        "status": "PREVIEW: pending narration clips are silent, watermarked, estimated timing"
        if pending
        else "all narration clips present",
        "length_s": round(t, 3),
        "chapters": chapters,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "probe": probe,
        "captions": "burned into the video frames; no subtitle track",
        "narration_manifest_sha256": hashlib.sha256(TL.MANIFEST.read_bytes()).hexdigest(),
        "producing_source_sha256": src,
        "scenes": scene_rec,
        "producer": "Claude Opus 5.5 (claude-opus-5-5), session 96fce23f-1de9-44f5-ade9-c40cfeb1428a",  # noqa: E501
        "tempo": args.tempo,
        "video_assembly": "30 fps image sequence, one entry per output frame (-framerate 30)",
        "caption_timing": sorted({s["timing_source"] for s in scene_rec}, key=str),
        "caption_alignment_sha256": (
            None
            if args.heuristic_timing
            else hashlib.sha256((SERIES_DOCS / "caption-alignment.json").read_bytes()).hexdigest()
        ),
    }
    if audio_src is not None:
        rec["audio_receipt"] = f"docs/media/series/episode-{args.n}.audio.json"
        rec, audio = audio_copy_receipts(
            args.n, rec, copy_proof, "atomic guard: checked before use and before replacement"
        )
        write_receipts(args.n, rec, audio)
        print(json.dumps(rec, indent=1))
        return
    elif final_audio:
        rec["audio_receipt"] = f"docs/media/series/episode-{args.n}.audio.json"
        audio = audio_receipt(args, ep, audio_parts, master_rep, final_checks, rec)
        audio["processed_audio_proofs"] = processed_proofs
        audio["processed_audio_proof_stage"] = (
            "caption_alignment.validate_processed_audio, before mastering (atomic guard)"
        )
        (HERE.parents[1] / "docs/media/series" / f"episode-{args.n}.audio.json").write_text(
            json.dumps(audio, indent=1) + "\n"
        )
    (HERE.parents[1] / "docs/media/series" / f"episode-{args.n}.render.json").write_text(
        json.dumps(rec, indent=1) + "\n"
    )
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
