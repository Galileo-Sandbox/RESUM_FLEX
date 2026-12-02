"""Render a captioned, locally narrated overview from a completed preparation report.

Maintainer tool: requires Pillow, FFmpeg on PATH and the local libespeak-ng library.
It does not run the study or call a paid speech service. The study command needs none
of these extra video tools. Visual structure: question, action, evidence, boundary;
inspired by https://siderius.scitra.org/, with original text and generated figures.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import shutil
import subprocess
import textwrap
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def narrate(text: str, destination: Path) -> float:
    library = ctypes.util.find_library("espeak-ng")
    if not library:
        raise RuntimeError("Install local libespeak-ng to render narration")
    engine = ctypes.CDLL(library)
    rate = engine.espeak_Initialize(1, 0, None, 0)
    if rate <= 0:
        raise RuntimeError("Cannot initialize local speech synthesis")
    chunks = []
    callback_type = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p
    )

    @callback_type
    def callback(samples, count, _events):
        if samples and count:
            chunks.append(ctypes.string_at(samples, count * 2))
        return 0

    engine.espeak_SetSynthCallback(callback)
    engine.espeak_SetVoiceByName(b"en-us")
    engine.espeak_SetParameter(1, 145, 0)
    encoded = text.encode()
    engine.espeak_Synth(encoded, len(encoded) + 1, 0, 1, 0, 1, None, None)
    engine.espeak_Synchronize()
    engine.espeak_Terminate()
    with wave.open(str(destination), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(b"".join(chunks))
    return sum(map(len, chunks)) / (2 * rate)


def timestamp(seconds: float) -> str:
    millis = round(seconds * 1000)
    h, remainder = divmod(millis, 3600000)
    m, remainder = divmod(remainder, 60000)
    s, ms = divmod(remainder, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def scenes(report: dict) -> list[tuple[str, str, str, str | None]]:
    dense, sparse = report["sampling"]["x_negative"], report["sampling"]["x_positive"]
    return [
        (
            "Where are we missing samples?",
            "Inspect the data before fitting a model.",
            "Before fitting a model, we need to understand where the data are thin. "
            "This small liquid argon optical example generates a synthetic volume, prepares it "
            "with a real application, and checks the resulting rows. We will follow one question: "
            "which half of the volume is sparsely sampled, and what evidence supports that answer?",
            None,
        ),
        (
            "One command. Fresh inputs.",
            "pixi run lar-demo",
            "Start in a fresh checkout with Git and Pixi installed. Run pixi run lar demo. "
            "The first run downloads pinned source code and a CPU Python environment. You do not "
            "need optical data or configuration edits. Each run gets a new output folder, and the "
            "command prints the exact executed notebook and report paths. Later runs reuse "
            "the runtime.",
            None,
        ),
        (
            "A voxel, a photon, an outcome",
            "Position + momentum → detected by any channel?",
            "A voxel is a small region of space. Each event is one emitted photon, with a position "
            "and momentum. Its outcome is binary: detected by any channel, or not detected. "
            "Several detector records can refer to the same photon. We count unique "
            "detected photons, "
            "not detector records. Low and high fidelity here mean fewer and more photons "
            "per voxel.",
            None,
        ),
        (
            "Keep tests outside preparation",
            f"{report['prepared_files']} development files prepared • "
            f"{report['reserved_test_files']} test files reserved",
            "Roles are assigned before preparation. Development data supplies the prepared views. "
            f"{report['role_audit']['nested_lf_hf_positions']} high fidelity positions "
            "intentionally share low fidelity input positions."
            " All other "
            f"voxel volumes are separate. {report['reserved_test_files']} test files remain "
            "reserved. Their positions"
            " can appear "
            "in this metadata plot, but their outcomes never enter the provider. This "
            "matters because "
            "the pinned provider automatically reports outcomes during preparation.",
            "roles.png",
        ),
        (
            "Real provider. Checked rows.",
            "Raw event IDs → cache → two prepared views → independent recount",
            f"The actual application builds a shared event cache and two views: offsets from each "
            f"voxel centre, and absolute positions. We independently match event IDs, "
            f"recount photons "
            f"and detections, and reverse normalization to check features. One sample file has "
            f"{report['sample']['photons']} photons, {report['sample']['hit_records']} "
            f"detector records, "
            f"and {report['sample']['positive_events']} distinct detected photons. Every "
            f"development file is checked.",
            None,
        ),
        (
            "Equal volume. Unequal sampling.",
            f"Negative x: {dense['unique_positions']} positions / {dense['photons']:,} photons    "
            f"Positive x: {sparse['unique_positions']} / {sparse['photons']:,}",
            f"The two halves have equal volume. Negative x has {dense['unique_positions']} unique "
            f"sampled positions and {dense['photons']} photons. Positive x has only "
            f"{sparse['unique_positions']} positions and {sparse['photons']} photons. "
            "Count positions separately from files, because nested low and high fidelity files "
            "share positions. The positive half has both larger spatial gaps and fewer "
            "photons per position.",
            "sampling.png",
        ),
        (
            "Sparse is not inefficient",
            "Sampling coverage ≠ detector response ≠ model quality",
            "Sparse sampling tells us where we have less information. It does not prove that the "
            "detector responds less often there, and it is not a model quality score. The "
            "detection "
            "field in this example is illustrative, not calibrated physics. A later model "
            "study could "
            "check validation performance by region. This preparation example stops before "
            "any training or scoring.",
            None,
        ),
        (
            "Ask. Run. Read the evidence.",
            "Generate and prepare the synthetic LAr example. Explain the sparse region.",
            "Ask Codex or Claude Code to generate and prepare the synthetic liquid argon example, "
            "then explain which region is sparsely sampled and cite the saved counts. Both "
            "hosts share "
            "the same skill. For an existing result, ask for inspection only. The report records "
            "source revisions, settings, counts and exact output paths. Test outcomes "
            "remain reserved. "
            "Now open the notebook and follow the evidence yourself.",
            None,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    if not shutil.which("ffmpeg"):
        parser.error("FFmpeg must be on PATH")
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    bold_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    fonts = {size: ImageFont.truetype(font_path, size) for size in (20, 25, 29)}
    title_font = ImageFont.truetype(bold_path, 42)
    subtitles, transcript, segments, elapsed = [], [], [], 0.0
    for index, (title, subtitle, narration, figure) in enumerate(scenes(report), 1):
        sound = args.output / f"scene-{index:02}.wav"
        spoken = narrate(narration, sound)
        duration = max(spoken + 2, 22)
        canvas = Image.new("RGB", (1280, 720), "#F6F8FC")
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, 1280, 12), fill="#176B87")
        draw.text(
            (55, 35),
            f"RESUM FLEX / PREPARATION ONLY (PHASE 02a) — NOT TRAINING   {index:02} / 08",
            font=fonts[20],
            fill="#526276",
        )
        draw.text((55, 87), title, font=title_font, fill="#132A40")
        for j, line in enumerate(textwrap.wrap(subtitle, width=85)):
            draw.text((55, 154 + j * 35), line, font=fonts[25], fill="#176B87")
        if figure:
            plot = Image.open(args.report.parent / figure).convert("RGB")
            plot.thumbnail((1150, 360))
            canvas.paste(plot, ((1280 - plot.width) // 2, 225))
        else:
            # Large, plain-language visual anchors rather than dense narration on the slide.
            anchors = {
                1: ["Generate", "Prepare", "Inspect"],
                2: ["No precreated data", "Pinned runtime", "New output folder"],
                3: ["One photon", "Many hit records", "One binary label"],
                5: ["Actual provider", "Independent counts", "Verified features"],
                7: ["Less information", "No fitted model", "No test outcomes"],
                8: ["Shared host skill", "Recorded sources", "Cited artifacts"],
            }[index]
            for j, label in enumerate(anchors):
                x = 55 + j * 400
                draw.rounded_rectangle((x, 285, x + 370, 430), radius=18, fill="#E4ECF3")
                for k, line in enumerate(textwrap.wrap(label, 20)):
                    draw.text((x + 20, 325 + 35 * k), line, font=fonts[29], fill="#132A40")
        base = args.output / f"scene-{index:02}.png"
        canvas.save(base)
        # Divide the spoken text into short readable captions over its actual audio duration.
        words = narration.split()
        chunks = [" ".join(words[i : i + 14]) for i in range(0, len(words), 14)]
        interval = spoken / len(chunks)
        local_srt = []
        for j, caption in enumerate(chunks):
            start, end = j * interval, (j + 1) * interval
            wrapped = "\n".join(textwrap.wrap(caption, width=75))
            local_srt.append(f"{j + 1}\n{timestamp(start)} --> {timestamp(end)}\n{wrapped}\n")
            subtitles.append(
                f"{len(subtitles) + 1}\n{timestamp(elapsed + start)} --> "
                f"{timestamp(elapsed + end)}\n{wrapped}\n"
            )
        caption_path = args.output / f"scene-{index:02}.srt"
        caption_path.write_text("\n".join(local_srt))
        target = args.output / f"scene-{index:02}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-loop",
                "1",
                "-framerate",
                "10",
                "-i",
                str(base),
                "-i",
                str(sound),
                "-vf",
                f"subtitles={caption_path}:force_style='FontSize=12,"
                "PrimaryColour=&H00FFFFFF,BackColour=&H00203040,BorderStyle=3,Outline=1,MarginV"
                "=22'",
                "-af",
                "apad",
                "-t",
                str(duration),
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "44100",
                str(target),
            ],
            check=True,
        )
        segments.append(f"file '{target.resolve()}'")
        transcript.append(f"## {timestamp(elapsed)} — {title}\n\n{narration}\n")
        elapsed += duration
    listing = args.output / "segments.txt"
    listing.write_text("\n".join(segments))
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(args.output / "lar-preparation-overview.mp4"),
        ],
        check=True,
    )
    (args.output / "captions.srt").write_text("\n".join(subtitles))
    (args.output / "transcript.md").write_text(
        "# Synthetic LAr preparation overview\n\n"
        "Original narrated slides inspired by https://siderius.scitra.org/. "
        "Local synthetic speech; captions included. Figures and counts come from "
        f"`{args.report.resolve()}`. This is an overview, not a screen recording.\n\n"
        + "\n".join(transcript)
    )
    (args.output / "video.json").write_text(
        json.dumps(
            {
                "seconds": elapsed,
                "report": str(args.report.resolve()),
                "speech": "local libespeak-ng",
                "captioned": True,
                "scenes": len(segments),
            },
            indent=2,
        )
    )
    if not 180 <= elapsed <= 300:
        raise ValueError(f"Overview duration {elapsed:.1f}s is outside 3–5 minutes")
    print(args.output / "lar-preparation-overview.mp4")
    print(f"Duration: {elapsed:.1f} seconds")


if __name__ == "__main__":
    main()
