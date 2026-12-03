"""Independent local speech recognition for checking a forced transcript alignment.

The recognizer receives audio only, no desired transcript or initial prompt.
Saved word observations are evidence, never replacements for scientific captions.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from caption_alignment import file_sha256


def main():
    import timeline as tl
    from faster_whisper import WhisperModel

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", action="append")
    parser.add_argument(
        "--alignment", type=Path, help="Recognize low-confidence CTC windows instead of whole clips"
    )
    args = parser.parse_args()
    model = WhisperModel(
        str(args.model_dir),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        num_workers=1,
        local_files_only=True,
    )
    manifest = json.loads(tl.MANIFEST.read_text())
    result = {
        "model": {
            "repo": "Systran/faster-whisper-small.en",
            "revision": "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
            "weights_sha256": file_sha256(args.model_dir / "model.bin"),
        },
        "manifest_sha256": file_sha256(tl.MANIFEST),
        "method": "Independent audio-only Whisper recognition; no transcript prompt",
        "scenes": {},
    }
    if args.output.is_file():
        result["scenes"] = json.loads(args.output.read_text())["scenes"]
    alignment = json.loads(args.alignment.read_text()) if args.alignment else None
    for ep in manifest["episodes"]:
        for scene in ep["scenes"]:
            if args.scene and scene["id"] not in args.scene:
                continue
            path = tl.clip_path(scene["clip"])
            digest = file_sha256(path)
            if result["scenes"].get(scene["id"], {}).get("source_audio_sha256") == digest:
                continue
            audio = np.frombuffer(
                subprocess.run(
                    [
                        tl.ffbin("ffmpeg"),
                        "-v",
                        "error",
                        "-i",
                        str(path),
                        "-f",
                        "f32le",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-",
                    ],
                    capture_output=True,
                    check=True,
                ).stdout,
                dtype="<f4",
            ).copy()
            windows = [(0.0, len(audio) / 16000)]
            if alignment is not None:
                windows = []
                for word in alignment["scenes"][scene["id"]]["anomalies"]:
                    start = max(0.0, word["start"] - 1.2)
                    end = min(len(audio) / 16000, word["end"] + 1.2)
                    if windows and start <= windows[-1][1]:
                        windows[-1] = (windows[-1][0], max(end, windows[-1][1]))
                    else:
                        windows.append((start, end))
            records = []
            for start, end in windows:
                segments, _ = model.transcribe(
                    audio[int(start * 16000) : int(end * 16000)],
                    language="en",
                    beam_size=1,
                    word_timestamps=True,
                    vad_filter=False,
                    condition_on_previous_text=False,
                    temperature=0.0,
                )
                records.extend(
                    {
                        "text": s.text,
                        "start": s.start + start,
                        "end": s.end + start,
                        "avg_logprob": s.avg_logprob,
                        "words": [
                            {
                                "text": w.word,
                                "start": w.start + start,
                                "end": w.end + start,
                                "probability": w.probability,
                            }
                            for w in s.words
                        ],
                    }
                    for s in segments
                )
            result["scenes"][scene["id"]] = {
                "source_audio_sha256": digest,
                "segments": records,
                "duration_s": len(audio) / 16000,
                "recognition_windows": windows,
                "coverage": "low-confidence windows" if alignment is not None else "whole clip",
            }
            args.output.write_text(json.dumps(result, indent=1) + "\n")
            print(scene["id"], "recognized", len(records), "segments", flush=True)


if __name__ == "__main__":
    main()
