"""Measure word locations in local narration with a pinned Wav2Vec2 CTC model.

No network calls or media rendering. Run with an already downloaded model directory.
The full CTC trellis uses the known transcript; greedy recognition is also saved so
that forcing the transcript cannot silently stand in for checking what was spoken.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from caption_alignment import CORRECTIONS, corrected_scene, file_sha256, normalized_words

MODEL_REPO = "facebook/wav2vec2-base-960h"
MODEL_REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"


def ctc_path(log_probs, targets, blank):
    """Viterbi through the complete CTC graph, including repeated-letter blanks."""
    labels = np.full(2 * len(targets) + 1, blank, dtype=np.int32)
    labels[1::2] = targets
    states = len(labels)
    previous = np.full(states, -np.inf, dtype=np.float32)
    previous[0] = log_probs[0, blank]
    previous[1] = log_probs[0, targets[0]]
    back = np.zeros((len(log_probs), states), dtype=np.uint8)
    skip = np.zeros(states, dtype=bool)
    skip[2:] = (labels[2:] != blank) & (labels[2:] != labels[:-2])
    for t in range(1, len(log_probs)):
        step = np.concatenate(([-np.inf], previous[:-1]))
        jump = np.concatenate(([-np.inf, -np.inf], previous[:-2]))
        jump[~skip] = -np.inf
        choices = np.stack((previous, step, jump))
        winner = np.argmax(choices, axis=0)
        previous = np.max(choices, axis=0) + log_probs[t, labels]
        back[t] = winner
    state = states - 1 if previous[-1] > previous[-2] else states - 2
    if not np.isfinite(previous[state]):
        raise ValueError("Transcript cannot fit into the observed acoustic frames")
    path = np.empty(len(log_probs), dtype=np.int32)
    for t in range(len(log_probs) - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    return path


def emission(model, audio):
    """20 ms acoustic frames, with 1 s context around 15 s inference chunks."""
    import torch

    values, centers = [], []
    rate, core, context = 16000, 15 * 16000, 16000
    for lo in range(0, len(audio), core):
        hi = min(lo + core, len(audio))
        a, b = max(0, lo - context), min(len(audio), hi + context)
        part = audio[a:b]
        part = (part - part.mean()) / np.sqrt(part.var() + 1e-7)
        with torch.inference_mode():
            probs = model(torch.from_numpy(part).unsqueeze(0)).logits[0].log_softmax(-1)
        ts = (a + np.arange(len(probs)) * 320 + 200) / rate
        keep = (ts >= lo / rate) & (ts < hi / rate)
        values.append(probs.numpy()[keep])
        centers.append(ts[keep])
    return np.concatenate(values), np.concatenate(centers)


def align_scene(scene, path, model, vocab, ffmpeg, cache):
    scene = corrected_scene(scene)
    audio = np.frombuffer(
        subprocess.run(
            [
                ffmpeg,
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
    cache_path = cache / (file_sha256(path) + ".npz")
    if cache_path.is_file():
        saved = np.load(cache_path)
        probs, times = saved["log_probs"], saved["times"]
    else:
        probs, times = emission(model, audio)
        np.savez_compressed(cache_path, log_probs=probs, times=times)
    tokens, beat_spans = [], []
    for beat in scene["beats"]:
        spoken = normalized_words(beat.get("say") or beat["caption"])
        if spoken != normalized_words(beat["caption"]):
            raise ValueError(f"{scene['id']}: say and caption pronunciation differ")
        beat_spans.append((len(tokens), len(tokens) + len(spoken)))
        tokens.extend(spoken)
    text = "|".join(tokens)
    labels = [vocab[c] for c in text]
    path_states = ctc_path(probs, labels, vocab["<pad>"])
    chars = []
    for j, (char, label) in enumerate(zip(text, labels, strict=True)):
        indices = np.where(path_states == 2 * j + 1)[0]
        if not len(indices):
            raise ValueError(f"Unaligned character {j}: {char}")
        chars.append(
            {
                "char": char,
                "start": max(0.0, float(times[indices[0]]) - 0.01),
                "end": float(times[indices[-1]]) + 0.01,
                "score": float(np.exp(probs[indices, label].mean())),
            }
        )
    words, cursor = [], 0
    for token in tokens:
        span = chars[cursor : cursor + len(token)]
        words.append(
            {
                "text": token,
                "start": round(span[0]["start"], 4),
                "end": round(span[-1]["end"], 4),
                "score": round(
                    math.exp(sum(math.log(max(c["score"], 1e-20)) for c in span) / len(span)), 5
                ),
            }
        )
        cursor += len(token) + 1
    ids = np.argmax(probs, axis=1)
    inv = {v: k for k, v in vocab.items()}
    greedy, last = [], None
    for label in ids:
        if label != last and label != vocab["<pad>"]:
            greedy.append(inv[int(label)])
        last = label
    beats = []
    for i, (a, b) in enumerate(beat_spans):
        for w in words[a:b]:
            w["beat_index"] = i
        beats.append(
            {"start": words[a]["start"], "end": words[b - 1]["end"], "word_start": a, "word_end": b}
        )
    anomalies = [
        {"index": i, **w}
        for i, w in enumerate(words)
        if w["score"] < 0.35 or w["end"] - w["start"] > 0.3 + 0.16 * len(w["text"])
    ]
    return {
        "source_audio_sha256": file_sha256(path),
        "source_audio_file": path.name,
        "duration_s": len(audio) / 16000,
        "status": "needs_review",
        "words": words,
        "beats": beats,
        "anomalies": anomalies,
        "greedy_transcript": "".join(greedy).replace("|", " "),
        "normalized_transcript": " ".join(tokens),
    }


def main():
    import timeline as tl
    from transformers import Wav2Vec2ForCTC

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--scene", action="append")
    parser.add_argument(
        "--tempo",
        type=float,
        default=1.0,
        help="Verify existing Opus-produced tempo clips; never create audio",
    )
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    model = Wav2Vec2ForCTC.from_pretrained(
        args.model_dir, local_files_only=True, use_safetensors=True
    ).eval()
    vocab = json.loads((args.model_dir / "vocab.json").read_text())
    manifest = json.loads(tl.MANIFEST.read_text())
    result = {
        "schema_version": 1,
        "manifest_sha256": file_sha256(tl.MANIFEST),
        "corrections_sha256": file_sha256(CORRECTIONS),
        "model": {
            "repo": MODEL_REPO,
            "revision": MODEL_REVISION,
            "weights_sha256": file_sha256(args.model_dir / "model.safetensors"),
        },
        "method": "Known-transcript CTC Viterbi with independent greedy decode; 20 ms frames",
        "playback_speed": args.tempo,
        "scenes": {},
    }
    if args.output.is_file():
        old = json.loads(args.output.read_text())
        if old["manifest_sha256"] == result["manifest_sha256"]:
            result["scenes"] = old["scenes"]
    for ep in manifest["episodes"]:
        for scene in ep["scenes"]:
            if args.scene and scene["id"] not in args.scene:
                continue
            audio_path = tl.clip_path(scene["clip"])
            if args.tempo != 1.0:
                from storage import project_dir

                audio_path = project_dir("cache_root", "series-tempo") / (
                    f"{file_sha256(audio_path)[:16]}-x{args.tempo:g}.wav"
                )
            item = align_scene(scene, audio_path, model, vocab, tl.ffbin("ffmpeg"), args.cache)
            result["scenes"][scene["id"]] = item
            args.output.write_text(json.dumps(result, indent=1) + "\n")
            print(
                scene["id"],
                "words",
                len(item["words"]),
                "anomalies",
                len(item["anomalies"]),
                flush=True,
            )


if __name__ == "__main__":
    main()
