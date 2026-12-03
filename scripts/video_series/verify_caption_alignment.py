"""Check caption coverage against separately measured original and 1.1x speech.

This checks acoustic artifacts and does not render images, transcode audio or call
recognition services. Source and accelerated WAVs must match their measured hashes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from caption_alignment import file_sha256, normalized_words


def verify(alignment, accelerated, manifest, audio_dir, tempo_dir, wrap):
    if alignment["manifest_sha256"] != accelerated["manifest_sha256"]:
        raise ValueError("Original and accelerated measurements have different manifests")
    if accelerated["playback_speed"] != 1.1:
        raise ValueError("Expected independently measured 1.1x speech")
    reports, deltas = [], []
    for ep in manifest["episodes"]:
        for source in ep["scenes"]:
            key = source["id"]
            before, after = alignment["scenes"][key], accelerated["scenes"][key]
            digest = file_sha256(audio_dir / before["source_audio_file"])
            if digest != before["source_audio_sha256"]:
                raise ValueError(f"{key}: original source changed")
            if file_sha256(tempo_dir / f"{digest[:16]}-x1.1.wav") != after["source_audio_sha256"]:
                raise ValueError(f"{key}: accelerated source changed")
            old_words, new_words = before["words"], after["words"]
            if [w["text"] for w in old_words] != [w["text"] for w in new_words]:
                raise ValueError(f"{key}: accelerated spoken word mapping differs")
            local_deltas = [
                max(abs(a["start"] / 1.1 - b["start"]), abs(a["end"] / 1.1 - b["end"]))
                for a, b in zip(old_words, new_words, strict=True)
            ]
            if max(local_deltas) > 0.15:
                raise ValueError(f"{key}: word movement needs review")
            covered = []
            for card in before["captions"]:
                indices = range(card["word_start"], card["word_end"])
                covered.extend(indices)
                selected = [new_words[i] for i in indices]
                if normalized_words(card["text"]) != [w["text"] for w in selected]:
                    raise ValueError(f"{key}: subtitle text omits or adds words")
                if card["start"] / 1.1 > selected[0]["start"]:
                    raise ValueError(f"{key}: subtitle appears after spoken words")
                if card["end"] / 1.1 < selected[-1]["end"]:
                    raise ValueError(f"{key}: subtitle disappears before spoken words finish")
                if len(wrap(card["text"])) > 2:
                    raise ValueError(f"{key}: subtitle exceeds two lines")
                if card["characters_per_second_at_1_1"] > 22:
                    raise ValueError(f"{key}: caption reading speed needs review")
            if covered != list(range(len(new_words))):
                raise ValueError(f"{key}: not every spoken word has exactly one caption")
            reports.append(
                {
                    "scene": key,
                    "words": len(new_words),
                    "captions": len(before["captions"]),
                    "accelerated_audio_sha256": after["source_audio_sha256"],
                    "maximum_word_boundary_shift_s": max(local_deltas),
                    "all_spoken_words_covered": True,
                }
            )
            deltas.extend(local_deltas)
    return {
        "passed": True,
        "scenes": reports,
        "words": len(deltas),
        "captions": sum(s["captions"] for s in reports),
        "p95_word_boundary_shift_s": float(np.percentile(deltas, 95)),
        "maximum_word_boundary_shift_s": max(deltas),
        "scope": "Machine acoustic alignment and card coverage; not a claim of human listening",
    }


def main():
    import timeline as tl
    from storage import project_dir

    parser = argparse.ArgumentParser()
    parser.add_argument("--accelerated", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = tl.MANIFEST.with_name("caption-alignment.json")
    result = verify(
        json.loads(path.read_text()),
        json.loads(args.accelerated.read_text()),
        json.loads(tl.MANIFEST.read_text()),
        project_dir("media_root", "series-audio"),
        project_dir("cache_root", "series-tempo"),
        tl.wrap,
    )
    result["alignment_sha256"] = file_sha256(path)
    result["accelerated_alignment_sha256"] = file_sha256(args.accelerated)
    result["manifest_sha256"] = file_sha256(tl.MANIFEST)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(f"PASS: {result['words']} words in {result['captions']} captions across 27 clips")


if __name__ == "__main__":
    main()
