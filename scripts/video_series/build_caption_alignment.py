"""Build caption-card timing from measured words, retaining pending review status."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from caption_alignment import corrected_scene, normalized_words


def cards_for_scene(source, measured, split_cards):
    source = corrected_scene(source)
    words = measured["words"]
    cards, cursor = [], 0
    for beat in source["beats"]:
        for text in split_cards(beat["caption"]):
            tokens = normalized_words(text)
            end = cursor + len(tokens)
            if tokens != [w["text"] for w in words[cursor:end]]:
                raise ValueError(f"{source['id']}: caption/word mapping differs at {cursor}")
            cards.append(
                {
                    "text": text,
                    "word_start": cursor,
                    "word_end": end,
                    "start": max(0.0, words[cursor]["start"] - 0.10),
                    "end": min(measured["duration_s"], words[end - 1]["end"] + 0.18),
                }
            )
            cursor = end
    if cursor != len(words):
        raise ValueError("Not every spoken word has a caption card")
    for left, right in zip(cards, cards[1:], strict=False):
        if left["end"] > right["start"]:
            boundary = (
                words[left["word_end"] - 1]["end"] + words[right["word_start"]]["start"]
            ) / 2
            left["end"] = right["start"] = boundary
    for card in cards:
        card["start"] = round(card["start"], 4)
        card["end"] = round(card["end"], 4)
        card["characters_per_second_at_1_1"] = round(
            len(card["text"]) * 1.1 / (card["end"] - card["start"]), 2
        )
    return cards


def main():
    import timeline as tl

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.raw.read_text())
    manifest = json.loads(tl.MANIFEST.read_text())
    for ep in manifest["episodes"]:
        for source in ep["scenes"]:
            measured = data["scenes"][source["id"]]
            measured["captions"] = cards_for_scene(source, measured, tl.caption_cards)
            if any(len(tl.wrap(c["text"])) > 2 for c in measured["captions"]):
                raise ValueError("Caption exceeds two lines")
    args.output.write_text(json.dumps(data, indent=1) + "\n")
    print("Prepared", len(data["scenes"]), "scenes; acoustic review still required")


if __name__ == "__main__":
    main()
