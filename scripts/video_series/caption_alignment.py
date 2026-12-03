"""Load speech-aligned captions in original (unaccelerated) clip seconds.

The alignment is a saved acoustic measurement, not character-proportional timing.
The producer must explicitly apply its playback-speed transform to these times.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

CORRECTIONS = (
    Path(__file__).resolve().parents[2] / "docs/media/series/transcription-corrections.json"
)


def corrected_scene(scene: dict) -> dict:
    """Apply recorded speech variants to alignment/captions, not the TTS manifest."""
    out = copy.deepcopy(scene)
    if not CORRECTIONS.is_file():
        return out
    for correction in json.loads(CORRECTIONS.read_text())["corrections"]:
        if correction["scene_id"] != scene["id"]:
            continue
        beat = out["beats"][correction["beat_index"]]
        for key in ("caption", "say"):
            if beat.get(key):
                if beat[key].count(correction["original"]) != 1:
                    raise ValueError("Speech correction no longer matches its source")
                beat[key] = beat[key].replace(correction["original"], correction["spoken"])
    return out


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_words(text: str) -> list[str]:
    """Documented pronunciation normalization shared by speech and displayed captions."""
    units = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    small = units + [
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

    def number(match: re.Match) -> str:
        raw = match.group()
        # The released e2-result recording reads these decimal tails as integers.
        # Their displayed numerical values stay unchanged.
        if raw == "0.70":
            return "zero point seventy"
        if raw == "0.51":
            return "zero point fifty one"
        if "." in raw:
            whole, fraction = raw.split(".")
            return number_int(int(whole)) + " point " + " ".join(units[int(x)] for x in fraction)
        return number_int(int(raw))

    def number_int(value: int) -> str:
        if value < 20:
            return small[value]
        if value < 100:
            return tens[value // 10] + (" " + units[value % 10] if value % 10 else "")
        raise ValueError(f"Unreviewed number pronunciation: {value}")

    text = text.replace("’", "'").replace("_", " ")
    text = re.sub(r"\bS1\b", "S one", text)
    for abbreviation in ["CNP", "MFGP", "IVR", "MLP", "BLL", "LF", "HF", "GP", "API"]:
        text = re.sub(rf"\b{abbreviation}\b", " ".join(abbreviation), text)
    text = re.sub(r"\d+(?:\.\d+)?", number, text)
    return re.findall(r"[A-Z]+(?:'[A-Z]+)*", text.upper())


def load_scene_alignment(sc_id: str, audio_path: Path, manifest_path: Path) -> dict:
    """Return a verified scene alignment in original clip seconds.

    ``beats`` is a list of {start, end}; ``captions`` contains {text, start, end,
    word_start, word_end}, with word_end exclusive. ``words`` contains actual
    acoustic CTC locations. Missing/stale/unreviewed alignments fail closed.
    """
    manifest_path, audio_path = Path(manifest_path), Path(audio_path)
    path = manifest_path.with_name("caption-alignment.json")
    data = json.loads(path.read_text())
    if data["schema_version"] != 1:
        raise ValueError("Unsupported speech alignment schema")
    if data["manifest_sha256"] != file_sha256(manifest_path):
        raise ValueError("Speech alignment belongs to a different narration manifest")
    if "corrections_sha256" in data and data["corrections_sha256"] != file_sha256(CORRECTIONS):
        raise ValueError("Speech alignment belongs to different transcription corrections")
    scene = data["scenes"][sc_id]
    if scene["source_audio_sha256"] != file_sha256(audio_path):
        raise ValueError(f"{sc_id}: speech alignment belongs to a different audio file")
    if scene["status"] != "verified":
        raise ValueError(f"{sc_id}: speech alignment still needs acoustic review")
    words = scene["words"]
    manifest = json.loads(manifest_path.read_text())
    source_scene = corrected_scene(
        next(s for ep in manifest["episodes"] for s in ep["scenes"] if s["id"] == sc_id)
    )
    expected = [
        w
        for beat in source_scene["beats"]
        for w in normalized_words(beat.get("say") or beat["caption"])
    ]
    if [w["text"] for w in words] != expected:
        raise ValueError(f"{sc_id}: alignment omits or changes the narration transcript")
    covered = []
    previous_end = -1.0
    for card in scene["captions"]:
        start, end = card["start"], card["end"]
        if not 0 <= start < end <= scene["duration_s"] + 0.02 or start < previous_end:
            raise ValueError(f"{sc_id}: invalid or overlapping caption interval")
        covered.extend(range(card["word_start"], card["word_end"]))
        selected = words[card["word_start"] : card["word_end"]]
        if normalized_words(card["text"]) != [w["text"] for w in selected]:
            raise ValueError(f"{sc_id}: displayed caption does not cover spoken words")
        if start > selected[0]["start"] or end < selected[-1]["end"]:
            raise ValueError(f"{sc_id}: caption cuts off its spoken words")
        previous_end = end
    if covered != list(range(len(words))):
        raise ValueError(f"{sc_id}: spoken words are omitted or repeated")
    return scene


def validate_processed_audio(sc_id: str, processed_path: Path, manifest_path: Path) -> dict:
    """Bind the WAV about to be mastered to the independently measured accelerated speech.

    The producer calls this before using a tempo-adjusted waveform. Recreating a
    tempo cache with different bytes requires fresh acoustic verification; the
    old successful report cannot silently authorize the replacement.
    """
    manifest_path, processed_path = Path(manifest_path), Path(processed_path)
    alignment_path = manifest_path.with_name("caption-alignment.json")
    evidence = manifest_path.parents[2] / "evidence/video-series/caption-alignment"
    measurement_path = evidence / "accelerated-word-measurements.json"
    verification_path = evidence / "verification.json"
    verification = json.loads(verification_path.read_text())
    if verification.get("passed") is not True:
        raise ValueError("Accelerated speech verification has not passed")
    for key, path in [
        ("alignment_sha256", alignment_path),
        ("accelerated_alignment_sha256", measurement_path),
        ("manifest_sha256", manifest_path),
    ]:
        if verification.get(key) != file_sha256(path):
            raise ValueError(f"Accelerated speech verification has stale {key}")
    measurement = json.loads(measurement_path.read_text())
    if measurement.get("playback_speed") != 1.1:
        raise ValueError("Accelerated speech measurement is not for 1.1x playback")
    row = next((s for s in verification["scenes"] if s["scene"] == sc_id), None)
    if row is None or row.get("all_spoken_words_covered") is not True:
        raise ValueError(f"{sc_id}: no successful accelerated speech coverage check")
    actual = file_sha256(processed_path)
    expected = measurement["scenes"][sc_id]["source_audio_sha256"]
    if actual != expected or actual != row["accelerated_audio_sha256"]:
        raise ValueError(f"{sc_id}: processed audio differs from the measured waveform")
    return {
        "playback_speed": 1.1,
        "processed_audio_sha256": actual,
        "verification_sha256": file_sha256(verification_path),
        "accelerated_measurements_sha256": file_sha256(measurement_path),
    }
