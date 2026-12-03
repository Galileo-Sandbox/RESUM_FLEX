"""Prevent whole missing subtitles and reject invented or stale speech timings."""

import copy
import json
import sys
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/video_series"))
from align_narration import ctc_path  # noqa: E402
from caption_alignment import file_sha256, load_scene_alignment, normalized_words  # noqa: E402
from episode import frame_indices  # noqa: E402
from verify_caption_alignment import verify  # noqa: E402
from verify_rendered_captions import check_capture_plan  # noqa: E402


def test_static_cover_shows_every_caption_on_every_output_frame():
    # Actual release regression: round(6.480*30)/30 precedes the second cue,
    # so the old static frame cache omitted the entire spoken sentence.
    caps = [[1.6, 6.480, "First"], [6.480, 10.823, "Rare outcomes"], [10.823, 16.754, "Third"]]
    scene = {"length": 18.0, "captions": caps}
    sampled, count = frame_indices("<svg/>", scene)

    def showing(t):
        return next((text for a, b, text in caps if a <= t < b), None)

    for frame in range(count):
        held = sampled[bisect_right(sampled, frame) - 1]
        assert showing(held / 30) == showing(frame / 30), (frame, held)


def test_independent_plan_audit_rejects_the_released_missing_sentence():
    captions = [[1.6, 6.480, "First"], [6.480, 10.823, "Rare outcomes"]]
    old_plan = [[f / 30, f"f{f:05d}.png"] for f in [0, 48, 194, 325]]
    with pytest.raises(ValueError, match="wrong caption"):
        check_capture_plan(captions, old_plan, 360)
    repaired_plan = [[f / 30, f"f{f:05d}.png"] for f in [0, 48, 195, 325]]
    assert check_capture_plan(captions, repaired_plan, 360)


def test_ctc_path_requires_blank_between_repeated_letters():
    # B-O-O-K, two O tokens must not collapse into one acoustic observation.
    observed = [0, 1, 0, 2, 0, 2, 0, 3, 0]
    probs = np.full((len(observed), 4), -20.0)
    probs[np.arange(len(observed)), observed] = 0
    path = ctc_path(probs, [1, 2, 2, 3], 0)
    assert list(path) == [0, 1, 2, 3, 4, 5, 6, 7, 8]


def test_pronunciation_mapping_keeps_numbers_and_acronyms():
    assert normalized_words("S1: CNP at 0.0105") == normalized_words(
        "S one: C N P at zero point zero one zero five"
    )
    assert normalized_words("RESUM_FLEX") == normalized_words("RESUM FLEX")
    assert normalized_words("27 of 32") == normalized_words("twenty-seven of thirty-two")


@pytest.fixture
def alignment_files(tmp_path):
    audio = tmp_path / "voice.mp3"
    audio.write_bytes(b"synthetic audio identity")
    manifest = tmp_path / "narration-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "episodes": [
                    {"scenes": [{"id": "scene", "beats": [{"caption": "A measured word."}]}]}
                ]
            }
        )
    )
    words = [
        {"text": text, "start": start, "end": end, "score": 0.9}
        for text, start, end in [("A", 0.2, 0.3), ("MEASURED", 0.4, 0.8), ("WORD", 0.9, 1.2)]
    ]
    data = {
        "schema_version": 1,
        "manifest_sha256": file_sha256(manifest),
        "scenes": {
            "scene": {
                "source_audio_sha256": file_sha256(audio),
                "status": "verified",
                "duration_s": 1.5,
                "words": words,
                "captions": [
                    {
                        "text": "A measured word.",
                        "start": 0.1,
                        "end": 1.3,
                        "word_start": 0,
                        "word_end": 3,
                    }
                ],
            }
        },
    }
    target = manifest.with_name("caption-alignment.json")
    target.write_text(json.dumps(data))
    return audio, manifest, target, data


def test_valid_acoustic_artifact_loads(alignment_files):
    audio, manifest, _, _ = alignment_files
    assert len(load_scene_alignment("scene", audio, manifest)["words"]) == 3


@pytest.mark.parametrize("fault", ["source", "manifest", "review", "omit", "crop", "change"])
def test_release_rejects_uncovered_or_stale_speech(alignment_files, fault):
    audio, manifest, target, original = alignment_files
    data = copy.deepcopy(original)
    scene = data["scenes"]["scene"]
    if fault == "source":
        audio.write_bytes(b"another voice")
    elif fault == "manifest":
        manifest.write_text(manifest.read_text() + " ")
    elif fault == "review":
        scene["status"] = "needs_review"
    elif fault == "omit":
        scene["captions"][0]["word_end"] = 2
    elif fault == "crop":
        scene["captions"][0]["end"] = 0.95
    elif fault == "change":
        scene["words"].pop()
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_scene_alignment("scene", audio, manifest)


@pytest.mark.parametrize(
    "fault", [None, "late_caption", "early_end", "wrong_speed", "shifted_audio"]
)
def test_actual_accelerated_speech_must_fit_caption_windows(alignment_files, fault):
    audio, manifest_path, _, data = alignment_files
    scene = data["scenes"]["scene"]
    scene["source_audio_file"] = audio.name
    scene["captions"][0]["characters_per_second_at_1_1"] = 12.0
    fast_file = audio.parent / (file_sha256(audio)[:16] + "-x1.1.wav")
    fast_file.write_bytes(b"separately measured accelerated waveform")
    fast_scene = copy.deepcopy(scene)
    fast_scene["source_audio_sha256"] = file_sha256(fast_file)
    for word in fast_scene["words"]:
        word["start"] /= 1.1
        word["end"] /= 1.1
    fast = {
        "manifest_sha256": data["manifest_sha256"],
        "playback_speed": 1.1,
        "scenes": {"scene": fast_scene},
    }
    if fault == "late_caption":
        scene["captions"][0]["start"] = 0.25
    elif fault == "early_end":
        scene["captions"][0]["end"] = 1.1
    elif fault == "wrong_speed":
        fast["playback_speed"] = 1.0
    elif fault == "shifted_audio":
        fast_scene["words"][0]["start"] += 0.5
    args = (
        data,
        fast,
        json.loads(manifest_path.read_text()),
        audio.parent,
        audio.parent,
        lambda text: [text],
    )
    if fault is None:
        assert verify(*args)["passed"]
    else:
        with pytest.raises(ValueError):
            verify(*args)
