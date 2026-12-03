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
from caption_alignment import (  # noqa: E402
    file_sha256,
    load_scene_alignment,
    normalized_words,
    validate_processed_audio,
)
from episode import frame_indices  # noqa: E402
from verify_caption_alignment import verify  # noqa: E402
from verify_caption_pixels import compare_band  # noqa: E402
from verify_rendered_captions import audit_episode, check_capture_plan  # noqa: E402


def test_final_audio_copy_cannot_request_heuristic_captions(monkeypatch):
    import episode

    class StopBeforeRendering(Exception):
        pass

    def checked_timeline(_n, *, aligned):
        assert aligned, "A final audio-copy export must still use measured speech alignment"
        raise StopBeforeRendering

    monkeypatch.setattr(episode.TL, "episode", checked_timeline)
    monkeypatch.setattr(sys, "argv", ["episode.py", "1", "--tempo", "1", "--audio-from", "old.mp4"])
    with pytest.raises(StopBeforeRendering):
        episode.main()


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


def test_decoded_pixel_check_rejects_missing_or_wrong_caption():
    expected = np.full((30, 80), 40, dtype=np.uint8)
    expected[8:21, 10:60:3] = 235
    wrong = np.full_like(expected, 40)
    wrong[8:21, 11:62:3] = 235
    actual = np.minimum(expected.astype(np.int16) + 1, 255).astype(np.uint8)
    assert compare_band(actual, expected, wrong)["correct_band_visible"]
    assert not compare_band(wrong, expected, wrong)["correct_band_visible"]
    assert not compare_band(np.full_like(expected, 40), expected, wrong)["correct_band_visible"]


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


@pytest.mark.parametrize("fault", [None, "wav", "alignment", "measurement", "failed", "uncovered"])
def test_mastering_rejects_unmeasured_or_stale_processed_audio(tmp_path, fault):
    docs = tmp_path / "docs"
    series = docs / "media/series"
    evidence = docs / "evidence/video-series/caption-alignment"
    series.mkdir(parents=True)
    evidence.mkdir(parents=True)
    manifest = series / "narration-manifest.json"
    manifest.write_text("{}")
    alignment = series / "caption-alignment.json"
    alignment.write_text("{}")
    wav = tmp_path / "tempo.wav"
    wav.write_bytes(b"measured accelerated audio")
    measurement = evidence / "accelerated-word-measurements.json"
    measurement.write_text(
        json.dumps(
            {"playback_speed": 1.1, "scenes": {"scene": {"source_audio_sha256": file_sha256(wav)}}}
        )
    )
    verification = {
        "passed": True,
        "alignment_sha256": file_sha256(alignment),
        "accelerated_alignment_sha256": file_sha256(measurement),
        "manifest_sha256": file_sha256(manifest),
        "scenes": [
            {
                "scene": "scene",
                "all_spoken_words_covered": True,
                "accelerated_audio_sha256": file_sha256(wav),
            }
        ],
    }
    if fault == "wav":
        wav.write_bytes(b"regenerated unmeasured audio")
    elif fault == "alignment":
        alignment.write_text("{} ")
    elif fault == "measurement":
        measurement.write_text(measurement.read_text() + " ")
    elif fault == "failed":
        verification["passed"] = False
    elif fault == "uncovered":
        verification["scenes"][0]["all_spoken_words_covered"] = False
    (evidence / "verification.json").write_text(json.dumps(verification))
    if fault is None:
        assert validate_processed_audio("scene", wav, manifest)["playback_speed"] == 1.1
    else:
        with pytest.raises(ValueError):
            validate_processed_audio("scene", wav, manifest)


@pytest.mark.parametrize("fault", [None, "wrong_audio_origin", "missing_sampled_cue"])
def test_render_audit_uses_actual_assembled_audio_origin_and_capture_plan(tmp_path, fault):
    import hashlib

    docs = tmp_path / "docs/media/series"
    docs.mkdir(parents=True)
    evidence = tmp_path / "docs/evidence/video-series/caption-alignment"
    evidence.mkdir(parents=True)
    build = tmp_path / "scripts/video_series/build/e1"
    build.mkdir(parents=True)
    media = tmp_path / "media/series"
    media.mkdir(parents=True)
    video = media / "episode-1.mp4"
    video.write_bytes(b"synthetic media identity; not a rendered video")
    alignment = {
        "manifest_sha256": "manifest",
        "scenes": {
            "scene": {
                "captions": [
                    {"text": "A", "start": 0.0, "end": 0.5, "word_start": 0, "word_end": 1}
                ]
            }
        },
    }
    (docs / "caption-alignment.json").write_text(json.dumps(alignment))
    (evidence / "accelerated-word-measurements.json").write_text(
        json.dumps({"scenes": {"scene": {"words": [{"text": "A", "start": 0.1, "end": 0.3}]}}})
    )
    captions = [[0.6364, 1.0909, "A"]]
    html = f"const CAPS = {json.dumps(captions)}; const CAM = [];"
    (build / "scene.html").write_text(html)
    digest = hashlib.sha256(html.encode()).hexdigest()
    cache = tmp_path / "cache"
    folder = cache / "series-frames" / f"scene-{digest[:12]}"
    folder.mkdir(parents=True)
    frames = [0, 19 if fault == "missing_sampled_cue" else 20, 33]
    plan = [[i / 30, f"frame{i}.png"] for i in frames]
    for _, name in plan:
        (folder / name).write_bytes(b"synthetic capture identity; not an image")
    (folder / "plan.json").write_text(json.dumps(plan))
    (docs / "episode-1.render.json").write_text(
        json.dumps(
            {
                "preview": False,
                "tempo": 1.1,
                "narration_manifest_sha256": "manifest",
                "caption_alignment_sha256": file_sha256(docs / "caption-alignment.json"),
                "caption_timing": ["word_alignment"],
                "file": video.name,
                "sha256": file_sha256(video),
                "scenes": [
                    {
                        "id": "scene",
                        "html_sha256": digest,
                        "captured_frames": 3,
                        "output_frames": 60,
                    }
                ],
            }
        )
    )
    (docs / "episode-1.audio.json").write_text(
        json.dumps(
            {
                "media_sha256": file_sha256(video),
                "final_aac": {
                    "alignment_lag_samples": 0,
                    "checks": {"complete": True, "clip_spread": 0.0},
                },
                "clips": [
                    {"scene": "scene", "start_s": 0.3 if fault == "wrong_audio_origin" else 0.6364}
                ],
            }
        )
    )
    if fault is None:
        assert audit_episode(1, tmp_path, media.parent, cache)["passed"]
    else:
        with pytest.raises(ValueError):
            audit_episode(1, tmp_path, media.parent, cache)


@pytest.mark.parametrize(
    "damage",
    [None, "missing_gate", "unaccepted_clip", "missing_rows", "unaccepted_row", "wrong_count"],
)
def test_final_aac_count_diagnostic_requires_complete_narrow_proof(damage):
    from verify_rendered_captions import check_pause_count_evidence

    row = {"near_minimum_gate_marginal": True}
    proof = {"pause_count_equal": False, "accepted": True, "pause_count_changes": [row]}
    evidence = {
        "raw_pause_counts_equal": False,
        "checks": {
            "pause_counts_equal_or_near_minimum": True,
            "pauses_within_tolerance_or_gate_marginal": True,
            "speech_frames_complete": True,
        },
        "accepted_near_minimum_pause_changes": 1,
    }
    if damage == "missing_gate":
        del evidence["checks"]["speech_frames_complete"]
    elif damage == "unaccepted_clip":
        proof["accepted"] = False
    elif damage == "missing_rows":
        proof["pause_count_changes"] = []
    elif damage == "unaccepted_row":
        row["near_minimum_gate_marginal"] = False
    elif damage == "wrong_count":
        evidence["accepted_near_minimum_pause_changes"] = 2
    if damage:
        with pytest.raises(ValueError):
            check_pause_count_evidence(evidence, [{"final_aac_pause_contract": proof}])
    else:
        check_pause_count_evidence(evidence, [{"final_aac_pause_contract": proof}])
