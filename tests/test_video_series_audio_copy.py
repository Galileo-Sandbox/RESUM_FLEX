"""A video-only correction must inherit audio from a verified matching episode."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/video_series"))
import audio_copy  # noqa: E402


@pytest.fixture
def verified(tmp_path):
    source = tmp_path / "episode-1.mp4"
    source.write_bytes(b"fake previously verified media")
    digest = audio_copy.file_sha256(source)
    manifest = "a" * 64
    checks = {"duration_samples_ok": True, "true_peak_ok": True}
    render = {
        "episode": 1,
        "preview": False,
        "file": "media_root/series/episode-1.mp4",
        "sha256": digest,
        "narration_manifest_sha256": manifest,
        "length_s": 351.2,
    }
    audio = {
        "episode": 1,
        "final": True,
        "media": render["file"],
        "media_sha256": digest,
        "narration_manifest_sha256": manifest,
        "mastering_checks": checks,
        "limited_wav": {"checks": checks},
        "final_aac": {"checks": checks},
    }
    rp, ap = tmp_path / "render.json", tmp_path / "audio.json"
    rp.write_text(json.dumps(render))
    ap.write_text(json.dumps(audio))
    return source, rp, ap, manifest


def validate(fixture):
    source, rp, ap, manifest = fixture
    return audio_copy.validate_source(
        source,
        rp,
        ap,
        episode=1,
        manifest_sha256=manifest,
        length_s=351.2,
    )


def test_verified_source_is_bound_to_exact_files(verified):
    proof = validate(verified)
    assert proof["source_sha256"] == audio_copy.file_sha256(verified[0])
    assert proof["audio_receipt_sha256"] == audio_copy.file_sha256(verified[2])


@pytest.mark.parametrize(
    "which,key,value",
    [
        (1, "episode", 2),
        (1, "preview", True),
        (1, "sha256", "0" * 64),
        (1, "file", "media_root/series/another.mp4"),
        (1, "length_s", 1.0),
        (2, "final", False),
        (2, "narration_manifest_sha256", "0" * 64),
        (2, "mastering_checks", {}),
        (2, "final_aac", {"checks": {"duration_samples_ok": True, "true_peak_ok": False}}),
    ],
)
def test_wrong_or_failed_receipts_are_rejected(verified, which, key, value):
    path = verified[which]
    data = json.loads(path.read_text())
    data[key] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        validate(verified)


def test_copy_cannot_change_audio(verified, tmp_path, monkeypatch):
    proof = validate(verified)
    candidate = tmp_path / "candidate.mp4"
    candidate.write_bytes(b"fake changed video")
    monkeypatch.setattr(audio_copy, "packet_sha256", lambda path, ffmpeg: "a" * 64)
    result = audio_copy.verify_copy(verified[0], candidate, proof, ffmpeg="unused")
    assert result["audio_packets_unchanged"] is True
    monkeypatch.setattr(audio_copy, "packet_sha256", lambda path, ffmpeg: path.name)
    with pytest.raises(ValueError, match="packets differ"):
        audio_copy.verify_copy(verified[0], candidate, proof, ffmpeg="unused")
    verified[0].write_bytes(b"source changed")
    with pytest.raises(ValueError, match="changed after"):
        audio_copy.verify_copy(verified[0], candidate, proof, ffmpeg="unused")
