"""Verify an existing episode's audio before and after a video-only correction."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_source(
    source: Path,
    render_receipt: Path,
    audio_receipt: Path,
    *,
    episode: int,
    manifest_sha256: str,
    length_s: float,
) -> dict:
    """Refuse a copy unless both saved receipts bind this verified episode's exact bytes."""
    render = json.loads(render_receipt.read_text())
    audio = json.loads(audio_receipt.read_text())
    digest = file_sha256(source)
    valid = (
        render.get("episode") == audio.get("episode") == episode
        and render.get("preview") is False
        and audio.get("final") is True
        and render.get("sha256") == audio.get("media_sha256") == digest
        and render.get("file") == audio.get("media")
        and Path(render.get("file", "")).name == source.name
        and render.get("narration_manifest_sha256")
        == audio.get("narration_manifest_sha256")
        == manifest_sha256
        and abs(float(render.get("length_s", -1)) - length_s) <= 0.001
    )
    if not valid:
        raise ValueError("Audio-copy source does not match its verified episode receipts")
    groups = (
        audio.get("mastering_checks", {}),
        audio.get("limited_wav", {}).get("checks", {}),
        audio.get("final_aac", {}).get("checks", {}),
    )
    for checks in groups:
        if (
            not checks
            or checks.get("duration_samples_ok") is not True
            or checks.get("true_peak_ok") is not True
            or any(value is False for value in checks.values())
        ):
            raise ValueError("Audio-copy source has missing or failed audio checks")
    return {
        "source_sha256": digest,
        "render_receipt_sha256": file_sha256(render_receipt),
        "audio_receipt_sha256": file_sha256(audio_receipt),
        "episode": episode,
        "narration_manifest_sha256": manifest_sha256,
        "length_s": length_s,
    }


def packet_sha256(path: Path, ffmpeg: str) -> str:
    result = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-c",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    prefix, separator, digest = result.stdout.strip().partition("=")
    if prefix != "SHA256" or not separator or len(digest) != 64:
        raise ValueError("Cannot verify copied audio packet hash")
    return digest


def verify_copy(source: Path, candidate: Path, proof: dict, *, ffmpeg: str) -> dict:
    """Check the unchanged source and copied AAC packets before atomic publication."""
    if file_sha256(source) != proof["source_sha256"]:
        raise ValueError("Audio-copy source changed after receipt verification")
    before = packet_sha256(source, ffmpeg)
    after = packet_sha256(candidate, ffmpeg)
    if before != after:
        raise ValueError("Copied audio packets differ from the verified source")
    return {**proof, "audio_packet_sha256": after, "audio_packets_unchanged": True}
