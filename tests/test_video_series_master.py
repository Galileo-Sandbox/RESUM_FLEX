"""Episode mastering on tracked historical clips with fake scene slots (no new audio)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "video_series"))
OLD = REPO / "docs" / "media" / "framework-audio"

pytest.importorskip("scipy")


@pytest.fixture(scope="module")
def mastered(tmp_path_factory):
    import audio_master as AM

    clips = [OLD / c["file"] for c in json.loads((OLD / "manifest.json").read_text())["clips"][:3]]
    leads = [1.6, 0.7, 0.7]
    spf = AM.SR // 30
    # fake frame-quantized scene slots: lead + clip + about 1 s, rounded up to whole frames
    slots = []
    for p, lead in zip(clips, leads, strict=True):
        n = len(AM.decode(p))
        slots.append(((int(round(lead * AM.SR)) + n + AM.SR) // spf + 1) * spf)
    out = tmp_path_factory.mktemp("m") / "track.wav"
    rep = AM.master(clips, leads, [0.0] * 3, out, -18.0, scene_samples=slots)
    return AM, clips, leads, slots, out, rep


def test_whole_clips_keep_exact_positions(mastered):
    AM, clips, leads, slots, out, rep = mastered
    assert rep["samples"] == sum(slots)
    starts = [c["start_sample"] for c in rep["clips"]]
    assert starts == [sum(slots[:k]) + int(round(leads[k] * AM.SR)) for k in range(3)]
    assert all(c["tail_samples"] >= 0 for c in rep["clips"])


def test_limited_wav_checks_pass(mastered):
    rep = mastered[5]
    assert all(v is not False for v in rep["checks"].values()), rep["checks"]


def test_final_aac_checks(mastered, tmp_path):
    AM, _, _, _, out, rep = mastered
    m4a = tmp_path / "final.m4a"
    subprocess.run(
        [
            AM.ffbin("ffmpeg"),
            "-v",
            "error",
            "-y",
            "-i",
            str(out),
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            str(m4a),
        ],
        check=True,
    )
    fin = AM.verify_final_media(m4a, rep, -18.0, out)
    assert fin["alignment_lag_samples"] == 0
    assert all(v is not False for v in fin["checks"].values()), fin["checks"]


def test_slot_too_short_is_refused(tmp_path):
    import audio_master as AM

    clip = OLD / json.loads((OLD / "manifest.json").read_text())["clips"][0]["file"]
    with pytest.raises(SystemExit):
        AM.master([clip], [0.7], [0.0], tmp_path / "x.wav", -18.0, scene_samples=[AM.SR])


def test_receipt_binds_source_bytes_and_pause_stages(mastered, tmp_path):
    import hashlib

    import episode

    AM, clips, _, slots, out, rep = mastered
    m4a = tmp_path / "final.m4a"
    subprocess.run(
        [
            AM.ffbin("ffmpeg"),
            "-v",
            "error",
            "-y",
            "-i",
            str(out),
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            str(m4a),
        ],
        check=True,
    )
    fin = AM.verify_final_media(m4a, rep, -18.0, out)
    parts = [
        ({"id": f"fake-{k}", "audio": str(p)}, s / AM.SR)
        for k, (p, s) in enumerate(zip(clips, slots, strict=True))
    ]
    rows = episode.receipt_clips(parts, rep, fin)
    for row, p in zip(rows, clips, strict=True):
        assert row["source_audio_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        assert row["request_sha256"] == p.stem != row["source_audio_sha256"]
        assert row["pauses_unchanged_after_gain"] is True
        assert row["pauses_within_20ms_limited_wav"] is True
        assert row["pauses_within_50ms_final_aac"] is True
    assert rep["checks"]["pauses_unchanged_after_gain"] is True
    assert "20 ms" in episode.PAUSE_TOLERANCE_NOTE and "50 ms" in episode.PAUSE_TOLERANCE_NOTE
