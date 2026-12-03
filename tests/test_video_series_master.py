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


def _one_clip_master(AM, out, monkeypatch=None, fail_first=False):
    clip = OLD / json.loads((OLD / "manifest.json").read_text())["clips"][0]["file"]
    n = len(AM.decode(clip))
    slot = ((int(0.7 * AM.SR) + n + AM.SR) // 800 + 1) * 800
    if fail_first:
        real = AM.verify_segments
        calls = {"n": 0}

        def forced(*a, **kw):  # the first (deadband 0) PCM verification reports a pause failure
            out_ = real(*a, **kw)
            calls["n"] += 1
            if calls["n"] == 1:
                out_["checks"]["pauses_within_tolerance"] = False
                out_["clips"][0]["pauses_within_tolerance"] = False
            return out_

        monkeypatch.setattr(AM, "verify_segments", forced)
    return AM.master([clip], [0.7], [0.0], out, -18.0, scene_samples=[slot])


def test_deadband_retry_only_after_a_strict_pcm_pause_failure(monkeypatch, tmp_path):
    import audio_master as AM

    rep = _one_clip_master(AM, tmp_path / "a.wav", monkeypatch, fail_first=True)
    assert rep["limiter_deadband_dB"] == AM.DEADBAND_DB
    assert [p["deadband_dB"] for p in rep["limiter_passes"]][0] == 0.0
    assert rep["limiter_passes"][-1]["deadband_dB"] == AM.DEADBAND_DB
    first = rep["first_pass_without_deadband"]
    assert first["checks"]["pauses_within_tolerance"] is False
    assert first["clips"][0]["pauses_within_tolerance"] is False
    assert "pause_intervals_s" in first["clips"][0]
    assert "max_pause_boundary_shift_s" in first["clips"][0]
    assert rep["pause_failures_without_deadband"] == [first["clips"][0]["file"]]


def test_no_failure_means_no_deadband_and_identical_bytes(monkeypatch, tmp_path):
    import audio_master as AM

    rep = _one_clip_master(AM, tmp_path / "a.wav")
    assert rep["limiter_deadband_dB"] == 0.0 and "first_pass_without_deadband" not in rep
    assert all(p["deadband_dB"] == 0.0 for p in rep["limiter_passes"])
    monkeypatch.setattr(AM, "DEADBAND_DB", 0.0)  # a limiter that never has a deadband
    _one_clip_master(AM, tmp_path / "b.wav")
    assert (tmp_path / "a.wav").read_bytes() == (tmp_path / "b.wav").read_bytes()


def test_activity_fractions_follow_the_applied_gain():
    import audio_master as AM
    import numpy as np

    t = np.arange(AM.SR) / AM.SR
    x = 0.3 * np.sin(2 * np.pi * 440 * t)
    x[12000:12480] *= 3.5
    for db in (0.0, 0.05):
        y, frac, _ = AM.true_peak_limit(x, deadband_db=db)
        applied = np.ones_like(x)
        nz = x != 0
        applied[nz] = y[nz] / x[nz]
        assert frac[0] == pytest.approx(float((applied < 0.999).mean()), abs=1e-4)
    assert AM.true_peak_limit(x, deadband_db=0.05)[1][2:] == AM.true_peak_limit(x)[1][2:]
