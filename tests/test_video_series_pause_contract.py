"""Final-AAC pause contract and limiter deadband on synthetic frame-exact signals (no audio files)."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "video_series"))

pytest.importorskip("scipy")

GATE = -40.0  # dBFS
F = 240  # samples per 10 ms frame at 24 kHz


def track(levels_db):
    """Signal whose 10 ms frames have exactly the given RMS levels (seeded noise)."""
    rng = np.random.default_rng(np.random.SeedSequence([7, len(levels_db)]))
    out = []
    for lv in levels_db:
        x = rng.standard_normal(F)
        out.append(x / np.sqrt((x**2).mean()) * 10 ** (lv / 20))
    return np.concatenate(out)


def reference_levels():
    """Speech 0-1.0 s, pause 1.0-1.30 s, a breath frame 0.02 dB above the gate at 1.30 s, quiet to
    1.40 s, speech 1.40-2.0 s, pause 2.0-2.4 s, speech to 3.0 s."""
    lv = np.full(300, GATE + 20.0)
    lv[100:130] = GATE - 30
    lv[130] = GATE + 0.02
    lv[131:140] = GATE - 2.0
    lv[200:240] = GATE - 30
    return lv


def contract(test_levels):
    import audio_master as AM

    ref = track(reference_levels())
    ref_pauses = AM.pauses(ref, GATE)
    assert ref_pauses == [(1.0, 1.3), (2.0, 2.4)]
    return AM.explain_pause_moves(ref, track(test_levels), GATE, ref_pauses)


def test_unchanged_audio_has_no_moves():
    c = contract(reference_levels())
    assert c["accepted"] and c["moved_boundaries"] == [] and c["speech_completeness"]["ok"]


def test_gate_marginal_breath_lowered_by_codec_is_accepted_and_recorded():
    lv = reference_levels()
    lv[130] -= 0.5  # codec lowers the quiet breath below the gate: the pause now ends at 1.40 s
    c = contract(lv)
    assert c["accepted"]
    (m,) = c["moved_boundaries"]
    assert (m["boundary"], m["reference_s"], m["aac_s"]) == ("end", 1.3, 1.4)
    assert [f["t_s"] for f in m["flipped_frames"]] == [1.3]
    assert m["speech_edge_wav_s"] == m["speech_edge_aac_s"] == 1.4
    assert c["pauses_aac_s"][0] == [1.0, 1.4]  # raw crossing preserved


def test_trimmed_speech_is_rejected():
    lv = reference_levels()
    lv[130] -= 0.5
    lv[140:150] = GATE - 30  # the first 100 ms of the next word removed
    c = contract(lv)
    assert not c["accepted"]
    assert not c["speech_completeness"]["ok"]
    assert not c["moved_boundaries"][0]["gate_marginal"]


def test_flip_far_from_gate_is_rejected():
    import audio_master as AM

    lv = reference_levels()
    lv[130] = GATE + 3.0  # clearly above the gate in the reference
    ref = track(lv)
    test = lv.copy()
    test[130] = GATE - 0.5  # dropped by 3.5 dB
    c = AM.explain_pause_moves(ref, track(test), GATE, AM.pauses(ref, GATE))
    assert not c["accepted"] and not c["moved_boundaries"][0]["gate_marginal"]


def test_changed_pause_count_is_rejected():
    lv = reference_levels()
    lv[260:290] = GATE - 30  # a new pause inside speech
    c = contract(lv)
    assert not c["pause_count_equal"] and not c["accepted"]


def test_deadband_only_skips_small_reductions():
    import audio_master as AM

    t = np.arange(AM.SR) / AM.SR
    x = 0.3 * np.sin(2 * np.pi * 440 * t)
    x[12000:12480] *= 3.5  # one loud burst well above the -2 dBTP limiter threshold
    y0, _, _ = AM.true_peak_limit(x)
    y1, _, _ = AM.true_peak_limit(x, deadband_db=0.05)
    changed0, changed1 = y0 != x, y1 != x
    assert changed1.sum() < changed0.sum()
    assert not (changed1 & ~changed0).any()  # the deadband never touches an untouched sample
    gain = np.abs(y1[changed1] / x[changed1])
    assert (20 * np.log10(gain) <= -0.05 + 1e-9).all()
    assert np.array_equal(y1[~changed1], x[~changed1])
