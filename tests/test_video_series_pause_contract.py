"""Final-AAC pause contract and limiter deadband on synthetic frame-exact signals."""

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
    (f,) = m["flipped_frames"]
    assert f["wav_minus_gate_dB"] == pytest.approx(0.02, abs=0.005)
    assert f["aac_minus_gate_dB"] == pytest.approx(-0.48, abs=0.005)
    assert m["shift_s"] == pytest.approx(0.1)
    assert c["pauses_aac_s"][0] == [1.0, 1.4]  # raw crossing preserved


@pytest.mark.parametrize("ms", [50, 100, 150])
def test_speech_deleted_next_to_a_pause_boundary_is_rejected(ms):
    lv = reference_levels()
    lv[130] -= 0.5  # also the codec-like flip, so the deletion cannot hide behind an accepted move
    lv[140 : 140 + ms // 10] = GATE - 30  # the first ms of the next word removed
    c = contract(lv)
    assert not c["accepted"]
    assert not c["speech_completeness"]["ok"]
    assert not c["moved_boundaries"][0]["gate_marginal"]


@pytest.mark.parametrize("ms", [50, 100, 150])
def test_speech_deleted_before_a_pause_start_is_rejected(ms):
    lv = reference_levels()
    lv[200 - ms // 10 : 200] = GATE - 30  # the last ms of the word before the second pause removed
    c = contract(lv)
    assert not c["accepted"] and not c["speech_completeness"]["ok"]


@pytest.mark.parametrize("frames", [1, 3])
def test_displaced_segment_is_rejected(frames):
    lv = reference_levels()
    shifted = lv.copy()
    shifted[140 + frames :] = lv[140:-frames]  # everything after the breath moved later by 10/30 ms
    shifted[140 : 140 + frames] = GATE - 2.0
    c = contract(shifted)
    assert not c["accepted"] and not c["speech_completeness"]["ok"]


@pytest.mark.parametrize("db", [3.0, 6.0])
def test_speech_attenuated_near_a_boundary_is_rejected(db):
    lv = reference_levels()
    lv[130] -= 0.5
    lv[140:160] -= db  # the word after the pause made 3 or 6 dB quieter
    c = contract(lv)
    assert not c["accepted"] and not c["speech_completeness"]["ok"]


def test_pause_removed_is_rejected():
    lv = reference_levels()
    lv[200:240] = GATE + 20.0  # the second pause filled with speech
    c = contract(lv)
    assert not c["pause_count_equal"] and not c["accepted"]


def test_contract_constants_are_frozen():
    """Fixed before the Episode 1 export from Episodes 1-3 measurements; must not be re-tuned."""
    import audio_master as AM

    assert (AM.GATE_MARGIN_DB, AM.CODEC_LEVEL_DB, AM.SPEECH_DB, AM.SPEECH_FLOOR_DB) == (
        1.0,
        1.5,
        6.0,
        3.0,
    )
    assert (AM.PAUSE_TOL_S, AM.AAC_PAUSE_TOL_S, AM.CEILING_DBTP) == (0.02, 0.05, -1.5)
    assert (AM.MIN_PAUSE_FRAMES, AM.NEAR_MIN_EXTRA_FRAMES) == (25, 1)


def test_flip_far_from_gate_is_rejected():
    import audio_master as AM

    lv = reference_levels()
    lv[130] = GATE + 3.0  # clearly above the gate in the reference
    ref = track(lv)
    test = lv.copy()
    test[130] = GATE - 0.5  # dropped by 3.5 dB
    c = AM.explain_pause_moves(ref, track(test), GATE, AM.pauses(ref, GATE))
    assert not c["accepted"] and not c["moved_boundaries"][0]["gate_marginal"]


def test_pause_inserted_is_rejected():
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


def minimum_pause_levels():
    """A 250 ms pause with one gate-marginal onset frame and a separate ordinary pause."""
    levels = np.full(300, GATE + 20.0)
    levels[100:125] = GATE - 30.0
    levels[100] = GATE - 0.001
    levels[200:240] = GATE - 30.0
    return levels


def minimum_contract(reference, observed):
    import audio_master as AM

    wav = track(reference)
    return AM.explain_pause_moves(wav, track(observed), GATE, AM.pauses(wav, GATE))


def test_codec_minimum_duration_crossing_keeps_raw_counts_and_evidence():
    reference = minimum_pause_levels()
    observed = reference.copy()
    observed[100] = GATE + 0.23
    result = minimum_contract(reference, observed)
    assert result["accepted"]
    assert not result["pause_count_equal"]
    assert result["speech_completeness"]["ok"]
    assert result["pauses_aac_s"] == [[2.0, 2.4]]
    assert len(result["pause_count_changes"]) == 1
    crossing = result["pause_count_changes"][0]
    assert crossing["interval_s"] == [1.0, 1.25]
    assert crossing["present_in"] == "reference"
    assert crossing["longest_quiet_run_other_frames"] == 24
    assert crossing["other_quiet_run_s"] == [1.01, 1.25]
    assert crossing["flipped_frames"]


@pytest.mark.parametrize(
    "damage",
    [
        "removed",
        "cut30",
        "cut50",
        "not_minimum",
        "far_gate",
        "attenuated",
        "displaced",
        "other_pause_removed",
    ],
)
def test_minimum_duration_exception_rejects_actual_damage(damage):
    reference = minimum_pause_levels()
    observed = reference.copy()
    observed[100] = GATE + 0.23
    if damage == "removed":
        observed[100:125] = GATE + 20
    elif damage in {"cut30", "cut50"}:
        observed[100 : 100 + int(damage[3:]) // 10] = GATE + 20
    elif damage == "not_minimum":
        reference[100:130] = GATE - 30
        reference[100:106] = GATE - 0.001
        observed = reference.copy()
        observed[100:106] = GATE + 0.23
    elif damage == "far_gate":
        reference[100] = GATE - 3
        observed[100] = GATE + 0.5
    elif damage == "attenuated":
        observed[125:140] -= 3
    elif damage == "displaced":
        observed[125] = GATE - 30
    elif damage == "other_pause_removed":
        observed[200:240] = GATE + 20
    result = minimum_contract(reference, observed)
    assert not result["accepted"], damage


def test_new_minimum_pause_cannot_hide_removed_breath():
    reference = minimum_pause_levels()
    reference[100:125] = GATE + 2
    observed = reference.copy()
    observed[100:125] = GATE - 0.001
    assert not minimum_contract(reference, observed)["accepted"]


def test_codec_minimum_duration_crossing_is_symmetric():
    observed = minimum_pause_levels()
    reference = observed.copy()
    reference[100] = GATE + 0.23
    result = minimum_contract(reference, observed)
    assert result["accepted"]
    assert not result["pause_count_equal"]
    assert result["pauses_reference_s"] == [[2.0, 2.4]]
    assert result["pauses_aac_s"] == [[1.0, 1.25], [2.0, 2.4]]
    assert len(result["pause_count_changes"]) == 1
