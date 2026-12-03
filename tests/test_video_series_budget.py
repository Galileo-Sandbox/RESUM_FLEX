"""Reservation arithmetic of the narration plan vs the executor guard, with FAKE ledgers only."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "video_series"))
from budget import PER_REQUEST_USD, historical_reserved, reserved_usd  # noqa: E402

HIST = {"prior_reserved_usd": 0.8, "attempts": [{"status": "completed"}] * 63}  # mirrors $13.40


def series(*reserved):
    return {
        "prior_reserved_usd": historical_reserved(HIST),
        "attempts": [{"reserved_usd": r} for r in reserved],
    }


def test_historical_only_matches_current_projection_base():
    assert reserved_usd(HIST, None) == 13.40
    assert round(13.40 + 27 * PER_REQUEST_USD, 2) == 18.80


def test_series_attempts_are_counted_including_unsent_zero():
    assert reserved_usd(HIST, series(0.2, 0.2, 0.0)) == 13.80


def test_plan_and_executor_guard_agree():
    pytest.importorskip("PIL")
    import tts_execute

    for led in (series(), series(0.2), series(0.2, 0.0, 0.2, 0.2)):
        assert reserved_usd(HIST, led) == round(tts_execute.reserved_total(led), 2)


def test_changed_historical_ledger_is_rejected():
    led = series(0.2)
    led["prior_reserved_usd"] = 12.0
    with pytest.raises(AssertionError):
        reserved_usd(HIST, led)
