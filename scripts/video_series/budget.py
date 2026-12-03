"""Reservation arithmetic shared by the narration plan and the executor guard.

reserved = historical prior + $0.20 per historical attempt
             (docs/media/framework-audio/cost-ledger.json)
         + each series attempt's own reserved_usd
             (media_root/series-audio/cost-ledger.json; $0.20 unless recorded otherwise,
             e.g. $0.00 for a credential-format rejection that sent nothing)
Used by audio_plan.py; tts_execute.reserved_total() applies the same rule (tested to agree).
Pure functions; no file access.
"""

from __future__ import annotations

PER_REQUEST_USD = 0.20


def historical_reserved(historical: dict) -> float:
    return historical["prior_reserved_usd"] + PER_REQUEST_USD * len(historical["attempts"])


def reserved_usd(historical: dict, series: dict | None) -> float:
    total = historical_reserved(historical)
    if series:
        assert abs(series["prior_reserved_usd"] - total) < 1e-9, "historical ledger changed"
        total += sum(a.get("reserved_usd", PER_REQUEST_USD) for a in series["attempts"])
    return round(total, 2)
