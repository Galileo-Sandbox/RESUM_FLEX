"""The adopted series narration voice: docs/media/series/audio-profile.json.

The series uses the calm profile; the historical single movie keeps its own voice identity
(scripts/render_framework_overview.py VOICE), which is not modified. Every series script
(narration manifest, planner, executor) builds its requests here, so the hash is consistent.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROFILE = HERE.parents[1] / "docs/media/series/audio-profile.json"
sys.path.insert(0, str(HERE.parent))

_profile = json.loads(PROFILE.read_text())
assert _profile["status"].startswith("ADOPTED"), "series audio profile is not adopted"
SERIES_VOICE = {k: _profile[k] for k in ("model", "voice", "instructions")}

from render_framework_overview import VOICE as HISTORICAL_VOICE  # noqa: E402

assert SERIES_VOICE["model"] == HISTORICAL_VOICE["model"] == "gpt-4o-mini-tts-2025-03-20"
assert SERIES_VOICE["voice"] == HISTORICAL_VOICE["voice"] == "sage"


def request(text: str) -> dict:
    return {
        "model": SERIES_VOICE["model"],
        "voice": SERIES_VOICE["voice"],
        "input": text,
        "instructions": SERIES_VOICE["instructions"],
        "response_format": "mp3",
    }


def request_key(text: str) -> str:
    return hashlib.sha256(json.dumps(request(text), sort_keys=True).encode()).hexdigest()


def profile_identity() -> dict:
    return {
        "profile": "docs/media/series/audio-profile.json",
        "profile_sha256": hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        "model": SERIES_VOICE["model"],
        "voice": SERIES_VOICE["voice"],
        "instructions_sha256": hashlib.sha256(SERIES_VOICE["instructions"].encode()).hexdigest(),
    }
