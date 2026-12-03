#!/usr/bin/env python3
"""Dry-run the narration plan under a CANDIDATE voice profile (audio-profile.json).

It recomputes the exact request hash of every scene clip with the candidate instructions. Clip text,
model and voice are unchanged; only the instructions change. It reports which clips already exist
(none can, because every existing clip used the old instructions) and the reservation against the
current ledger. Nothing is sent, no credential is read, and narration-manifest.json is NOT modified:
adopting the profile is a separate, reviewed step.

usage: python scripts/video_series/audio_plan.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from storage import project_dir  # noqa: E402

PROFILE = REPO / "docs/media/series/audio-profile.json"
MANIFEST = REPO / "docs/media/series/narration-manifest.json"
OLD = REPO / "docs/media/framework-audio"
PER_REQUEST_USD, AUTHORIZED_USD = 0.20, 20.0


def main():
    prof = json.loads(PROFILE.read_text())
    man = json.loads(MANIFEST.read_text())
    new_cache = project_dir("media_root", "series-audio")
    rows, seen = [], set()
    for ep in man["episodes"]:
        for sc in ep["scenes"]:
            text = " ".join(b["say"] or b["caption"] for b in sc["beats"])
            assert text == sc["clip"]["text"]
            req = {
                "model": prof["model"],
                "voice": prof["voice"],
                "input": text,
                "instructions": prof["instructions"],
                "response_format": "mp3",
            }
            key = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()
            exists = (OLD / f"{key}.mp3").is_file() or (new_cache / f"{key}.mp3").is_file()
            rows.append(
                {
                    "scene": sc["id"],
                    "characters": len(text),
                    "request_sha256": key,
                    "old_style_clip": sc["clip"]["file"]
                    if sc["clip"]["status"] == "reuse"
                    else None,
                    "exists": exists,
                    "duplicate": key in seen,
                }
            )
            seen.add(key)
    from budget import reserved_usd

    historical = json.loads((OLD / "cost-ledger.json").read_text())
    series_path = new_cache / "cost-ledger.json"  # executor ledger, if any attempts exist
    series = json.loads(series_path.read_text()) if series_path.is_file() else None
    reserved = reserved_usd(historical, series)
    new = [r for r in rows if not r["exists"] and not r["duplicate"]]
    projected = round(reserved + PER_REQUEST_USD * len(new), 2)
    rep = {
        "profile_sha256": hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        "instructions_sha256": hashlib.sha256(prof["instructions"].encode()).hexdigest(),
        "scenes": len(rows),
        "new_requests": len(new),
        "characters": sum(r["characters"] for r in new),
        "old_style_reusable_under_candidate": sum(
            1 for r in rows if r["old_style_clip"] and r["exists"]
        ),
        "reserved_before_usd": reserved,
        "series_ledger_attempts": len(series["attempts"]) if series else 0,
        "projected_usd": projected,
        "authorized_usd": AUTHORIZED_USD,
        "headroom_usd": round(AUTHORIZED_USD - projected, 2),
        "retries_possible": int(round((AUTHORIZED_USD - projected) / PER_REQUEST_USD)),
        "dry_run": True,
        "clips": rows,
    }
    out = project_dir("proofs_root", "series-audio-analysis") / "audio-plan-dryrun.json"
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "clips"}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
