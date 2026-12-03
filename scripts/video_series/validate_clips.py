#!/usr/bin/env python3
"""Validate the synthesized series clips locally (no API, no credential) and write the clip-cache
manifest docs/media/series/clip-cache-manifest.json.

For every scene in the stable narration manifest:
  * the content-addressed file media_root/series-audio/<request_sha256>.mp3 exists,
  * its request_sha256 equals the manifest's and the rebuilt request (series_voice) hashes to it,
  * the series ledger has a completed attempt for it whose recorded sha256 equals the file bytes,
  * it decodes as MP3; duration, loudness (I, LRA, true peak), pauses and speaking rate are
    measured.
Exit status 0 only when all 27 clips validate.

usage: python scripts/video_series/validate_clips.py
"""

from __future__ import annotations

import hashlib
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import audio_master as AM  # noqa: E402
from series_voice import profile_identity, request_key  # noqa: E402
from storage import project_dir  # noqa: E402

MANIFEST = REPO / "docs/media/series/narration-manifest.json"
OUT = REPO / "docs/media/series/clip-cache-manifest.json"


def main():
    man_bytes = MANIFEST.read_bytes()
    man = json.loads(man_bytes)
    cache = project_dir("media_root", "series-audio")
    led_path = cache / "cost-ledger.json"
    led = (
        json.loads(led_path.read_text())
        if led_path.is_file()
        else {"attempts": [], "prior_reserved_usd": None}
    )
    done = {a["clip"]: a for a in led["attempts"] if a.get("status") == "completed"}
    rows, ok = [], True
    for ep in man["episodes"]:
        for sc in ep["scenes"]:
            c = sc["clip"]
            key = request_key(c["text"])
            f = cache / c["file"]
            row = {
                "episode": ep["n"],
                "scene": sc["id"],
                "request_sha256": c["request_sha256"],
                "request_matches": key == c["request_sha256"] and c["file"] == f"{key}.mp3",
                "present": f.is_file(),
                "characters": c["characters"],
            }
            if f.is_file():
                data = f.read_bytes()
                sha = hashlib.sha256(data).hexdigest()
                att = done.get(c["file"])
                x = AM.decode(f)
                dur = len(x) / AM.SR
                m = AM.measure(f)
                p = AM.pauses(x, -45.0)
                row.update(
                    {
                        "audio_sha256": sha,
                        "bytes": len(data),
                        "ledger_completed": att is not None,
                        "ledger_sha256_matches": bool(att and att.get("sha256") == sha),
                        "duration_s": round(dur, 3),
                        "I_LUFS": m["I"],
                        "LRA_LU": m["LRA"],
                        "TP_dBTP": m["TP"],
                        "chars_per_s": round(c["characters"] / dur, 2),
                        "pauses": len(p),
                        "pause_median_s": round(st.median([b - a for a, b in p]), 2) if p else None,
                        "pause_max_s": round(max(b - a for a, b in p), 2) if p else None,
                    }
                )
                row["valid"] = row["request_matches"] and row["ledger_sha256_matches"] and dur > 0.5
            else:
                row["valid"] = False
            ok &= row["valid"]
            rows.append(row)
    present = [r for r in rows if r["present"]]
    reserved = None
    if led["prior_reserved_usd"] is not None:
        reserved = round(
            led["prior_reserved_usd"] + sum(a.get("reserved_usd", 0.2) for a in led["attempts"]), 2
        )
    summary = {
        "narration_manifest_sha256": hashlib.sha256(man_bytes).hexdigest(),
        "voice_profile": profile_identity(),
        "clips_total": len(rows),
        "clips_present": len(present),
        "clips_valid": sum(r["valid"] for r in rows),
        "all_valid": ok,
        "ledger": {
            "prior_reserved_usd": led["prior_reserved_usd"],
            "attempts": len(led["attempts"]),
            "by_status": {
                s: sum(1 for a in led["attempts"] if a.get("status") == s)
                for s in sorted({a.get("status") for a in led["attempts"]})
            },
            "reserved_total_usd": reserved,
            "authorized_total_usd": 20.0,
        },
        "loudness_spread_LU": (
            round(max(r["I_LUFS"] for r in present) - min(r["I_LUFS"] for r in present), 2)
            if present
            else None
        ),
        "median_chars_per_s": st.median(r["chars_per_s"] for r in present) if present else None,
        "storage": (
            "media_root/series-audio/<request_sha256>.mp3 (machine-local storage.local.toml)"
        ),
        "clips": rows,
    }
    OUT.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=1))
    for r in rows:
        if r["present"]:
            print(
                f"E{r['episode']} {r['scene']:16s} {'OK ' if r['valid'] else 'BAD'} "
                f"{r['duration_s']:6.1f}s I {r['I_LUFS']:6.1f} TP {r['TP_dBTP']:5.1f} "
                f"LRA {r['LRA_LU']:4.1f} {r['chars_per_s']:5.2f} ch/s "
                f"pauses {r['pauses']} max {r['pause_max_s']}"
            )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
