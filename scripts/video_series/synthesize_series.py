#!/usr/bin/env python3
"""DRY-RUN planner for the series narration clips. It contains no network code, reads no
credential and sends nothing.

It lists every clip in docs/media/series/narration-manifest.json that has no content-addressed
file yet, computes the conservative reservation against the existing ledger
(docs/media/framework-audio/cost-ledger.json, $0.20 per attempted request) and writes the exact
request bodies to media_root/series-audio/pending-requests.json. Paid synthesis happens only
after separate explicit authorization, with the proven transport of
scripts/synthesize_framework_narration.py (one request per whole clip, no automatic retries,
content-addressed output, ledger entry before each attempt).

usage: python scripts/video_series/synthesize_series.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from narration import MANIFEST, OLD_CACHE, request_key  # noqa: E402
from series_voice import request as series_request  # noqa: E402
from storage import project_dir  # noqa: E402

AUTHORIZED_TOTAL_USD = 20.0
PER_REQUEST_USD = 0.20


def main():
    man = json.loads(MANIFEST.read_text())
    new_cache = project_dir("media_root", "series-audio")
    pending, seen = [], set()
    for ep in man["episodes"]:
        for sc in ep["scenes"]:
            text = sc["clip"]["text"]
            key = request_key(text)
            assert key == sc["clip"]["request_sha256"], (
                f"manifest out of date for {sc['id']}; rerun narration.py"
            )
            if (
                key in seen
                or (OLD_CACHE / f"{key}.mp3").is_file()
                or (new_cache / f"{key}.mp3").is_file()
            ):
                continue
            seen.add(key)
            pending.append(
                {
                    "scene": sc["id"],
                    "file": f"{key}.mp3",
                    "characters": len(text),
                    "request": series_request(text),
                }
            )
    from budget import reserved_usd

    historical = json.loads((OLD_CACHE / "cost-ledger.json").read_text())
    series_ledger = new_cache / "cost-ledger.json"
    reserved = reserved_usd(
        historical, json.loads(series_ledger.read_text()) if series_ledger.is_file() else None
    )
    projected = reserved + PER_REQUEST_USD * len(pending)
    out = new_cache / "pending-requests.json"
    out.write_text(
        json.dumps(
            {
                "dry_run": True,
                "reserved_before_usd": round(reserved, 2),
                "projected_usd": round(projected, 2),
                "authorized_total_usd": AUTHORIZED_TOTAL_USD,
                "requests": pending,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"{len(pending)} clips pending, {sum(p['characters'] for p in pending)} characters")
    print(f"reserved ${reserved:.2f} -> projected ${projected:.2f} of ${AUTHORIZED_TOTAL_USD:.2f}")
    print("DRY RUN: nothing was sent. Request bodies:", out)
    if projected > AUTHORIZED_TOTAL_USD:
        raise SystemExit("projected reservation exceeds the authorized total")


if __name__ == "__main__":
    main()
