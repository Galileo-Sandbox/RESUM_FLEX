#!/usr/bin/env python3
"""Explicitly synthesize and cache the overview narration (billable OpenAI API).

Rendering is a separate, offline operation. Set OPENAI_API_KEY before running.
Each attempted request reserves USD 0.20 against the local budget, including
timeouts. These reservations are conservative estimates, not account billing.
There are no automatic retries. Existing content-addressed clips are reused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

from render_framework_overview import SCENES, VOICE, scene_narration


def save(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("docs/media/framework-audio"))
    parser.add_argument("--budget-usd", type=float, default=20.0)
    parser.add_argument("--previous-reserved-usd", type=float, default=0.0)
    parser.add_argument("--synthesize", action="store_true", help="make billable requests")
    args = parser.parse_args()
    if not math.isfinite(args.budget_usd) or args.budget_usd <= 0:
        parser.error("--budget-usd must be a positive finite amount")
    if not math.isfinite(args.previous_reserved_usd) or args.previous_reserved_usd < 0:
        parser.error("--previous-reserved-usd must be a nonnegative finite amount")
    texts = list(dict.fromkeys(scene_narration(s) for s in SCENES))
    entries = []
    for text in texts:
        request = {
            "model": VOICE["model"],
            "voice": VOICE["voice"],
            "input": text,
            "instructions": VOICE["instructions"],
            "response_format": "mp3",
        }
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        entries.append((request, args.cache / f"{key}.mp3"))
    missing = [(request, path) for request, path in entries if not path.is_file()]
    ledger_path = args.cache / "cost-ledger.json"
    ledger = (
        json.loads(ledger_path.read_text())
        if ledger_path.is_file()
        else {
            "cost_note": "Conservative reservations only; provider billing is authoritative.",
            "prior_reserved_usd": args.previous_reserved_usd,
            "attempts": [],
        }
    )
    reserved = ledger["prior_reserved_usd"] + 0.20 * len(ledger["attempts"])
    projected = reserved + 0.20 * len(missing)
    print(
        f"{len(entries) - len(missing)}/{len(entries)} clips cached; "
        f"reserved ${reserved:.2f}; projected reservation ${projected:.2f}",
        flush=True,
    )
    if projected > args.budget_usd:
        raise SystemExit("Projected reservations exceed the authorized budget; no requests sent")
    if not args.synthesize:
        print("Dry run. Add --synthesize only when API spending is authorized.")
        return
    key = os.environ.get("OPENAI_API_KEY")
    if missing and not key:
        raise SystemExit("Set OPENAI_API_KEY; no requests sent")
    if key and any(character in key for character in '\r\n"\\'):
        raise SystemExit("OPENAI_API_KEY contains unsupported characters; no requests sent")
    args.cache.mkdir(parents=True, exist_ok=True)
    for index, (request, path) in enumerate(missing, 1):
        attempt = {
            "clip": path.name,
            "characters": len(request["input"]),
            "model": request["model"],
            "voice": request["voice"],
            "instructions_sha256": hashlib.sha256(request["instructions"].encode()).hexdigest(),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "reserved_usd": 0.20,
            "status": "requesting",
        }
        ledger["attempts"].append(attempt)
        save(ledger_path, ledger)
        started = time.monotonic()
        temporary = path.with_suffix(".part")
        try:
            with tempfile.TemporaryDirectory(prefix="framework-speech-") as folder:
                request_path = Path(folder) / "request.json"
                request_path.write_bytes(json.dumps(request).encode())
                response = subprocess.run(
                    [
                        "curl",
                        "--config",
                        "-",
                        "--silent",
                        "--show-error",
                        "--connect-timeout",
                        "8",
                        "--max-time",
                        "90",
                        "--request",
                        "POST",
                        "https://api.openai.com/v1/audio/speech",
                        "--header",
                        "Content-Type: application/json",
                        "--data-binary",
                        f"@{request_path}",
                        "--output",
                        str(temporary),
                        "--write-out",
                        "%{json}",
                    ],
                    input=f'header = "Authorization: Bearer {key}"\n',
                    text=True,
                    capture_output=True,
                    timeout=100,
                )
                timing = json.loads(response.stdout)
                attempt.update(
                    {
                        name: timing.get(name)
                        for name in (
                            "http_code",
                            "http_version",
                            "content_type",
                            "time_connect",
                            "time_appconnect",
                            "time_starttransfer",
                            "time_total",
                        )
                    }
                )
                attempt["curl_exit_code"] = response.returncode
                save(ledger_path, ledger)
                if response.returncode or timing.get("http_code") != 200:
                    raise RuntimeError("Speech request failed; see safe timing fields in ledger")
                if not str(timing.get("content_type", "")).startswith("audio/"):
                    raise ValueError("Speech response is not audio")
            size = temporary.stat().st_size
            if not size:
                raise ValueError("Speech response is empty")
            temporary.replace(path)
            attempt.update(
                status="completed",
                bytes=size,
                elapsed_seconds=round(time.monotonic() - started, 3),
            )
        except Exception as error:
            attempt.update(status="failed", error_type=type(error).__name__)
            temporary.unlink(missing_ok=True)
            save(ledger_path, ledger)
            raise SystemExit(f"Clip {index}: {type(error).__name__}; no automatic retry") from None
        save(ledger_path, ledger)
        print(f"Cached clip {index}/{len(missing)} ({size} bytes)", flush=True)
    manifest = {
        **VOICE,
        "clips": [
            {
                "text": request["input"],
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for request, path in entries
        ],
    }
    save(args.cache / "manifest.json", manifest)
    print(args.cache / "manifest.json")


if __name__ == "__main__":
    main()
