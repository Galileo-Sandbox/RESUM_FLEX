#!/usr/bin/env python3
"""Series narration executor — PREPARED FOR APPROVAL REVIEW. EXECUTION IS NOT YET APPROVED.

Default: a dry run that validates everything and sends nothing. A billable run needs ALL of:
  --execute
  --approved-manifest-sha256 <sha256 of docs/media/series/narration-manifest.json as approved>
  --approval-ref <the approval decision's reference, recorded in the ledger>
and the machine-local config key `tts_credential_file` (ignored storage.local.toml). That file may
hold one plain token or a dotenv `OPENAI_API_KEY=...` assignment (credential.py).

Safety properties (reviewable in this file):
* Exactness: every request body is rebuilt from the manifest. Its sha256 must equal the
  manifest's request_sha256, the text must equal the beats' say/caption join, and the manifest
  hash must equal the approved hash. One request per whole clip; no partial or cut clips.
* Budget: prior reservation (docs/media/framework-audio/cost-ledger.json: $13.40) plus $0.20 for
  every attempt in the series ledger, plus $0.20 for each pending clip, must stay <= $20.00.
  Each attempt is written to the ledger BEFORE its request. No automatic retries; the run stops
  at the first failure.
* Credential isolation: the key file is opened only inside transport(), only in execute mode,
  and only for the request. The key is handed to curl through stdin (`--config -`), never as a
  command-line argument, environment variable, log line, exception message or file. Nothing in
  this program prints, stores or returns it.
* Output: the response is written to <sha>.part. It is accepted only for HTTP 200, audio/mpeg,
  an MP3 header and an ffprobe-decodable MP3 longer than 0.5 s. Then it is renamed to
  media_root/series-audio/<request sha>.mp3. Any failed .part is deleted.

usage: python scripts/video_series/tts_execute.py            (dry run)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from credential import CredentialFormatError  # noqa: E402
from narration import MANIFEST, OLD_CACHE, request_key  # noqa: E402
from render_framework_overview import VOICE  # noqa: E402
from storage import project_dir, roots  # noqa: E402

AUTHORIZED_TOTAL_USD = 20.0
PER_REQUEST_USD = 0.20
ENDPOINT = "https://api.openai.com/v1/audio/speech"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pending_requests(manifest):
    cache = project_dir("media_root", "series-audio")
    out, seen = [], set()
    for ep in manifest["episodes"]:
        for sc in ep["scenes"]:
            text = " ".join(b["say"] or b["caption"] for b in sc["beats"])
            clip = sc["clip"]
            assert text == clip["text"], f"{sc['id']}: clip text differs from its beats"
            req = {
                "model": VOICE["model"],
                "voice": VOICE["voice"],
                "input": text,
                "instructions": VOICE["instructions"],
                "response_format": "mp3",
            }
            key = request_key(text)
            assert (
                key == clip["request_sha256"] == sha256(json.dumps(req, sort_keys=True).encode())
            ), sc["id"]
            if (
                key in seen
                or (OLD_CACHE / f"{key}.mp3").is_file()
                or (cache / f"{key}.mp3").is_file()
            ):
                continue
            seen.add(key)
            out.append((sc["id"], key, req))
    return out, cache


def load_ledger(cache):
    path = cache / "cost-ledger.json"
    old = json.loads((OLD_CACHE / "cost-ledger.json").read_text())
    prior = round(
        old["prior_reserved_usd"] + PER_REQUEST_USD * len(old["attempts"]), 2
    )  # historical: $0.20 each
    if path.is_file():
        led = json.loads(path.read_text())
        assert abs(led["prior_reserved_usd"] - prior) < 1e-9, "historical ledger changed"
    else:
        led = {
            "cost_note": "Conservative reservations only; provider billing is authoritative.",
            "prior_reserved_usd": prior,
            "prior_ledger": "docs/media/framework-audio/cost-ledger.json",
            "attempts": [],
        }
    return path, led


def reserved_total(led):
    return led["prior_reserved_usd"] + sum(
        a.get("reserved_usd", PER_REQUEST_USD) for a in led["attempts"]
    )


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.replace(path)


def mp3_ok(path: Path) -> float:
    """Return the duration if the file is a decodable MP3, else raise."""
    head = path.read_bytes()[:4]
    assert len(head) == 4, "response too short to be an MP3"
    assert head[:3] == b"ID3" or (head[0] == 0xFF and head[1] & 0xE0 == 0xE0), "not an MP3 header"
    from timeline import ffbin

    out = subprocess.run(
        [
            ffbin("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(out.stdout)
    assert info["streams"] and info["streams"][0]["codec_name"] == "mp3", "not decodable as MP3"
    dur = float(info["format"]["duration"])
    assert dur > 0.5, "audio too short"
    return dur


def transport(req: dict, part: Path) -> dict:
    """One HTTPS request via curl. The credential is read here and passed only on curl's stdin."""
    from credential import parse_credential

    key = parse_credential(
        Path(roots()["tts_credential_file"]).read_text()
    )  # raises CredentialFormatError
    with tempfile.TemporaryDirectory(prefix="series-tts-") as tmp:
        body = Path(tmp) / "request.json"
        body.write_bytes(json.dumps(req).encode())
        config = f'header = "Authorization: Bearer {key}"\n'
        del key
        res = subprocess.run(
            [
                "curl",
                "--config",
                "-",
                "--silent",
                "--show-error",
                "--connect-timeout",
                "8",
                "--max-time",
                "120",
                "--request",
                "POST",
                ENDPOINT,
                "--header",
                "Content-Type: application/json",
                "--data-binary",
                f"@{body}",
                "--output",
                str(part),
                "--write-out",
                '{"http_code":%{http_code},"content_type":"%{content_type}","time_total":%{time_total}}',
            ],
            input=config.encode(),
            capture_output=True,
        )
        del config
    meta = {"curl_exit_code": res.returncode}
    try:
        meta.update(json.loads(res.stdout.decode() or "{}"))
    except json.JSONDecodeError:
        meta["write_out_unparsed"] = True
    if res.returncode != 0:
        meta["curl_error"] = res.stderr.decode(errors="replace")[
            :200
        ]  # curl's own message; no key in it
    return meta


def preflight():
    """Configuration checks that need no credential content: the config key, the file's existence
    and readability (os.access, without opening it), curl and ffprobe."""
    import os
    import shutil

    from timeline import ffbin

    cred_file = roots().get("tts_credential_file")
    if not cred_file:
        raise SystemExit(
            "tts_credential_file is not set in the machine-local storage config; nothing sent"
        )
    if not (Path(cred_file).is_file() and os.access(cred_file, os.R_OK)):
        raise SystemExit("configured credential file is missing or unreadable; nothing sent")
    if not shutil.which("curl"):
        raise SystemExit("curl not found; nothing sent")
    ffbin("ffprobe")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--execute", action="store_true", help="make billable requests (needs approval)"
    )
    ap.add_argument("--approved-manifest-sha256")
    ap.add_argument("--approval-ref")
    args = ap.parse_args()
    manifest_bytes = MANIFEST.read_bytes()
    manifest_sha = sha256(manifest_bytes)
    pending, cache = pending_requests(json.loads(manifest_bytes))
    ledger_path, led = load_ledger(cache)
    reserved = reserved_total(led)
    projected = reserved + PER_REQUEST_USD * len(pending)
    print("EXECUTION NOT YET APPROVED unless an approval reference is supplied by the operator.")
    print(f"manifest sha256 {manifest_sha}")
    print(f"{len(pending)} clips pending, {sum(len(r['input']) for _, _, r in pending)} characters")
    print(
        f"reserved ${reserved:.2f}; projected ${projected:.2f}; "
        f"authorized total ${AUTHORIZED_TOTAL_USD:.2f}"
    )
    if projected > AUTHORIZED_TOTAL_USD + 1e-9:
        raise SystemExit("projected reservation exceeds the authorized total; nothing sent")
    if not args.execute:
        print("DRY RUN: no credential read, no request sent.")
        return
    if args.approved_manifest_sha256 != manifest_sha:
        raise SystemExit("approved manifest hash does not match the current manifest; nothing sent")
    if not args.approval_ref:
        raise SystemExit("--approval-ref is required for execution; nothing sent")
    preflight()  # before any reservation is recorded
    for scene, key, req in pending:
        if reserved_total(led) + PER_REQUEST_USD > AUTHORIZED_TOTAL_USD + 1e-9:
            raise SystemExit("next attempt would exceed the authorized total; stopped")
        attempt = {
            "scene": scene,
            "clip": f"{key}.mp3",
            "characters": len(req["input"]),
            "model": req["model"],
            "voice": req["voice"],
            "instructions_sha256": sha256(req["instructions"].encode()),
            "manifest_sha256": manifest_sha,
            "approval_ref": args.approval_ref,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "reserved_usd": PER_REQUEST_USD,
            "status": "requesting",
        }
        led["attempts"].append(attempt)
        save(ledger_path, led)  # reservation recorded before the request
        part, final = cache / f"{key}.part", cache / f"{key}.mp3"
        part.unlink(missing_ok=True)
        try:
            meta = transport(req, part)
            attempt.update(meta)
            if (
                meta.get("curl_exit_code") != 0
                or meta.get("http_code") != 200
                or "audio/mpeg" not in str(meta.get("content_type"))
            ):
                raise RuntimeError("request failed")
            attempt["duration_s"] = mp3_ok(part)
            attempt["sha256"] = sha256(part.read_bytes())
            part.replace(final)
            attempt["status"] = "completed"
        except CredentialFormatError as exc:  # nothing was sent: no reservation
            attempt.update(status="not_sent", reserved_usd=0.0, error=str(exc))
            part.unlink(missing_ok=True)
            save(ledger_path, led)
            raise SystemExit(f"{scene}: credential file rejected ({exc}); nothing sent") from None
        except Exception as exc:  # noqa: BLE001 - recorded, then stop
            attempt["status"] = "failed"
            attempt["error"] = (
                type(exc).__name__
                if not isinstance(exc, (RuntimeError, AssertionError))
                else str(exc)
            )
            part.unlink(missing_ok=True)
            save(ledger_path, led)
            raise SystemExit(f"{scene}: {attempt['error']}; stopped, no retries") from None
        save(ledger_path, led)
        print(f"{scene}: completed ({attempt['duration_s']:.1f} s)")


if __name__ == "__main__":
    main()
