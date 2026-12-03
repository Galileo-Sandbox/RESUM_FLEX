"""Resolve machine-local storage roots (same lookup as storage.mjs)."""

import os
import re
from pathlib import Path


def roots():
    cfg = Path(
        os.environ.get("RESUM_STORAGE_CONFIG", Path.home() / "RESUM_FLEX" / "storage.local.toml")
    )
    out = dict(re.findall(r'^\s*([a-z_]+)\s*=\s*"([^"]*)"', cfg.read_text(), re.M))
    for k in ("cache_root", "proofs_root", "media_root"):
        assert k in out, f"{k} missing in {cfg}"
    return out


def project_dir(key, name="visual-redesign"):
    d = Path(roots()[key]) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def demo_roots():
    """Candidate checkouts holding the recorded video demonstration's outputs/, in order:
    $RESUM_DEMO_CHECKOUT (developer override), video_demo_checkout from the ignored machine
    config, then this checkout."""
    out = [
        os.environ.get("RESUM_DEMO_CHECKOUT"),
        roots().get("video_demo_checkout"),
        str(Path(__file__).resolve().parents[2]),
    ]
    return [Path(r) for r in out if r]
