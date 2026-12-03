"""Delivery filenames identify the subject and keep previews visibly separate."""

import importlib.util
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "scripts/video_series/naming.py"
SPEC = importlib.util.spec_from_file_location("video_series_naming", SOURCE)
assert SPEC is not None and SPEC.loader is not None
NAMING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NAMING)


def test_download_names_are_readable_and_distinct():
    names = [NAMING.episode_filename(n) for n in range(1, 5)]
    assert len(set(names)) == 4
    for n, name in enumerate(names, 1):
        assert name.startswith(f"episode-{n}-")
        assert name.endswith(".mp4")
        assert name.isascii() and " " not in name
        assert len(name.removeprefix(f"episode-{n}-").removesuffix(".mp4")) > 10
        assert NAMING.episode_filename(n, preview=True) == name[:-4] + "-PREVIEW.mp4"


@pytest.mark.parametrize("number", [0, 5, -1])
def test_unknown_episode_is_rejected(number):
    with pytest.raises(ValueError, match="Unknown episode"):
        NAMING.episode_filename(number)
