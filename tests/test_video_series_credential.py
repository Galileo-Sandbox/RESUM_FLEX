"""Credential parsing and MP3 checks of the prepared narration executor, with FAKE values only."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "video_series"))
from credential import CredentialFormatError, parse_credential  # noqa: E402

FAKE = "sk-test-FAKE0123456789abcdef"


@pytest.mark.parametrize(
    "text",
    [
        f"{FAKE}\n",
        f"OPENAI_API_KEY={FAKE}\n",
        f"export OPENAI_API_KEY={FAKE}\n",
        f'OPENAI_API_KEY="{FAKE}"\n',
        f"OPENAI_API_KEY='{FAKE}'\n",
        f'# comment\nOTHER_SETTING=1\n\nexport OPENAI_API_KEY = "{FAKE}"\n',
    ],
)
def test_accepts_plain_token_or_one_assignment(text):
    assert parse_credential(text) == FAKE


@pytest.mark.parametrize(
    "text",
    [
        "",
        "# only a comment\n",
        "OTHER_SETTING=1\n",
        f"OPENAI_API_KEY={FAKE}\nOPENAI_API_KEY={FAKE}\n",
        f'OPENAI_API_KEY="{FAKE}\n',
        f"OPENAI_API_KEY={FAKE}'\n",
        "OPENAI_API_KEY=\n",
        'OPENAI_API_KEY=""\n',
        f"OPENAI_API_KEY=two {FAKE}\n",
        f"{FAKE}\n{FAKE}\n",
        f"{FAKE}\nOPENAI_API_KEY={FAKE}\n",
    ],
)
def test_rejects_malformed(text):
    with pytest.raises(CredentialFormatError) as err:
        parse_credential(text)
    assert FAKE not in str(err.value)


def test_short_or_invalid_mp3_is_rejected_without_index_error(tmp_path):
    pytest.importorskip("PIL")
    import tts_execute

    for content in (b"", b"\xff", b"ID", b"<html>"):
        f = tmp_path / "x.part"
        f.write_bytes(content)
        with pytest.raises(AssertionError):
            tts_execute.mp3_ok(f)
