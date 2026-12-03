"""Parse the narration credential file inside the local transport only (no third-party imports).

Accepted contents, ignoring blank lines and lines starting with '#':
  * exactly one plain token line, or
  * exactly one assignment  OPENAI_API_KEY=<value>  (optionally prefixed by 'export ', the value
    optionally wrapped in matching single or double quotes).
Other assignments in a dotenv file are ignored. Anything else (no key, duplicate keys, a plain
line mixed with assignments, unmatched quotes, whitespace or control characters inside the
value) is rejected. Error messages never contain the file contents or the value.
"""

from __future__ import annotations

import re

NAME = "OPENAI_API_KEY"
_ASSIGN = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


class CredentialFormatError(ValueError):
    """Raised for an unusable credential file; the message never includes its contents."""


def _unquote(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
        return raw[1:-1]
    if raw[:1] in "'\"" or raw[-1:] in "'\"":
        raise CredentialFormatError("unmatched quote around the credential value")
    return raw


def _check(value: str) -> str:
    if not value:
        raise CredentialFormatError("empty credential value")
    if any(ch.isspace() or ord(ch) < 33 or ch in '"\\' for ch in value):
        raise CredentialFormatError(
            "credential value contains whitespace, quotes or control characters"
        )
    return value


def parse_credential(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    assigns, plain = [], []
    for ln in lines:
        m = _ASSIGN.match(ln)
        (assigns if m else plain).append(m or ln)
    keys = [m for m in assigns if m.group(1) == NAME]
    if keys:
        if len(keys) > 1:
            raise CredentialFormatError(f"{NAME} is assigned more than once")
        if plain:
            raise CredentialFormatError("plain lines mixed with assignments")
        return _check(_unquote(keys[0].group(2)))
    if assigns:
        raise CredentialFormatError(f"no {NAME} assignment found")
    if len(plain) != 1:
        raise CredentialFormatError(
            "expected exactly one plain token line" if plain else "credential file is empty"
        )
    return _check(_unquote(plain[0]))
