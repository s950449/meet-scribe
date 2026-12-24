"""Clean up text and JSON that came from a model, a server, or a file."""

from __future__ import annotations

import json
import re
from typing import Any

_SURROGATE = re.compile(r"[\ud800-\udfff]")
# A model's name, or owner/name, with an optional revision: no folders, URL or password.
_NAME = r"[A-Za-z0-9_][A-Za-z0-9._-]*"
_MODEL = rf"{_NAME}(?:/{_NAME})?(?:@{_NAME})?"
_TRACK_MODELS = rf"[A-Za-z0-9_-]+: {_MODEL}(?:; [A-Za-z0-9_-]+: {_MODEL})+"
_CONTROL = re.compile(r"[\x00-\x08\x0e-\x1b\x1f\x7f-\x84\x86-\x9f]")


def replace_surrogates(value: Any) -> Any:
    """Replace lone surrogates, which cannot be written as UTF-8, in all strings inside."""

    if isinstance(value, str):
        return _SURROGATE.sub("\ufffd", value)
    if isinstance(value, dict):
        return {replace_surrogates(key): replace_surrogates(item) for key, item in value.items()}
    if isinstance(value, list):
        return [replace_surrogates(item) for item in value]
    return value


def load_json(raw: str | bytes) -> Any:
    """Parse JSON. Bad UTF-8 and nesting too deep to handle also raise ValueError."""

    try:
        return replace_surrogates(json.loads(raw))
    except RecursionError as exc:
        raise ValueError("JSON is nested too deeply") from exc


def is_model_name(text: str) -> bool:
    """Whether the text can be shown as the name of a model."""

    return re.fullmatch(_MODEL, text) is not None


def is_used_model(text: object) -> bool:
    """Whether this is the name of a model, or ``mic: name; system: name``."""

    return isinstance(text, str) and re.fullmatch(f"{_MODEL}|{_TRACK_MODELS}", text) is not None


def one_line(text: str) -> str:
    """Join lines with a space, so that text cannot start a line of its own."""

    # Control characters go first: behind one, a leading space would survive strip().
    lines = (line.strip() for line in _CONTROL.sub("", text).splitlines())
    return replace_surrogates(" ".join(line for line in lines if line))
