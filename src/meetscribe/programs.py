"""Find external programs on PATH."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from meetscribe import files
from meetscribe.errors import AudioError, MeetscribeError

WINDOWS = sys.platform == "win32"


def find_program(name: str) -> str | None:
    """``shutil.which``, but never a file from the current directory on Windows.

    Windows searches that directory first, so a downloaded folder with its own
    ffmpeg.exe would run it.
    """

    if not WINDOWS:
        found = shutil.which(name)
        return found and os.path.abspath(found)  # PATH can hold a relative directory.
    current = os.path.normcase(os.path.realpath(os.curdir))
    endings = [item for item in os.environ.get("PATHEXT", ".EXE").split(os.pathsep) if item]
    if name.lower().endswith(tuple(item.lower() for item in endings)):
        endings = [""]
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        directory = entry.strip('"')
        if not os.path.isabs(directory):
            continue
        if os.path.normcase(os.path.realpath(directory)) == current:
            continue
        for ending in endings:
            candidate = os.path.join(directory, name + ending)
            if os.path.isfile(candidate):
                return candidate
    return None


def user_path(value: str, setting: str) -> Path:
    """The absolute path that a setting names.

    ``str(Path("./x"))`` is ``x``, which would be looked up on PATH if it were executed.
    """

    return expand_home(value, setting).absolute()


def expand_home(value: str | Path, setting: str) -> Path:
    try:
        return Path(value).expanduser()
    except RuntimeError as exc:
        raise MeetscribeError(f"Path not found: {value} ({exc}). Correct {setting}.") from exc


def find_whisper_cli(configured: str = "") -> str | None:
    """The whisper.cpp program that transcription runs: a path, or a name on PATH."""

    candidate = configured.strip() or os.environ.get("MEETSCRIBE_WHISPER_CPP", "").strip()
    # A bare name is looked up on PATH, never in the current directory.
    if Path(candidate).name != candidate or candidate.startswith("~"):
        path = user_path(candidate, "MEETSCRIBE_WHISPER_CPP or [asr].whisper_cpp_bin")
        if files.is_file(path):
            return str(path)
    return find_program(candidate or "whisper-cli")


def find_system_audio(configured: str = "") -> str | None:
    """The macOS helper that records system audio. A configured path never falls back to PATH."""

    configured = configured.strip() or os.environ.get("MEETSCRIBE_SYSTEM_AUDIO_BIN", "").strip()
    if not configured:
        return find_program("meetscribe-system-audio")
    helper = user_path(configured, "MEETSCRIBE_SYSTEM_AUDIO_BIN")
    if not os.path.isfile(helper):
        raise AudioError(
            f"MEETSCRIBE_SYSTEM_AUDIO_BIN is not a file: {configured}. "
            "Correct it, or unset it to use meetscribe-system-audio from PATH."
        )
    return str(helper)
