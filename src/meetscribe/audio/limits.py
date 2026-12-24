"""Limits that keep a small or damaged file from using up memory, disk space, or time."""

from __future__ import annotations

import os

from meetscribe.errors import AudioError

MAX_HOURS_ENV = "MEETSCRIBE_MAX_AUDIO_HOURS"
DEFAULT_MAX_HOURS = 24.0
# A 16 kHz mono WAV reaches the 4 GiB limit of its format soon after this.
HIGHEST_MAX_HOURS = 37.0
MIN_SAMPLE_RATE = 4_000
MAX_SAMPLE_RATE = 384_000


class AudioRefused(AudioError):
    """A final answer about a file. No other reader should try it."""


def max_audio_seconds() -> float:
    raw = os.environ.get(MAX_HOURS_ENV, "").strip()
    try:
        hours = float(raw) if raw else DEFAULT_MAX_HOURS
    except ValueError:
        hours = 0.0
    if not 0 < hours <= HIGHEST_MAX_HOURS:
        raise AudioRefused(f"{MAX_HOURS_ENV} must be a number up to {HIGHEST_MAX_HOURS:g}")
    return hours * 3600


def too_long(name: str) -> AudioRefused:
    return AudioRefused(
        f"{name} is longer than the limit of {max_audio_seconds() / 3600:g} hours. If that is "
        f"right, set {MAX_HOURS_ENV} to a higher number (at most {HIGHEST_MAX_HOURS:g}) "
        "or split the file."
    )


def check_sample_rate(rate: int, name: str) -> None:
    if not MIN_SAMPLE_RATE <= rate <= MAX_SAMPLE_RATE:
        raise AudioRefused(
            f"{name} has a sample rate of {rate} Hz. "
            f"Rates from {MIN_SAMPLE_RATE} to {MAX_SAMPLE_RATE} Hz are supported."
        )
