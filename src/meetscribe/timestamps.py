"""Shared timestamp formatting for transcripts and summaries."""

from __future__ import annotations

import math

from meetscribe.errors import MeetscribeError

# One year. A larger value is a broken number, not a meeting.
MAX_SECONDS = 366 * 24 * 3600.0


def check_seconds(value: object) -> float:
    """Convert a number from outside, and reject NaN, infinity and absurd sizes."""

    try:
        seconds = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        seconds = math.nan
    if not abs(seconds) <= MAX_SECONDS:  # Also true for NaN.
        raise MeetscribeError("Invalid time in seconds: expected a finite number below one year")
    return seconds


def format_timestamp(seconds: float) -> str:
    """Format seconds on the capture timebase as ``HH:MM:SS``."""

    total = int(max(0.0, check_seconds(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
