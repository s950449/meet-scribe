"""Rules for a recording directory: one take each, never overwritten or mixed.

A take is ``mic.wav``, ``system.wav``, and the ``session.json`` written when it ends.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from itertools import count
from pathlib import Path

from meetscribe import files
from meetscribe.checkpoint import lock_exclusive, make_private_dir, private_opener
from meetscribe.errors import AudioError

TRACK_IDS = ("mic", "system")
TRACK_FILES = tuple(f"{track_id}.wav" for track_id in TRACK_IDS)
MANIFEST = "session.json"
CLAIM = ".recording.lock"


def ensure_unused(directory: Path) -> None:
    """Refuse a directory that already holds any part of a take."""

    for name in (*TRACK_FILES, MANIFEST):
        if files.exists(directory / name, follow_symlinks=False):
            raise AudioError(
                f"{directory} already holds a recording ({name}). Choose another --output-dir."
            )


@contextmanager
def claim_recording(directory: Path) -> Iterator[None]:
    """Reserve ``directory`` for one recorder until the take is finished.

    The lock belongs to the open file, so it is released even if the process
    dies. The small lock file stays behind and does not block a retry.
    """

    ensure_unused(directory)
    make_private_dir(directory)
    with open(directory / CLAIM, "a+b", opener=private_opener) as handle:
        try:
            lock_exclusive(handle)
        except BlockingIOError as exc:
            raise AudioError(
                f"Another recorder is using {directory}. Choose another --output-dir."
            ) from exc
        except OSError as exc:
            raise AudioError(f"Cannot lock {directory / CLAIM}: {exc}") from exc
        # A recorder that finished between the first check and the lock left a take.
        ensure_unused(directory)
        yield


def new_recording_dir(root: Path) -> Path:
    """Create a timestamped directory that no other recorder has."""

    make_private_dir(root)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for number in count(1):
        directory = root / (stamp if number == 1 else f"{stamp}-{number}")
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return directory
    raise AssertionError("unreachable")


def listed_tracks(directory: Path) -> tuple[str, ...] | None:
    """Track ids named by ``session.json``, or None when there is no manifest.

    Only known ids are returned, so manifest text never becomes a path.
    """

    path = directory / MANIFEST
    if not files.exists(path, follow_symlinks=False):
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise AudioError(f"Cannot read {path}: {exc}") from exc
    tracks = payload.get("tracks") if isinstance(payload, dict) else None
    if not isinstance(tracks, dict):
        raise AudioError(f"{path} does not list the recorded tracks")
    unknown = sorted(set(tracks) - set(TRACK_IDS))
    if unknown:
        raise AudioError(f"{path} lists an unknown track: {unknown[0]!r}")
    return tuple(track_id for track_id in TRACK_IDS if track_id in tracks)
