"""Versioned, atomic stage checkpoints. Fingerprints contain no configuration values."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import IO, Any, TypeVar

from meetscribe import files, types
from meetscribe.errors import MeetscribeError

T = TypeVar("T")
_CLASSES = {
    name: getattr(types, name)
    for name in (
        "TranscriptSegment",
        "WordTimestamp",
        "SpeakerTurn",
        "AttributedUtterance",
        "MeetingSummary",
        "ActionItem",
    )
}


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(_encode(value), sort_keys=True).encode()).hexdigest()


def file_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def private_opener(path: str, flags: int) -> int:
    """For ``open``: only the owner can read a file that this creates."""
    return os.open(path, flags, 0o600)


def make_private_dir(directory: Path) -> None:
    """Create the directory and its missing parents for the owner only.

    Directories that exist keep their permissions.
    """
    missing = []
    while not directory.is_dir():
        missing.append(directory)
        if directory.parent == directory:
            break
        directory = directory.parent
    for item in reversed(missing):
        try:
            item.mkdir(mode=0o700)
        except FileExistsError:  # Another process was faster, unless it is a file.
            if not item.is_dir():
                raise


def atomic_text(path: Path, text: str) -> None:
    make_private_dir(path.parent)
    # Part of the name only: the random suffix must fit into the file name limit too.
    fd, temporary = tempfile.mkstemp(prefix="." + path.name[:40], dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def lock_exclusive(handle: IO[bytes]) -> None:
    """Lock an open file without waiting. Closing it, or exiting, releases the lock.

    Raises BlockingIOError when another process holds it, or another OSError.
    """
    if sys.platform == "win32":
        import msvcrt

        handle.write(b"0")
        handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError as exc:  # EACCES is how Windows reports a held lock.
            raise BlockingIOError(exc.errno, exc.strerror) from exc
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _encode(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "_type": type(value).__name__,
            "fields": {field.name: _encode(getattr(value, field.name)) for field in fields(value)},
        }
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_encode(item) for item in value]
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_decode(item) for item in value)
    if isinstance(value, dict):
        if "_type" in value:
            cls = _CLASSES[value["_type"]]
            raw_fields = value["fields"]
            if not isinstance(raw_fields, dict):
                raise ValueError("record fields must be an object")
            record = cls(**{key: _decode(item) for key, item in raw_fields.items()})
            _validate_record(record)
            return record
        return {key: _decode(item) for key, item in value.items()}
    return value


class Checkpoint:
    def __init__(self, directory: Path, *, resume: bool) -> None:
        self.path = directory / "checkpoint.json"
        self.entries: dict[str, Any] = {}
        try:
            make_private_dir(directory)
            self._lock = open(directory / ".lock", "a+b", opener=private_opener)  # noqa: SIM115
        except OSError as exc:
            raise MeetscribeError(f"Cannot use the work directory {directory}: {exc}") from exc
        try:
            lock_exclusive(self._lock)
        except BlockingIOError as exc:
            self.close()
            raise MeetscribeError(f"Checkpoint directory is already in use: {directory}") from exc
        except OSError as exc:
            self.close()
            raise MeetscribeError(f"Cannot lock checkpoint directory {directory}: {exc}") from exc
        try:
            self._load(resume)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._lock.close()

    def _load(self, resume: bool) -> None:
        if not resume:
            self._save()
            return
        if not files.is_file(self.path):
            raise MeetscribeError(f"No checkpoint found: {self.path}")
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["version"] != 1:
                raise MeetscribeError(f"Unsupported checkpoint version: {self.path}")
            self.entries = data["entries"]
            if not isinstance(self.entries, dict):
                raise ValueError("entries must be an object")
            for name, entry in self.entries.items():
                if not isinstance(entry["key"], str):
                    raise ValueError("invalid fingerprint")
                _validate_stage(name, _decode(entry["value"]))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise MeetscribeError(f"Invalid checkpoint {self.path}: {exc}") from exc

    def model(self, name: str, key: str) -> str | None:
        """The model of the saved result, or None if there is no result or it names none."""

        entry = self.entries.get(name)
        model = entry.get("model") if entry is not None and entry["key"] == key else None
        return model if isinstance(model, str) else None

    def stage(
        self,
        name: str,
        key: str,
        compute: Callable[[], T],
        *,
        keep: Callable[[T], bool] | None = None,
        model: str | None = None,
        unrecorded_model: str | None = None,
    ) -> T:
        """Return the saved result, or compute and save it.

        A result that ``keep`` refuses is neither saved nor reused, and neither is one of
        another ``model``. That is not part of the key, so that entries of older versions,
        which did not record it, stay valid. ``unrecorded_model`` says which one they used.
        """
        entry = self.entries.get(name)
        if entry is not None and entry["key"] == key:
            saved: T = _decode(entry["value"])
            # Before results were checked, an error reply could be saved as an empty transcript.
            doubtful = name.startswith("asr:") and not saved and not entry.get("checked")
            used = entry.get("model") or unrecorded_model
            other_model = model is not None and used is not None and used != model
            if not doubtful and not other_model and (keep is None or keep(saved)):
                return saved
        value = compute()
        if keep is None or keep(value):
            self.entries[name] = {"key": key, "value": _encode(value), "checked": True}
            if model is not None:
                self.entries[name]["model"] = model
        else:
            self.entries.pop(name, None)
        self._save()
        return value

    def _save(self) -> None:
        atomic_text(
            self.path,
            json.dumps({"version": 1, "entries": self.entries}, ensure_ascii=False, indent=2)
            + "\n",
        )


def _validate_stage(name: str, value: Any) -> None:
    if name == "summary":
        if not isinstance(value, types.MeetingSummary):
            raise ValueError("summary must be a MeetingSummary")
        if not isinstance(value.overview, str):
            raise ValueError("summary overview must be text")
        return
    cls = (
        types.TranscriptSegment
        if name.startswith("asr:")
        else types.SpeakerTurn
        if name == "diarize"
        else types.AttributedUtterance
        if name == "polish"
        else None
    )
    if cls is None or not isinstance(value, tuple):
        raise ValueError(f"invalid stage {name}")
    for item in value:
        if not isinstance(item, cls):
            raise ValueError(f"invalid {name} item")
        if not isinstance(item.start, int | float) or not isinstance(item.end, int | float):
            raise ValueError(f"invalid {name} timestamps")
        if hasattr(item, "words") and not all(
            isinstance(word, types.WordTimestamp) for word in item.words
        ):
            raise ValueError(f"invalid {name} word timestamps")


def _validate_record(record: Any) -> None:
    for field in fields(record):
        name, value = field.name, getattr(record, field.name)
        if name in {"start", "end"}:
            valid = type(value) in {int, float} and math.isfinite(value) and value >= 0
        elif name in {"words", "action_items", "key_points", "decisions"}:
            cls = (
                types.WordTimestamp
                if name == "words"
                else types.ActionItem
                if name == "action_items"
                else str
            )
            valid = isinstance(value, tuple) and all(isinstance(item, cls) for item in value)
        elif name == "overlap":
            valid = isinstance(value, bool)
        elif name in {"polished_text", "language", "owner", "due"} or (
            name == "track_id" and isinstance(record, types.SpeakerTurn)
        ):
            valid = value is None or isinstance(value, str)
        else:
            valid = isinstance(value, str)
        if not valid:
            raise ValueError(f"invalid {type(record).__name__}.{name}")
    if hasattr(record, "start") and record.end < record.start:
        raise ValueError("end precedes start")
