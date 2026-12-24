"""JSON sidecar for a meeting. ``summarize`` reads this and rewrites the Markdown."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from meetscribe import files
from meetscribe.checkpoint import atomic_text
from meetscribe.errors import MeetscribeError
from meetscribe.text import load_json, replace_surrogates
from meetscribe.timestamps import check_seconds
from meetscribe.types import (
    ActionItem,
    AttributedUtterance,
    MeetingDocument,
    MeetingSummary,
    WordTimestamp,
)

SCHEMA_VERSION = 1


def dump_document(document: MeetingDocument, path: Path) -> None:
    payload = document_to_dict(document)
    atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def is_sidecar(path: Path) -> bool:
    """Whether meetscribe wrote this JSON file for a note."""
    try:
        data = load_json(path.read_bytes())
    except (OSError, ValueError):
        return False
    return (
        isinstance(data, dict)
        and isinstance(data.get("utterances"), list)
        and isinstance(data.get("started_at"), str)
    )


def load_document(path: Path) -> MeetingDocument:
    try:
        if not files.is_file(path):
            raise MeetscribeError(f"Meeting JSON not found: {path}")
        data = load_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MeetscribeError(f"Meeting JSON is invalid: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise MeetscribeError(f"Meeting JSON must be an object: {path}")
    try:
        return document_from_dict(data)
    except MeetscribeError as exc:
        raise MeetscribeError(f"{exc} (in {path})") from exc


def document_to_dict(document: MeetingDocument) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "title": document.title,
        "started_at": document.started_at.isoformat(timespec="seconds"),
        "summary": {
            "overview": document.summary.overview,
            "key_points": list(document.summary.key_points),
            "decisions": list(document.summary.decisions),
            "action_items": [
                {"task": item.task, "owner": item.owner, "due": item.due}
                for item in document.summary.action_items
            ],
        },
        "utterances": [
            {
                "speaker_id": utterance.speaker_id,
                "text": utterance.text,
                "polished_text": utterance.polished_text,
                "start": round(utterance.start, 3),
                "end": round(utterance.end, 3),
                "track_id": utterance.track_id,
                "overlap": utterance.overlap,
                "words": [
                    {"text": word.text, "start": round(word.start, 3), "end": round(word.end, 3)}
                    for word in utterance.words
                ],
            }
            for utterance in document.utterances
        ],
        "speaker_map": dict(document.speaker_map),
    }
    return replace_surrogates(payload)


def document_from_dict(data: dict[str, object]) -> MeetingDocument:
    try:
        data = replace_surrogates(data)
    except RecursionError as exc:
        raise MeetscribeError("Meeting JSON is nested too deeply") from exc
    summary_raw = data.get("summary") or {}
    if not isinstance(summary_raw, dict):
        raise MeetscribeError("Meeting JSON summary must be an object")
    # Strict, because summarize writes the document back over the file it came from.
    utterances_raw = data.get("utterances")
    if not isinstance(utterances_raw, list) or not all(
        isinstance(item, dict) and isinstance(item.get("text"), str) for item in utterances_raw
    ):
        raise MeetscribeError("Meeting JSON utterances must be a list of objects with text")
    speaker_map = data.get("speaker_map") or {}
    if not isinstance(speaker_map, dict):
        raise MeetscribeError("Meeting JSON speaker_map must be an object")
    started = data.get("started_at")
    if not isinstance(started, str):
        raise MeetscribeError("Meeting JSON is missing started_at")
    try:
        started_at = datetime.fromisoformat(started)
    except ValueError as exc:
        raise MeetscribeError(f"Meeting JSON has an invalid started_at: {started[:40]!r}") from exc
    return MeetingDocument(
        title=str(data.get("title") or "會議"),
        started_at=started_at,
        summary=_summary(summary_raw),
        utterances=tuple(_utterance(item) for item in utterances_raw),
        speaker_map={str(key): str(value) for key, value in speaker_map.items()},
    )


def _summary(data: dict[str, object]) -> MeetingSummary:
    return MeetingSummary(
        overview=str(data.get("overview") or ""),
        key_points=tuple(str(item) for item in _summary_list(data, "key_points")),
        decisions=tuple(str(item) for item in _summary_list(data, "decisions")),
        action_items=tuple(_action(item) for item in _summary_list(data, "action_items")),
    )


def _summary_list(data: dict[str, object], key: str) -> list[Any]:
    value = data.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise MeetscribeError(f"Meeting JSON summary {key} must be a list")
    if key == "action_items":
        if not all(isinstance(item, dict) and isinstance(item.get("task"), str) for item in value):
            raise MeetscribeError(f"Meeting JSON summary {key} must be objects with a task text")
    elif not all(isinstance(item, str) for item in value):
        raise MeetscribeError(f"Meeting JSON summary {key} must be texts")
    return value


def _action(data: dict[str, object]) -> ActionItem:
    owner = data.get("owner")
    due = data.get("due")
    return ActionItem(
        task=str(data.get("task") or ""),
        owner=str(owner) if owner else None,
        due=str(due) if due else None,
    )


def _utterance(data: dict[str, object]) -> AttributedUtterance:
    words_raw = data.get("words") or []
    words: list[WordTimestamp] = []
    if isinstance(words_raw, list):
        for word in words_raw:
            if not isinstance(word, dict):
                continue
            words.append(
                WordTimestamp(
                    text=str(word.get("text") or ""),
                    start=_json_float(word.get("start")),
                    end=_json_float(word.get("end")),
                )
            )
    polished = data.get("polished_text")
    return AttributedUtterance(
        speaker_id=str(data.get("speaker_id") or "UNKNOWN"),
        text=str(data["text"]),
        start=_json_float(data.get("start")),
        end=_json_float(data.get("end")),
        track_id=str(data.get("track_id") or "mic"),
        overlap=bool(data.get("overlap") or False),
        polished_text=str(polished) if isinstance(polished, str) else None,
        words=tuple(words),
    )


def _json_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return 0.0
    return check_seconds(value)
