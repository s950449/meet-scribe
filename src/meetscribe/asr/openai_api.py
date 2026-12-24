"""Whisper behind an OpenAI-compatible ``/v1/audio/transcriptions`` endpoint.

Built for LocalAI's SYCL whisper.cpp backend (scripts/start-localai.sh), and
works with any server that returns ``verbose_json`` segments. Segment times
are seconds. The audio leaves the process only for ``server_url``; keep that
on loopback for local-only runs.
"""

from __future__ import annotations

import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from http.client import HTTPException
from pathlib import Path
from typing import Any

from meetscribe.asr.common import INITIAL_PROMPT, blank_language, build_segment
from meetscribe.errors import MeetscribeError
from meetscribe.events import log_event
from meetscribe.net import (
    display_url,
    error_body,
    failure_reason,
    is_redirect,
    mask_url,
    open_url,
    redirect_message,
)
from meetscribe.text import load_json, one_line
from meetscribe.timestamps import check_seconds
from meetscribe.types import AsrCapabilities, ProgressEvent, TranscriptSegment

DEFAULT_SERVER_URL = "http://127.0.0.1:8080/v1"
# Long tracks are transcribed in one request; allow for a slow first load.
DEFAULT_TIMEOUT = 3600.0

Poster = Callable[[str, dict[str, str], Path, float], dict[str, Any]]


class OpenAIApiWhisperAsr:
    name = "openai-api"

    def __init__(
        self,
        *,
        model: str,
        language: str = "zh",
        server_url: str = "",
        timeout: float = DEFAULT_TIMEOUT,
        poster: Poster | None = None,
    ) -> None:
        self.model = model
        self.language = language
        self.server_url = (server_url.strip() or DEFAULT_SERVER_URL).rstrip("/")
        self.timeout = timeout
        self._poster = poster or _post

    def capabilities(self) -> AsrCapabilities:
        return AsrCapabilities(streaming=False, word_timestamps=False, device="server")

    def transcribe(
        self,
        audio: Path,
        *,
        track_id: str,
        language: str | None = None,
        on_event: Callable[[ProgressEvent], None] | None = None,
    ) -> list[TranscriptSegment]:
        chosen = language if language is not None else blank_language(self.language)
        url = f"{self.server_url}/audio/transcriptions"
        fields = {
            "model": self.model,
            "response_format": "verbose_json",
            "prompt": INITIAL_PROMPT,
        }
        if chosen:
            fields["language"] = chosen
        if on_event is not None:
            on_event(log_event("asr", f"POST {display_url(url)}", model=self.model, track=track_id))
        payload = self._poster(url, fields, audio, self.timeout)
        try:
            return parse_verbose_json(payload, track_id, chosen)
        except MeetscribeError as exc:
            # The server's message can repeat the URL, and with it a password.
            raise MeetscribeError(mask_url(str(exc), self.server_url)) from None


def parse_verbose_json(
    payload: dict[str, Any],
    track_id: str,
    language: str | None = None,
) -> list[TranscriptSegment]:
    """Read segments, or the full text. Silence is an empty list or text, not a missing one."""

    rows = payload.get("segments")
    text = payload.get("text")
    if payload.get("error"):
        detail = one_line(str(payload["error"]))[:300]
        raise MeetscribeError(f"ASR server reported an error: {detail}")
    if not isinstance(rows, list) and not isinstance(text, str):
        raise MeetscribeError("ASR server returned neither segments nor text")
    segments: list[TranscriptSegment] = []
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise MeetscribeError("ASR server returned a segment without text")
            built = build_segment(
                row["text"],
                _seconds(row.get("start")),
                _seconds(row.get("end")),
                track_id,
                language=language,
            )
            if built is not None:
                segments.append(built)
    if not segments and isinstance(text, str):
        duration = _seconds(payload.get("duration"))
        built = build_segment(text, 0.0, duration, track_id, language=language)
        if built is not None:
            segments.append(built)
    return segments


def _seconds(value: object) -> float:
    return 0.0 if value is None else max(0.0, check_seconds(value))


def _post(url: str, fields: dict[str, str], audio: Path, timeout: float) -> dict[str, Any]:
    body, content_type = _multipart(fields, audio)
    server_url = url.removesuffix("/audio/transcriptions")
    try:
        request = urllib.request.Request(
            url, data=body, method="POST", headers={"Content-Type": content_type}
        )
        with open_url(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        if is_redirect(exc.code):
            raise MeetscribeError(
                f"ASR server {redirect_message(exc.code, '[asr].server_url')}."
            ) from exc
        detail = mask_url(error_body(exc), server_url)[:500]
        raise MeetscribeError(f"ASR server returned HTTP {exc.code}: {detail}") from exc
    except (OSError, HTTPException, ValueError) as exc:
        raise MeetscribeError(
            f"ASR request to {display_url(url)} failed: {failure_reason(exc)}. "
            "Is scripts/start-localai.sh running?"
        ) from exc
    try:
        payload = load_json(raw)
    except ValueError as exc:
        text = mask_url(raw.decode("utf-8", "replace"), server_url)[:200]
        raise MeetscribeError(f"ASR server returned non-JSON: {text}") from exc
    if not isinstance(payload, dict):
        raise MeetscribeError("ASR server returned an unexpected payload")
    return payload


def _multipart(fields: dict[str, str], audio: Path) -> tuple[bytes, str]:
    boundary = f"meetscribe-{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    filename = audio.name.replace('"', "_")
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="{filename}"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
    )
    parts.append(audio.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"
