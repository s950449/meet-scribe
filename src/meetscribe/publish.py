"""Send a finished meeting note to Slack directly, or to a webhook such as n8n.

The payload carries the structured summary from the JSON sidecar and the full
Markdown note, so the receiver can post a Slack message and attach the file
without calling an LLM again. A shared secret is sent as ``X-Meetscribe-Token``
when ``[publish].token_env`` names a set environment variable.

When the webhook cannot be reached (e.g. WireGuard is down), the payload is kept
in a private outbox and resent by ``meetscribe publish --flush``. All configs share
that outbox, so each entry records where it was going, and a flush sends only the
entries that match the current config.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shlex
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import IO

from meetscribe import files
from meetscribe.checkpoint import (
    atomic_text,
    lock_exclusive,
    make_private_dir,
    private_opener,
)
from meetscribe.config import AppConfig
from meetscribe.document import load_document
from meetscribe.errors import MeetscribeError
from meetscribe.net import (
    INVALID_URL,
    display_url,
    failure_reason,
    has_credentials,
    is_redirect,
    open_url,
    redirect_message,
)
from meetscribe.programs import expand_home
from meetscribe.slack import TARGET_PATTERN, SlackError, post_note, validate_targets

PAYLOAD_VERSION = 1
PLACEHOLDER_MARKERS = ("WIREGUARD_HOST", "YOUR-TEAM", "example.invalid")


class PublishError(MeetscribeError):
    """The receiver rejected the note or could not be reached."""

    def __init__(self, message: str, *, remaining: Sequence[str] = ()) -> None:
        super().__init__(message)
        # Slack targets not yet delivered; empty for the webhook kind.
        self.remaining = list(remaining)


@dataclass(frozen=True, slots=True)
class PublishOutcome:
    sent: bool
    queued: Path | None = None
    error: str | None = None


def default_outbox(environ: Mapping[str, str] | None = None, home: Path | None = None) -> Path:
    env = os.environ if environ is None else environ
    configured = env.get("MEETSCRIBE_OUTBOX", "").strip()
    if configured:
        return expand_home(configured, "MEETSCRIBE_OUTBOX")
    state = env.get("XDG_STATE_HOME", "").strip()
    if state:
        base = expand_home(state, "XDG_STATE_HOME")
    else:
        base = (home or Path.home()) / ".local" / "state"
    return base / "meetscribe" / "outbox"


def build_payload(markdown_path: Path, json_path: Path | None = None) -> dict[str, object]:
    if not files.is_file(markdown_path):
        raise MeetscribeError(f"Meeting note not found: {markdown_path}")
    sidecar = json_path or markdown_path.with_suffix(".json")
    document = load_document(sidecar)
    markdown = markdown_path.read_text(encoding="utf-8")
    started = document.started_at.isoformat(timespec="seconds")
    digest = hashlib.sha256(f"{started}\0{document.title}\0{markdown}".encode()).hexdigest()
    summary = document.summary
    return {
        "version": PAYLOAD_VERSION,
        "source": "meetscribe",
        "id": digest[:16],
        "title": document.title,
        "started_at": started,
        "participants": document.participants(),
        "summary": {
            "overview": summary.overview,
            "key_points": list(summary.key_points),
            "decisions": list(summary.decisions),
            "action_items": [
                {"task": item.task, "owner": item.owner, "due": item.due}
                for item in summary.action_items
            ],
        },
        "note": {"filename": markdown_path.name, "markdown": markdown},
    }


# Queue-only keys start with "_" and are never sent.
PENDING_TARGETS = "_pending_targets"
ENTRY_KIND = "_kind"
ENTRY_DESTINATION = "_destination"
# xoxb-<workspace>-<bot user>-<secret>: the two ids survive a token rotation.
SLACK_TOKEN_IDS = re.compile(r"^xoxb-(\d+)-(\d+)-")


def destination_fingerprint(config: AppConfig) -> str:
    """Identify the configured webhook, or the Slack workspace and bot, by a hash.

    A Slack token in another format is hashed whole, so rotating it changes the
    fingerprint. Slack targets are not part of it; they are stored per entry.
    """

    if config.publish.kind == "slack":
        token = config.slack_token() or ""
        ids = SLACK_TOKEN_IDS.match(token)
        identity = "\0".join(ids.groups()) if ids else token
    else:
        identity = _publish_url(config)
    return hashlib.sha256(f"{config.publish.kind}\0{identity}".encode()).hexdigest()


def send_payload(payload: Mapping[str, object], config: AppConfig) -> None:
    """Deliver one payload with the configured kind. Raises PublishError on failure."""

    check_publish_config(config)
    if config.publish.kind == "slack":
        _send_slack(payload, config)
    else:
        _send_webhook(payload, config)


def check_publish_config(config: AppConfig) -> None:
    """Raise MeetscribeError for settings that a retry cannot fix."""

    if config.publish.kind == "slack":
        validate_targets(config.publish.slack_targets)
        if not config.slack_token():
            name = config.publish.slack_token_env
            # Printed only if it cannot be a token that was put there by mistake.
            usual = re.fullmatch(r"[A-Z_][A-Z0-9_]*", name)
            where = f"${name}" if usual else "the variable named by [publish].slack_token_env"
            raise MeetscribeError(f"Set the Slack bot token in {where} (xoxb-…).")
    else:
        _publish_url(config)


def _send_webhook(payload: Mapping[str, object], config: AppConfig) -> None:
    url = _publish_url(config)
    headers = {"Content-Type": "application/json; charset=utf-8"}
    token = config.publish_token()
    if token:
        headers["X-Meetscribe-Token"] = token
    clean = {key: value for key, value in payload.items() if not key.startswith("_")}
    body = json.dumps(clean, ensure_ascii=False).encode("utf-8")
    try:
        request = urllib.request.Request(url, data=body, method="POST", headers=headers)
        with open_url(request, timeout=config.publish.timeout) as response:
            response.read()
    except urllib.error.HTTPError as exc:
        if is_redirect(exc.code):
            raise PublishError(f"Webhook {redirect_message(exc.code, '[publish].url')}") from exc
        # The reply is left out: n8n's 404 repeats the webhook path.
        raise PublishError(f"Webhook returned HTTP {exc.code}") from exc
    except (OSError, HTTPException, ValueError) as exc:
        raise PublishError(
            f"Webhook {display_url(url)} unreachable: {failure_reason(exc)}"
        ) from exc


def _send_slack(payload: Mapping[str, object], config: AppConfig) -> None:
    try:
        post_note(
            payload,
            token=config.slack_token() or "",
            targets=_slack_targets(payload, config),
            timeout=config.publish.timeout,
        )
    except SlackError as exc:
        raise PublishError(str(exc), remaining=exc.remaining) from exc


def _slack_targets(payload: Mapping[str, object], config: AppConfig) -> list[str]:
    queued = payload.get(PENDING_TARGETS)
    if isinstance(queued, list):
        return [str(item) for item in queued]
    return validate_targets(config.publish.slack_targets)


def publish_note(
    config: AppConfig,
    markdown_path: Path,
    *,
    json_path: Path | None = None,
    outbox: Path | None = None,
) -> PublishOutcome:
    """Send one note. On a network, HTTP, or Slack failure the payload is queued."""

    check_publish_config(config)
    payload = build_payload(markdown_path, json_path)
    try:
        send_payload(payload, config)
    except PublishError as exc:
        try:
            directory = outbox or default_outbox()
            queued = directory / _entry_name(payload, config)
            make_private_dir(directory)
            with _editing(directory):
                _write_entry(queued, _entry(payload, config, exc.remaining))
        except (OSError, MeetscribeError) as queue_error:
            unsent = f" Not delivered to: {', '.join(exc.remaining)}." if exc.remaining else ""
            raise MeetscribeError(
                f"{exc}.{unsent} The note was not queued ({queue_error}), "
                f"but it is still on disk: {markdown_path}"
            ) from exc
        return PublishOutcome(sent=False, queued=queued, error=str(exc))
    return PublishOutcome(sent=True)


def flush_command(config: AppConfig) -> str:
    option = f" -c {shlex.quote(str(config.config_path))}" if config.config_path else ""
    return f"meetscribe{option} publish --flush"


def flush_outbox(
    config: AppConfig,
    *,
    outbox: Path | None = None,
    send_here: Sequence[str] = (),
) -> tuple[int, list[str]]:
    """Resend the queued payloads that were meant for this config's destination.

    ``send_here`` names entries, or paths to them, to send through this config even
    though their recorded destination is missing or different. Returns the number
    sent and one line for each entry left in the queue. Only one flush runs at a time.
    """

    check_publish_config(config)
    directory = outbox or default_outbox()
    if not files.is_dir(directory):
        _forced_names(send_here, directory)
        return 0, []
    try:
        lock = _lock(directory / FLUSH_LOCK)
    except BlockingIOError as exc:
        raise MeetscribeError("Another publish --flush is already running.") from exc
    except OSError as exc:
        raise MeetscribeError(f"Cannot lock the outbox {directory}: {exc}") from exc
    with lock:
        return _flush(config, directory, _forced_names(send_here, directory))


def _forced_names(send_here: Sequence[str], directory: Path) -> set[str]:
    names = {path.name for path in pending(directory)}
    forced: set[str] = set()
    for item in send_here:
        given = Path(item)
        inside = given.name == item or given.parent.resolve() == directory.resolve()
        if not inside or given.name not in names:
            raise MeetscribeError(f"Not in the outbox {directory}: {item}")
        forced.add(given.name)
    return forced


def _flush(config: AppConfig, directory: Path, forced: set[str]) -> tuple[int, list[str]]:
    sent = 0
    errors: list[str] = []
    for path in pending(directory):
        try:
            with _editing(directory):
                raw, payload = _read_entry(path)
        except ValueError as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        reason = _mismatch(payload, config)
        if reason and path.name not in forced:
            errors.append(
                f"{path.name}: skipped, {reason}. "
                + ("" if _is_legacy(payload) else "Flush with the config it was queued under, or ")
                + "send it through this one with "
                f"{flush_command(config)} --send-here {shlex.quote(path.name)}"
            )
            continue
        remaining: list[str] = []
        try:
            send_payload(payload, config)
            sent += 1
        except PublishError as exc:
            errors.append(f"{path.name}: {exc}")
            remaining = exc.remaining
            # Nothing delivered: keep the entry, and its destination, as it was.
            if not remaining or remaining == _slack_targets(payload, config):
                continue
        try:
            # Strict, unlike _editing: without the lock this could remove a newer entry.
            with _lock(directory / EDIT_LOCK, EDIT_WAIT):
                if path.read_bytes() != raw:
                    errors.append(f"{path.name}: queued again while it was being sent")
                elif remaining:
                    _write_entry(path, _entry(payload, config, remaining))
                else:
                    path.unlink()
        except OSError as exc:
            if remaining:
                errors.append(
                    f"{path.name}: partly sent, but the queue could not be updated ({exc}). "
                    f"Not delivered to: {', '.join(remaining)}. "
                    "Another flush may repeat the targets that already have it"
                )
            elif not isinstance(exc, FileNotFoundError):
                errors.append(
                    f"{path.name}: sent, but the queue could not be updated ({exc}). "
                    "Delete the file to avoid a duplicate, unless you queued the note again"
                )
    return sent, errors


def pending(outbox: Path | None = None) -> list[Path]:
    directory = outbox or default_outbox()
    if not files.is_dir(directory):
        return []
    try:  # Path.glob would find nothing in a directory that cannot be read.
        names = fnmatch.filter(os.listdir(directory), "*.json")
    except OSError as exc:
        raise MeetscribeError(f"Cannot read the outbox {directory}: {exc.strerror}") from exc
    return sorted(directory / name for name in names)


def count_matching(config: AppConfig, outbox: Path | None = None) -> int:
    """How many queued entries a flush with this config would try to send."""

    count = 0
    for path in pending(outbox):
        try:
            _, payload = _read_entry(path)
        except ValueError:
            continue
        count += _mismatch(payload, config) is None
    return count


def _read_entry(path: Path) -> tuple[bytes, dict[str, object]]:
    """Return the raw bytes and the payload. ValueError says why it must not be sent."""

    if path.is_symlink():
        raise ValueError("skipped, symbolic links are never sent")
    try:
        raw = path.read_bytes()
        payload = json.loads(raw)
        # Text that cannot be encoded, or nesting too deep to write, cannot be sent.
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"unreadable ({exc})") from exc
    if not isinstance(payload, dict):
        raise ValueError("unreadable (not a JSON object)")
    problem = _malformed(payload)
    if problem:
        raise ValueError(f"malformed ({problem})")
    return raw, payload


def _malformed(payload: Mapping[str, object]) -> str | None:
    summary, note = payload.get("summary"), payload.get("note")
    if not isinstance(summary, dict) or not isinstance(note, dict):
        return "summary and note must be objects"
    actions = summary.get("action_items") or []
    if not isinstance(actions, list) or not all(isinstance(item, dict) for item in actions):
        return "action_items must be a list of objects"
    texts = [payload.get("title"), payload.get("started_at"), summary.get("overview") or ""]
    texts += [note.get("filename"), note.get("markdown")]
    texts += [item.get(key) or "" for item in actions for key in ("task", "owner", "due")]
    for source, key in ((payload, "participants"), (summary, "key_points"), (summary, "decisions")):
        items = source.get(key) or []
        if not isinstance(items, list):
            return f"{key} must be a list"
        texts += items
    if not all(isinstance(text, str) for text in texts):
        return "a text field is missing or is not text"
    if PENDING_TARGETS in payload:
        targets = payload[PENDING_TARGETS]
        if not isinstance(targets, list) or not targets:
            return "it lists no Slack targets"
        if not all(isinstance(item, str) and TARGET_PATTERN.match(item) for item in targets):
            return "invalid Slack targets"
    return None


def _is_legacy(payload: Mapping[str, object]) -> bool:
    return not payload.get(ENTRY_KIND) or not payload.get(ENTRY_DESTINATION)


def _mismatch(payload: Mapping[str, object], config: AppConfig) -> str | None:
    """Why a queued entry must not go to the current destination, or None."""

    kind = payload.get(ENTRY_KIND)
    recorded = payload.get(ENTRY_DESTINATION)
    if _is_legacy(payload):
        return "queued by an older version that did not record its destination"
    if kind != config.publish.kind:
        return f"queued for {kind}, but this config publishes to {config.publish.kind}"
    if recorded != destination_fingerprint(config):
        where = "Slack workspace or bot" if kind == "slack" else "webhook URL"
        return f"queued for a different {where}"
    if kind == "slack":
        targets = payload.get(PENDING_TARGETS)
        if not isinstance(targets, list):
            return "queued without its Slack targets"
        allowed = validate_targets(config.publish.slack_targets)
        other = [str(target) for target in targets if target not in allowed]
        if other:
            return f"queued for Slack targets not in this config: {', '.join(other)}"
    return None


def _entry(
    payload: Mapping[str, object], config: AppConfig, remaining: Sequence[str]
) -> dict[str, object]:
    entry = {
        **payload,
        ENTRY_KIND: config.publish.kind,
        ENTRY_DESTINATION: destination_fingerprint(config),
    }
    if remaining:
        entry[PENDING_TARGETS] = list(remaining)
    return entry


def _entry_name(payload: Mapping[str, object], config: AppConfig) -> str:
    """Differs per destination, so one config cannot overwrite another's entry."""

    targets = sorted(config.publish.slack_targets) if config.publish.kind == "slack" else []
    route = "\0".join([destination_fingerprint(config), *targets])
    suffix = hashlib.sha256(route.encode()).hexdigest()[:8]
    started = str(payload.get("started_at", "")).replace(":", "")
    # Both are safe in a payload built from a note; no other text may become part of a path.
    name = re.sub(r"[^0-9A-Za-z.+-]", "_", f"{started}-{payload['id']}")
    return f"{name[:100].lstrip('.')}-{suffix}.json"


def _publish_url(config: AppConfig) -> str:
    url = config.publish.url.strip()
    if not url:
        raise MeetscribeError(
            "Publishing is not configured. Set [publish].url in config.toml "
            'or MEETSCRIBE_PUBLISH_URL, or use kind = "slack".'
        )
    shown = display_url(url)
    if any(marker in url for marker in PLACEHOLDER_MARKERS):
        raise MeetscribeError(
            f"[publish].url still contains a placeholder: {shown}. "
            "Replace it with your n8n webhook URL."
        )
    if shown == INVALID_URL or not url.startswith(("http://", "https://")):
        raise MeetscribeError(f"[publish].url must be an http(s) URL: {shown}")
    if has_credentials(url):
        raise MeetscribeError(
            "[publish].url must not contain a user name or password. "
            "Put a shared secret in the variable named by [publish].token_env."
        )
    return url


def _write_entry(path: Path, payload: Mapping[str, object]) -> None:
    atomic_text(path, json.dumps(payload, ensure_ascii=False))


# Held for a whole flush. Publishing does not take it, so a note can always be queued.
FLUSH_LOCK = ".flush.lock"
# Held only while one entry is read or changed, never during a request.
EDIT_LOCK = ".edit.lock"
EDIT_WAIT = 5.0


def _lock(path: Path, wait: float = 0.0) -> IO[bytes]:
    """Return the locked file; closing it releases the lock."""

    deadline = time.monotonic() + wait
    handle = open(path, "a+b", opener=private_opener)  # noqa: SIM115
    while True:
        try:
            lock_exclusive(handle)
            return handle
        except BlockingIOError:
            if time.monotonic() >= deadline:
                handle.close()
                raise
            time.sleep(0.01)
        except BaseException:
            handle.close()
            raise


@contextmanager
def _editing(directory: Path) -> Iterator[None]:
    """Keep a flush and a publish from changing the same entry at once.

    Goes on without the lock if it cannot be had: losing a note would be worse.
    """

    try:
        handle = _lock(directory / EDIT_LOCK, EDIT_WAIT)
    except OSError:
        yield
        return
    with handle:
        yield
