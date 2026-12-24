"""The shared outbox must not deliver one config's notes to another's destination."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from meetscribe import publish
from meetscribe.cli import app
from meetscribe.config import AppConfig
from meetscribe.errors import MeetscribeError
from meetscribe.publish import (
    ENTRY_DESTINATION,
    ENTRY_KIND,
    PENDING_TARGETS,
    build_payload,
    destination_fingerprint,
    flush_outbox,
    pending,
    publish_note,
)
from test_publish import _config as _webhook_config
from test_publish import _note, hook  # noqa: F401
from test_slack import _config as _slack_config
from test_slack import fake_slack  # noqa: F401

DOWN = "http://127.0.0.1:9/webhook/path-secret"


@pytest.fixture
def outbox(tmp_path: Path, monkeypatch) -> Path:
    path = tmp_path / "outbox"
    monkeypatch.setenv("MEETSCRIBE_OUTBOX", str(path))
    return path


def _queue(config: AppConfig, tmp_path: Path) -> Path:
    outcome = publish_note(config, _note(tmp_path))
    assert outcome.queued is not None, outcome
    return outcome.queued


def _legacy(outbox: Path, tmp_path: Path, name: str = "old.json", **extra: object) -> Path:
    outbox.mkdir(exist_ok=True)
    path = outbox / name
    path.write_text(json.dumps({**build_payload(_note(tmp_path)), **extra}), encoding="utf-8")
    return path


def _completed(state) -> list[str]:
    return [c["channel_id"] for m, c, _ in state.calls if m == "files.completeUploadExternal"]


def test_entry_records_kind_and_fingerprint_without_secrets(
    tmp_path: Path,
    outbox: Path,
    fake_slack,  # noqa: F811
    monkeypatch,
) -> None:
    text = _queue(_webhook_config(DOWN), tmp_path).read_text(encoding="utf-8")
    assert json.loads(text)[ENTRY_KIND] == "webhook"
    assert "path-secret" not in text and "127.0.0.1" not in text

    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-111-222-tokensecret")
    config = _slack_config("C0123ABC")
    text = _queue(config, tmp_path).read_text(encoding="utf-8")
    entry = json.loads(text)
    assert entry[ENTRY_KIND] == "slack"
    assert entry[ENTRY_DESTINATION] == destination_fingerprint(config)
    assert "tokensecret" not in text and "xoxb" not in text


def test_slack_fingerprint_survives_rotation_but_not_another_workspace(monkeypatch) -> None:
    config = _slack_config("C0123ABC")

    def fingerprint(token: str) -> str:
        monkeypatch.setenv("SLACK_BOT_TOKEN", token)
        return destination_fingerprint(config)

    assert fingerprint("xoxb-111-222-old") == fingerprint("xoxb-111-222-new")
    assert fingerprint("xoxb-111-222-a") != fingerprint("xoxb-999-222-a")
    assert fingerprint("xoxb-111-222-a") != fingerprint("xoxb-111-333-a")
    # Unknown format: the whole token counts.
    assert fingerprint("xoxb-one") != fingerprint("xoxb-two")


def test_flush_skips_another_webhook_and_sends_the_matching_note(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
) -> None:
    state, url = hook
    other = _queue(_webhook_config(DOWN), tmp_path)
    state.status = 500
    mine = _queue(_webhook_config(url), tmp_path)
    assert mine != other
    state.status = 200
    state.requests.clear()

    sent, errors = flush_outbox(_webhook_config(url))
    assert sent == 1
    assert len(errors) == 1 and other.name in errors[0] and "different webhook URL" in errors[0]
    assert "path-secret" not in errors[0]
    assert pending() == [other]
    assert len(state.requests) == 1
    assert not [key for key in state.requests[0][1] if key.startswith("_")]


def test_webhook_note_is_not_flushed_to_slack(
    tmp_path: Path,
    outbox: Path,
    fake_slack,  # noqa: F811
) -> None:
    entry = _queue(_webhook_config(DOWN), tmp_path)
    sent, errors = flush_outbox(_slack_config("C0123ABC"))
    assert sent == 0 and "queued for webhook" in errors[0]
    assert fake_slack.calls == [] and pending() == [entry]


def test_slack_note_is_not_flushed_to_webhook(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
    fake_slack,  # noqa: F811
) -> None:
    state, url = hook
    fake_slack.fail_channels = {"C0123ABC"}
    entry = _queue(_slack_config("C0123ABC"), tmp_path)
    sent, errors = flush_outbox(_webhook_config(url))
    assert sent == 0 and "queued for slack" in errors[0]
    assert state.requests == [] and pending() == [entry]


def test_slack_note_needs_the_same_workspace_and_a_configured_target(
    tmp_path: Path,
    outbox: Path,
    fake_slack,  # noqa: F811
    monkeypatch,
) -> None:
    fake_slack.fail_channels = {"C0123ABC"}
    _queue(_slack_config("C0123ABC"), tmp_path)
    fake_slack.fail_channels = set()
    fake_slack.calls.clear()

    sent, errors = flush_outbox(_slack_config("C0999XYZ"))
    assert sent == 0 and "C0123ABC" in errors[0]
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-other")
    sent, errors = flush_outbox(_slack_config("C0123ABC"))
    assert sent == 0 and "different Slack workspace" in errors[0]
    assert fake_slack.calls == []

    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    assert flush_outbox(_slack_config("C0123ABC", "C0999XYZ")) == (1, [])
    assert _completed(fake_slack) == ["C0123ABC"]


def test_configs_with_different_targets_do_not_overwrite_each_other(
    tmp_path: Path,
    outbox: Path,
    fake_slack,  # noqa: F811
) -> None:
    fake_slack.fail_channels = {"C0123ABC", "C0999XYZ"}
    first = _queue(_slack_config("C0123ABC"), tmp_path)
    assert _queue(_slack_config("C0999XYZ"), tmp_path) != first
    assert _queue(_slack_config("C0123ABC"), tmp_path) == first
    assert len(pending()) == 2


def test_legacy_entry_needs_send_here(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
) -> None:
    state, url = hook
    chosen = _legacy(outbox, tmp_path)
    other = _legacy(outbox, tmp_path, "other.json", **{PENDING_TARGETS: ["C0123ABC"]})
    config = _webhook_config(url)
    sent, errors = flush_outbox(config)
    assert sent == 0 and len(errors) == 2
    assert "older version" in errors[0] and "--send-here old.json" in errors[0]
    assert state.requests == []

    with pytest.raises(MeetscribeError, match=r"typo\.json"):
        flush_outbox(config, send_here=[chosen.name, "typo.json"])
    assert state.requests == []

    sent, errors = flush_outbox(config, send_here=[str(chosen)])
    assert sent == 1 and pending() == [other]
    assert not [key for key in state.requests[0][1] if key.startswith("_")]


def test_send_here_keeps_partial_slack_progress(
    tmp_path: Path,
    outbox: Path,
    fake_slack,  # noqa: F811
) -> None:
    entry = _legacy(outbox, tmp_path)
    before = entry.read_text(encoding="utf-8")
    config = _slack_config("C0123ABC", "C0999XYZ")

    # Nothing delivered: the entry still needs an explicit choice.
    fake_slack.fail_channels = {"C0123ABC"}
    assert flush_outbox(config, send_here=[entry.name])[0] == 0
    assert entry.read_text(encoding="utf-8") == before

    fake_slack.fail_channels = {"C0999XYZ"}
    assert flush_outbox(config, send_here=[entry.name])[0] == 0
    assert json.loads(entry.read_text(encoding="utf-8"))[PENDING_TARGETS] == ["C0999XYZ"]

    fake_slack.fail_channels = set()
    fake_slack.calls.clear()
    assert flush_outbox(config) == (1, [])
    assert _completed(fake_slack) == ["C0999XYZ"]


def test_unreadable_entry_does_not_stop_the_flush(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
) -> None:
    state, url = hook
    state.status = 500
    _queue(_webhook_config(url), tmp_path)
    state.status = 200
    (outbox / "0.json").write_text("[]", encoding="utf-8")
    sent, errors = flush_outbox(_webhook_config(url))
    assert sent == 1 and len(errors) == 1 and "unreadable" in errors[0]


def test_cli_hint_names_the_config_and_exit_codes(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
) -> None:
    state, url = hook
    path = tmp_path / "my config.toml"
    path.write_text(f'[publish]\nurl = "{url}"\n', encoding="utf-8")
    other = tmp_path / "other.toml"
    other.write_text(f'[publish]\nurl = "{url}-other"\n', encoding="utf-8")
    note = _note(tmp_path)
    runner = CliRunner()

    state.status = 500
    failed = runner.invoke(app, ["-c", str(path), "publish", str(note)])
    assert failed.exit_code == 1
    assert f"meetscribe -c {shlex.quote(str(path))} publish --flush" in failed.output

    state.status = 200
    state.requests.clear()
    skipped = runner.invoke(app, ["-c", str(other), "publish", "--flush"])
    assert skipped.exit_code == 1 and "skipped" in skipped.output
    assert state.requests == []
    # A successful publish mentions the queue with the same command.
    published = runner.invoke(app, ["-c", str(path), "publish", str(note)])
    assert published.exit_code == 0
    assert f"-c {shlex.quote(str(path))} publish --flush" in published.output

    flushed = runner.invoke(app, ["-c", str(path), "publish", "--flush"])
    assert flushed.exit_code == 0, flushed.output
    assert pending() == []

    lone = runner.invoke(app, ["-c", str(path), "publish", "--send-here", "x.json"])
    assert lone.exit_code == 1 and "--flush" in lone.output


def test_cli_hint_without_config_path(tmp_path: Path, outbox: Path, monkeypatch) -> None:
    monkeypatch.setenv("MEETSCRIBE_PUBLISH_URL", DOWN)
    result = CliRunner().invoke(app, ["publish", str(_note(tmp_path))])
    assert result.exit_code == 1
    assert "meetscribe publish --flush" in result.output


def test_send_here_accepts_only_files_of_the_outbox(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
    monkeypatch,
) -> None:
    state, url = hook
    entry = _legacy(outbox, tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / entry.name).write_text(entry.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(elsewhere)
    config = _webhook_config(url)
    refused = [str(elsewhere / entry.name), f"./{entry.name}", f"/missing/{entry.name}", "", "."]
    for item in refused:
        with pytest.raises(MeetscribeError, match="Not in the outbox"):
            flush_outbox(config, send_here=[item])
    assert state.requests == [] and pending() == [entry]

    alias = tmp_path / "alias"
    alias.symlink_to(outbox)
    assert flush_outbox(config, send_here=[str(alias / entry.name)]) == (1, [])


def test_symlinked_entry_is_never_sent(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
) -> None:
    state, url = hook
    state.status = 500
    real = _queue(_webhook_config(url), tmp_path)
    state.status = 200
    state.requests.clear()
    target = tmp_path / "target.json"
    real.rename(target)
    link = outbox / "link.json"
    link.symlink_to(target)
    for names in ([], [link.name]):
        sent, errors = flush_outbox(_webhook_config(url), send_here=names)
        assert sent == 0 and "symbolic link" in errors[0]
    assert state.requests == [] and link.is_symlink() and target.exists()


def test_skip_message_is_a_runnable_command(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
) -> None:
    state, url = hook
    _legacy(outbox, tmp_path, "old note.json")
    path = tmp_path / "my config.toml"
    path.write_text(f'[publish]\nurl = "{url}"\n', encoding="utf-8")
    runner = CliRunner()
    skipped = runner.invoke(app, ["-c", str(path), "publish", "--flush"])
    expected = f"meetscribe -c {shlex.quote(str(path))} publish --flush --send-here 'old note.json'"
    assert skipped.exit_code == 1 and expected in skipped.output
    command = shlex.split(skipped.output[skipped.output.index(expected) :].splitlines()[0])
    sent = runner.invoke(app, command[1:])
    assert sent.exit_code == 0, sent.output
    assert len(state.requests) == 1


def test_queue_hint_counts_only_matching_entries(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
    monkeypatch,
) -> None:
    state, url = hook
    path = tmp_path / "config.toml"
    path.write_text(f'[publish]\nurl = "{url}"\n', encoding="utf-8")
    monkeypatch.setenv("MEETSCRIBE_CONFIG", str(path))
    _legacy(outbox, tmp_path)
    _queue(_webhook_config(DOWN), tmp_path)
    note = _note(tmp_path)
    runner = CliRunner()
    assert "queued" not in runner.invoke(app, ["publish", str(note)]).output

    state.status = 500
    failed = runner.invoke(app, ["publish", str(note)])
    assert f"meetscribe -c {shlex.quote(str(path))} publish --flush" in failed.output
    state.status = 200
    assert (
        "1 older note(s) for this destination" in runner.invoke(app, ["publish", str(note)]).output
    )


def test_send_here_requires_flush(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
    monkeypatch,
) -> None:
    state, url = hook
    entry = _legacy(outbox, tmp_path)
    monkeypatch.setenv("MEETSCRIBE_PUBLISH_URL", url)
    note = str(_note(tmp_path))
    for arguments in (["publish"], ["publish", note]):
        result = CliRunner().invoke(app, [*arguments, "--send-here", entry.name])
        assert result.exit_code == 1 and "together with --flush" in result.output
    assert state.requests == [] and pending() == [entry]


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({PENDING_TARGETS: []}, "no Slack targets"),
        ({PENDING_TARGETS: "C0123ABC"}, "no Slack targets"),
        ({PENDING_TARGETS: None}, "no Slack targets"),
        ({PENDING_TARGETS: [""]}, "invalid Slack targets"),
        ({PENDING_TARGETS: [1]}, "invalid Slack targets"),
        ({"summary": "text"}, "summary"),
        ({"summary": {"key_points": 5}}, "key_points"),
        ({"summary": {"decisions": [{"a": 1}]}}, "text field"),
        ({"summary": {"action_items": ["task"]}}, "action_items"),
        ({"summary": {"action_items": [{"task": ["x"]}]}}, "text field"),
        ({"note": "text"}, "note"),
        ({"note": {"filename": "a.md", "markdown": 5}}, "text field"),
        ({"participants": "Me"}, "participants"),
        ({"title": chr(0xD800)}, "unreadable"),
    ],
)
def test_malformed_entry_is_kept_and_the_flush_continues(
    change: dict,
    problem: str,
    tmp_path: Path,
    outbox: Path,
    fake_slack,  # noqa: F811
) -> None:
    config = _slack_config("C0123ABC")
    fake_slack.fail_channels = {"C0123ABC"}
    good = _queue(config, tmp_path)
    fake_slack.fail_channels = set()
    fake_slack.calls.clear()
    bad = outbox / "0-bad.json"
    entry = {**json.loads(good.read_text(encoding="utf-8")), **change}
    bad.write_text(json.dumps(entry), encoding="utf-8")
    before = bad.read_bytes()

    sent, errors = flush_outbox(config, send_here=[bad.name])
    assert sent == 1 and _completed(fake_slack) == ["C0123ABC"]
    assert len(errors) == 1 and bad.name in errors[0] and problem in errors[0]
    assert pending() == [bad] and bad.read_bytes() == before


def test_slack_entry_without_recorded_targets_is_skipped(
    tmp_path: Path,
    outbox: Path,
    fake_slack,  # noqa: F811
) -> None:
    config = _slack_config("C0123ABC")
    fingerprint = {ENTRY_KIND: "slack", ENTRY_DESTINATION: destination_fingerprint(config)}
    _legacy(outbox, tmp_path, **fingerprint)
    sent, errors = flush_outbox(config)
    assert sent == 0 and "without its Slack targets" in errors[0]
    assert fake_slack.calls == []


@pytest.mark.parametrize(
    "text",
    ["[" * 200_000, '{"summary":' * 50_000, "", "5", "null"],
    ids=["deep-list", "deep-object", "empty", "number", "null"],
)
def test_unparsable_entry_does_not_stop_the_flush(
    text: str,
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
) -> None:
    state, url = hook
    state.status = 500
    _queue(_webhook_config(url), tmp_path)
    state.status = 200
    bad = outbox / "0-bad.json"
    bad.write_text(text, encoding="utf-8")
    sent, errors = flush_outbox(_webhook_config(url))
    assert sent == 1 and len(errors) == 1 and "unreadable" in errors[0]
    assert pending() == [bad]


def test_second_flush_is_refused_but_publish_can_still_queue(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
    monkeypatch,
) -> None:
    state, url = hook
    config = _webhook_config(url)
    state.status = 500
    _queue(config, tmp_path)
    state.status = 200
    state.requests.clear()
    queued: list[Path] = []
    real = publish.send_payload

    def during(payload, current) -> None:
        if current is config and not queued:
            with pytest.raises(MeetscribeError, match="already running"):
                flush_outbox(config)
            started = time.monotonic()
            queued.append(_queue(_webhook_config(DOWN), tmp_path))
            assert time.monotonic() - started < 2
        real(payload, current)

    monkeypatch.setattr(publish, "send_payload", during)
    sent, errors = flush_outbox(config)
    assert sent == 1 and errors == []
    assert len(state.requests) == 1 and pending() == queued


def test_entry_queued_again_while_sending_is_kept(
    tmp_path: Path,
    outbox: Path,
    fake_slack,  # noqa: F811
    monkeypatch,
) -> None:
    config = _slack_config("C0123ABC", "C0999XYZ")
    fake_slack.fail_channels = {"C0999XYZ"}
    entry = _queue(config, tmp_path)
    fake_slack.fail_channels = set()
    newer = json.loads(entry.read_text(encoding="utf-8"))
    newer[PENDING_TARGETS] = ["C0123ABC", "C0999XYZ"]
    real = publish.send_payload

    def during(payload, current) -> None:
        real(payload, current)
        entry.write_text(json.dumps(newer), encoding="utf-8")

    monkeypatch.setattr(publish, "send_payload", during)
    sent, errors = flush_outbox(config)
    assert sent == 1 and "queued again" in errors[0]
    assert json.loads(entry.read_text(encoding="utf-8")) == newer


def test_two_flush_processes_send_each_note_once(tmp_path: Path, outbox: Path) -> None:
    bodies: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            bodies.append(self.rfile.read(int(self.headers["Content-Length"])))
            time.sleep(0.3)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/hook"
    fingerprint = destination_fingerprint(_webhook_config(url))
    for index in range(4):
        extra = {ENTRY_KIND: "webhook", ENTRY_DESTINATION: fingerprint, "id": str(index)}
        _legacy(outbox, tmp_path, f"{index}.json", **extra)
    source = str(Path(publish.__file__).parents[1])
    env = {**os.environ, "MEETSCRIBE_PUBLISH_URL": url, "PYTHONPATH": source}
    command = [sys.executable, "-m", "meetscribe", "publish", "--flush"]
    try:
        flushes = [
            subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for _ in range(2)
        ]
        outputs = [process.communicate(timeout=60)[0].decode() for process in flushes]
    finally:
        server.shutdown()
        server.server_close()
    assert sorted(json.loads(body)["id"] for body in bodies) == ["0", "1", "2", "3"]
    assert all("Traceback" not in output for output in outputs)
    assert pending() == []


def _hold_edit_lock_after_sending(outbox: Path, monkeypatch) -> list:
    held: list = []
    real = publish.send_payload

    def during(payload, current) -> None:
        try:
            real(payload, current)
        finally:
            held.append(publish._lock(outbox / publish.EDIT_LOCK))

    monkeypatch.setattr(publish, "send_payload", during)
    monkeypatch.setattr(publish, "EDIT_WAIT", 0.05)
    return held


def test_flush_keeps_a_sent_entry_when_the_edit_lock_is_taken(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
    monkeypatch,
) -> None:
    state, url = hook
    state.status = 500
    entry = _queue(_webhook_config(url), tmp_path)
    state.status = 200
    held = _hold_edit_lock_after_sending(outbox, monkeypatch)
    sent, errors = flush_outbox(_webhook_config(url))
    held[0].close()
    assert sent == 1 and pending() == [entry]
    assert len(errors) == 1 and "could not be updated" in errors[0]


def test_partial_send_without_a_queue_update_names_the_unsent_targets(
    tmp_path: Path,
    outbox: Path,
    fake_slack,  # noqa: F811
    monkeypatch,
) -> None:
    config = _slack_config("C0123ABC", "C0999XYZ")
    fake_slack.fail_channels = {"C0123ABC"}
    entry = _queue(config, tmp_path)
    fake_slack.fail_channels = {"C0999XYZ"}
    held = _hold_edit_lock_after_sending(outbox, monkeypatch)
    sent, errors = flush_outbox(config)
    held[0].close()
    assert sent == 0 and pending() == [entry]
    assert "Not delivered to: C0999XYZ." in errors[-1]
    assert "Delete" not in " ".join(errors)


def test_publish_waits_for_the_edit_lock(tmp_path: Path, outbox: Path) -> None:
    outbox.mkdir()
    lock = publish._lock(outbox / publish.EDIT_LOCK)
    note = _note(tmp_path)
    worker = threading.Thread(target=publish_note, args=(_webhook_config(DOWN), note))
    worker.start()
    worker.join(0.5)
    waiting = worker.is_alive() and pending() == []
    lock.close()
    worker.join(10)
    assert waiting and len(pending()) == 1


def test_unwritable_outbox_reports_both_errors(tmp_path: Path, outbox: Path, monkeypatch) -> None:
    outbox.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("MEETSCRIBE_PUBLISH_URL", DOWN)
    note = _note(tmp_path)

    class Result:
        markdown_path = note
        json_path = note.with_suffix(".json")

    monkeypatch.setattr("meetscribe.cli.run_meeting", lambda config, **kwargs: Result())
    runner = CliRunner()
    published = runner.invoke(app, ["publish", str(note)])
    ran = runner.invoke(app, ["run", str(tmp_path / "mic.wav"), "--publish"])
    assert (published.exit_code, ran.exit_code) == (1, 0), ran.output
    for output in (published.output, ran.output):
        assert "unreachable" in output and "was not queued" in output
        assert f"still on disk: {note}" in output


def test_unwritable_outbox_names_the_unsent_slack_targets(
    tmp_path: Path,
    outbox: Path,
    fake_slack,  # noqa: F811
) -> None:
    outbox.write_text("not a directory", encoding="utf-8")
    fake_slack.fail_channels = {"C0999XYZ"}
    with pytest.raises(MeetscribeError, match=r"Not delivered to: C0999XYZ\."):
        publish_note(_slack_config("C0123ABC", "C0999XYZ"), _note(tmp_path))


def test_only_entries_with_a_destination_suggest_their_own_config(
    tmp_path: Path,
    outbox: Path,
    hook,  # noqa: F811
) -> None:
    _, url = hook
    _queue(_webhook_config(DOWN), tmp_path)
    _legacy(outbox, tmp_path)
    _, errors = flush_outbox(_webhook_config(url))
    assert "queued under" in errors[0] and "--send-here" in errors[0]
    assert "queued under" not in errors[1]
    assert "meetscribe publish --flush --send-here old.json" in errors[1]


def test_entry_name_cannot_leave_the_outbox() -> None:
    config = _webhook_config(DOWN)
    usual = {"started_at": "2026-01-02T10:00:00+08:00", "id": "0123456789abcdef"}
    name = publish._entry_name(usual, config)
    assert name.startswith("2026-01-02T100000+0800-0123456789abcdef-")
    for bad in ("../../x", "/etc/x", "C:\\x", "a\0b", "..", "長" * 300, "x" * 300):
        for key in usual:
            name = publish._entry_name({**usual, key: bad}, config)
            assert Path(name).name == name and "\\" not in name and "\0" not in name
            assert not name.startswith(".") and len(name.encode()) < 128


def test_unknown_home_of_the_outbox_keeps_the_reason_of_the_failure(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("MEETSCRIBE_OUTBOX", "~no-such-user-here/x")
    error = "unreachable.*not queued .*Correct MEETSCRIBE_OUTBOX.*still on disk"
    with pytest.raises(MeetscribeError, match=error):
        publish_note(_webhook_config(DOWN), _note(tmp_path))
