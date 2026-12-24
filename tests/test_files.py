"""A path that cannot be examined is never taken for a missing one, on any Python version."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from meetscribe import files
from meetscribe.asr.models import resolve_ggml_file
from meetscribe.audio.file_input import FileInput
from meetscribe.audio.take import claim_recording, ensure_unused, listed_tracks
from meetscribe.checkpoint import Checkpoint
from meetscribe.cli import app
from meetscribe.config import AppConfig, load_config
from meetscribe.errors import AudioError, MeetscribeError
from meetscribe.hub import shadow_note
from meetscribe.mcp_server import TranscriptionJobs
from meetscribe.pipeline import run_meeting
from meetscribe.programs import find_whisper_cli
from meetscribe.publish import build_payload, flush_outbox, pending, publish_note
from test_hub import MAIN, SMALL, FakeHub, _fetch, hub  # noqa: F401
from test_output_files import NoAsr
from test_pipeline import _write_silence
from test_publish import _config, _note, hook  # noqa: F401
from test_scripts import _convert_mlx, _script, download  # noqa: F401


@pytest.fixture
def lock() -> Iterator[Callable[[Path, int], None]]:
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("permissions do not stop this user")
    locked: list[Path] = []

    def apply(directory: Path, mode: int = 0o600) -> None:
        directory.chmod(mode)
        locked.append(directory)

    yield apply
    for directory in locked:
        directory.chmod(0o700)


def _resume(room: Path) -> None:
    work = room.parent / "work"
    work.mkdir()
    (work / "checkpoint.json").symlink_to(room / "checkpoint.json")
    Checkpoint(work, resume=True)


def test_missing_is_only_what_is_known_to_be_missing(tmp_path: Path, lock) -> None:
    room = tmp_path / "room"
    room.mkdir()
    note = room / "a"
    note.write_text("x")
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "gone")
    assert files.exists(note) and files.is_file(note) and not files.is_dir(note)
    assert files.is_dir(room) and not files.is_file(room)
    for path in (room / "b", note / "below", link, tmp_path / "null\0"):
        assert not (files.exists(path) or files.is_file(path) or files.is_dir(path))
    assert files.exists(link, follow_symlinks=False)
    lock(room)
    for check in (files.exists, files.is_file, files.is_dir):
        with pytest.raises(MeetscribeError, match=r"Cannot access .*room.*: Permission denied"):
            check(note)


@pytest.mark.parametrize(
    "use",
    [
        ensure_unused,
        listed_tracks,
        _resume,
        lambda room: build_payload(room / "a.md"),
        lambda room: load_config(room / "config.toml"),
        lambda room: resolve_ggml_file("", "large-v3-turbo", room),
        lambda room: find_whisper_cli(str(room / "whisper-cli")),
        lambda room: TranscriptionJobs(room.parent / "jobs").start(str(room / "mic.wav")),
    ],
    ids=["take", "manifest", "checkpoint", "note", "config", "model", "whisper-cli", "mcp"],
)
def test_every_check_names_the_permission(tmp_path: Path, lock, use) -> None:
    room = tmp_path / "room"
    room.mkdir()
    lock(room)
    with pytest.raises(MeetscribeError, match=r"Cannot access .*/.*: Permission denied"):
        use(room)


def test_system_track_is_not_skipped(tmp_path: Path, lock) -> None:
    session, room = tmp_path / "session", tmp_path / "room"
    session.mkdir()
    room.mkdir()
    _write_silence(session / "mic.wav")
    _write_silence(room / "system.wav")
    (session / "system.wav").symlink_to(room / "system.wav")
    lock(room)
    with pytest.raises(MeetscribeError, match=r"system\.wav: Permission denied"):
        FileInput(session).record(tmp_path / "raw")


def _keep_audio_run(tmp_path: Path) -> None:
    run_meeting(
        AppConfig(),
        mic=tmp_path / "mic.wav",
        output=tmp_path / "a.md",
        asr=NoAsr(),
        do_polish=False,
        do_summary=False,
        keep_audio=True,
    )


@pytest.mark.parametrize("name", ["a.md", "a.json", "a.audio"])
def test_output_link_is_refused_before_recognition(tmp_path: Path, lock, name: str) -> None:
    room = tmp_path / "room"
    room.mkdir()
    (room / "target").write_text("mine")
    (tmp_path / name).symlink_to(room / "target")
    _write_silence(tmp_path / "mic.wav")
    lock(room)
    problem = "already exists" if name == "a.audio" else "Permission denied"
    with pytest.raises(MeetscribeError, match=problem):
        _keep_audio_run(tmp_path)
    assert (tmp_path / name).is_symlink()


@pytest.mark.parametrize("target", ["gone", "a.audio"], ids=["dangling", "loop"])
def test_audio_link_without_target_is_refused_before_recognition(
    tmp_path: Path, target: str
) -> None:
    (tmp_path / "a.audio").symlink_to(tmp_path / target)
    _write_silence(tmp_path / "mic.wav")
    with pytest.raises(AudioError, match="Audio output already exists"):
        _keep_audio_run(tmp_path)
    assert (tmp_path / "a.audio").is_symlink()
    assert not (tmp_path / "gone").exists() and not (tmp_path / "a.md").exists()


@pytest.mark.parametrize("name", ["mic.wav", "system.wav", "session.json"])
def test_dangling_link_counts_as_a_take(tmp_path: Path, name: str) -> None:
    room, target = tmp_path / "room", tmp_path / "gone"
    room.mkdir()
    (room / name).symlink_to(target)
    with pytest.raises(AudioError, match="already holds a recording"):
        ensure_unused(room)
    with pytest.raises(AudioError, match="already holds a recording"), claim_recording(room):
        pytest.fail("the directory was claimed")
    if name == "session.json":
        with pytest.raises(AudioError, match="Cannot read"):
            listed_tracks(room)
    assert [path.name for path in room.iterdir()] == [name]
    assert not target.exists()


def test_model_name_that_cannot_be_looked_up_gives_no_hint(
    tmp_path: Path, lock, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "acme").mkdir()
    (tmp_path / "acme" / "model").mkdir()
    assert shadow_note("acme/model")
    lock(tmp_path / "acme")
    assert shadow_note("acme/model") is None
    assert shadow_note("x" * 300) is None


@pytest.mark.parametrize("mode", [0o600, 0o300])
def test_outbox_that_cannot_be_read_is_not_empty(
    tmp_path: Path,
    lock,
    hook,  # noqa: F811
    mode: int,
) -> None:
    _, url = hook
    room = tmp_path / "room"
    outbox = room / "outbox"
    outbox.mkdir(parents=True)
    (outbox / "old.json").write_text("{}")
    lock(room if mode == 0o600 else outbox, mode)
    config = _config(url)
    for use in (lambda: pending(outbox), lambda: flush_outbox(config, outbox=outbox)):
        with pytest.raises(MeetscribeError, match=r"outbox.*Permission denied"):
            use()
    assert publish_note(config, _note(tmp_path), outbox=outbox).sent


def test_delivered_note_with_an_unreadable_outbox_is_a_warning(
    tmp_path: Path,
    lock,
    hook,  # noqa: F811
    monkeypatch,
) -> None:
    _, url = hook
    room = tmp_path / "room"
    room.mkdir()
    monkeypatch.setenv("MEETSCRIBE_OUTBOX", str(room / "outbox"))
    monkeypatch.setenv("MEETSCRIBE_PUBLISH_URL", url)
    note = _note(tmp_path)
    lock(room)
    result = CliRunner().invoke(app, ["publish", str(note)])
    assert result.exit_code == 0, result.output
    assert "Published" in result.output and "may still be queued" in result.output


@pytest.mark.parametrize("part", ["", "refs", "snapshots", "snapshots/" + MAIN, "blobs"])
def test_unreadable_model_cache_is_not_downloaded_again(
    hub: FakeHub,  # noqa: F811
    lock,
    part: str,
) -> None:
    model = "acme/model"
    copy = hub.store(model, MAIN)
    folder = copy.parents[1]
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text(MAIN)
    (folder / "blobs").mkdir()
    (copy / "model.bin").rename(folder / "blobs" / "1")
    (copy / "model.bin").symlink_to(folder / "blobs" / "1")
    lock(folder / part)
    with pytest.raises(MeetscribeError, match=r"[Pp]ermission"):
        _fetch(model, [])
    assert hub.calls == []


def test_scripts_name_the_permission(
    download,  # noqa: F811
    tmp_path: Path,
    lock,
    monkeypatch,
) -> None:
    room = tmp_path / "room"
    room.mkdir()
    (tmp_path / "out").symlink_to(room / "out")
    lock(room)
    with pytest.raises(SystemExit, match=r"Cannot access .*Permission denied"):
        _convert_mlx(tmp_path, monkeypatch, "raise SystemExit(3)")
    with pytest.raises(SystemExit, match=r"Cannot access .*Permission denied"):
        _script("hf_snapshot").snapshot(str(room / "model"), "", allow_pickle=False)
    (tmp_path / "snapshot" / "pytorch_model.bin").symlink_to(room / "weights")
    with pytest.raises(SystemExit, match=r"Cannot access .*Permission denied"):
        _script("hf_snapshot").snapshot("acme/x", "", allow_pickle=False, pickle_first=True)
