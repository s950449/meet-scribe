"""One take per directory. Every stream here is fake; no audio device is opened."""

import errno
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from meetscribe.audio.devices import AudioDevice
from meetscribe.audio.file_input import FileInput
from meetscribe.audio.linux import LinuxCapture
from meetscribe.audio.record import run_synced_recording
from meetscribe.audio.sync import SyncedWavSession
from meetscribe.checkpoint import Checkpoint
from meetscribe.cli import app
from meetscribe.config import AppConfig, CaptureSettings
from meetscribe.errors import AudioError, MeetscribeError
from meetscribe.pipeline import record_audio, run_meeting, summarize_file
from meetscribe.registry import BackendSpec, Registry
from test_pipeline import FakeAsr, FakeSummarizer, MemorySink, _write_silence

DEVICES = [
    AudioDevice("m", "fake mic", "mic"),
    AudioDevice("s", "fake.monitor", "monitor"),
]


class Opener:
    """Write one buffer to each track in ``tracks``, then optionally fail."""

    def __init__(self, tracks=("mic", "system"), fail=None, level=0.5, during=None):
        self.tracks, self.fail, self.level, self.during = tracks, fail, level, during
        self.opened = []

    def __call__(self, device, track_id, session, sample_rate):
        self.opened.append(track_id)
        if self.during is not None:
            self.during()
        if track_id in self.tracks:
            samples = np.full(sample_rate // 10, self.level, dtype=np.float32)
            session.write(track_id, 0.0, samples, sample_rate)
        if track_id == self.fail:
            raise AudioError("device failed")
        return object()


def take(directory, opener):
    return run_synced_recording(
        directory,
        devices=[("mic", DEVICES[0]), ("system", DEVICES[1])],
        opener=opener,
        sample_rate=16000,
        duration_s=0,
        chunk_seconds=0.0,
        on_chunk=None,
        on_event=None,
    )


def fake_registry(opener):
    registry = Registry()
    registry.register(
        BackendSpec(
            kind="capture",
            name="fake",
            description="test double",
            device="fake",
            implemented=True,
            factory=lambda config: LinuxCapture(
                sample_rate=16000, source_lister=lambda: DEVICES, stream_opener=opener
            ),
        )
    )
    return registry


def fake_config(**kwargs):
    return AppConfig(capture=CaptureSettings(backend="fake"), **kwargs)


def contents(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def meeting(tmp_path, mic, **kwargs):
    options = {"output": tmp_path / "note.md", "work_dir": tmp_path / "work", **kwargs}
    options.setdefault("asr", FakeAsr())
    return run_meeting(AppConfig(), mic=mic, do_polish=False, do_summary=False, **options)


@pytest.mark.parametrize("name", ["mic.wav", "system.wav", "session.json"])
def test_existing_take_is_refused_before_any_stream_opens(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_bytes(b"earlier meeting")
    before = contents(tmp_path)
    opener = Opener()
    with pytest.raises(MeetscribeError, match="--output-dir"):
        take(tmp_path, opener)
    with pytest.raises(MeetscribeError, match="--output-dir"):
        record_audio(fake_config(), tmp_path, registry=fake_registry(opener), duration_s=0)
    assert opener.opened == []
    assert contents(tmp_path) == before


def test_earlier_system_audio_cannot_enter_a_new_note(tmp_path: Path) -> None:
    room = tmp_path / "room"
    take(room, Opener())
    before = contents(room)
    with pytest.raises(MeetscribeError, match="already holds a recording"):
        take(room, Opener(tracks=("mic",), level=0.1))
    assert contents(room) == before

    second = tmp_path / "second"
    take(second, Opener(tracks=("mic",), level=0.1))
    # Directories already mixed by an older version: the manifest decides.
    (second / "system.wav").write_bytes(before["system.wav"])
    result = meeting(tmp_path, second)
    assert "gRPC" not in result.markdown_path.read_text(encoding="utf-8")
    assert (second / "system.wav").read_bytes() == before["system.wav"]


def test_second_simultaneous_recorder_is_refused(tmp_path: Path) -> None:
    other = Opener(level=0.1)
    refused = []

    def second_recorder():
        with pytest.raises(MeetscribeError, match="Another recorder"):
            take(tmp_path, other)
        refused.append(True)

    # Runs while the first recorder holds the directory but has written nothing.
    result = take(tmp_path, Opener(tracks=("system",), during=second_recorder))
    assert refused
    assert other.opened == []
    assert [track.track_id for track in result.tracks] == ["system"]


def test_failed_start_without_audio_can_be_retried(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="device failed"):
        take(tmp_path, Opener(tracks=(), fail="system"))
    assert not (tmp_path / "session.json").exists()
    take(tmp_path, Opener())
    assert (tmp_path / "system.wav").is_file()


def test_failure_after_audio_keeps_the_partial_take(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="device failed"):
        take(tmp_path, Opener(tracks=("mic",), fail="system"))
    assert [track.track_id for track in FileInput(tmp_path).record(tmp_path).tracks] == ["mic"]
    with pytest.raises(AudioError, match="already holds"):
        take(tmp_path, Opener())


def test_session_never_truncates_an_existing_wav(tmp_path: Path) -> None:
    (tmp_path / "mic.wav").write_bytes(b"earlier meeting")
    session = SyncedWavSession(tmp_path, sample_rate=10)
    with pytest.raises(AudioError, match="overwrite"):
        session.write("mic", 0.0, np.ones(10), 10)
    assert (tmp_path / "mic.wav").read_bytes() == b"earlier meeting"


def test_default_takes_are_separate_and_reported(tmp_path: Path, monkeypatch) -> None:
    import meetscribe.audio.take as module

    class Clock:
        @staticmethod
        def now():
            return datetime(2026, 1, 2, 3, 4, 5)

    monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.chdir(tmp_path)
    sink = MemorySink()
    registry = fake_registry(Opener())
    paths = [
        record_audio(fake_config(), registry=registry, duration_s=0, sink=sink) for _ in range(2)
    ]
    assert paths == [Path("recording/20260102-030405"), Path("recording/20260102-030405-2")]
    started = [e for e in sink.events if e.stage == "capture" and e.status == "start"]
    for path, event in zip(paths, started, strict=True):
        assert (path / "session.json").is_file()
        assert str(path) in event.message
        assert dict(event.data)["output_dir"] == str(path)


def test_run_names_the_new_take_when_processing_fails(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    def record(config, output_dir, **kwargs):
        assert output_dir is None
        return record_audio(
            fake_config(), output_dir, registry=fake_registry(Opener()), duration_s=0
        )

    class BrokenAsr(FakeAsr):
        def transcribe(self, *args, **kwargs):
            raise MeetscribeError("ASR failed")

    asr = [BrokenAsr(), FakeAsr()]
    monkeypatch.setattr("meetscribe.cli.record_audio", record)
    monkeypatch.setattr(
        "meetscribe.cli.run_meeting",
        lambda config, **kwargs: run_meeting(config, asr=asr.pop(0), **{**kwargs, "do_summary": 0}),
    )
    options = ["--no-polish", "--no-publish", "-o", "note.md"]
    runner = CliRunner()
    failed = runner.invoke(app, ["run", *options])
    assert failed.exit_code == 1
    (directory,) = Path("recording").iterdir()
    assert f'source "{directory}"' in failed.output
    resumed = runner.invoke(
        app, ["run", str(directory), "--resume", "--work-dir", "note.md.work", *options]
    )
    assert resumed.exit_code == 0, resumed.output
    assert list(Path("recording").iterdir()) == [directory]


def manifest(directory, tracks):
    (directory / "session.json").write_text(json.dumps({"sample_rate": 16000, "tracks": tracks}))


@pytest.mark.parametrize(
    ("tracks", "message"),
    [
        ({"mic": {}, "system": {}}, "system.wav"),
        ({"system": {}}, "no mic track"),
        ({"mic": {}, "../outside": {}}, "unknown track"),
        (["mic"], "does not list"),
    ],
)
def test_manifest_problems_are_errors(tmp_path: Path, tracks, message: str) -> None:
    _write_silence(tmp_path / "outside.wav")
    session = tmp_path / "session"
    session.mkdir()
    _write_silence(session / "mic.wav")
    manifest(session, tracks)
    with pytest.raises(AudioError, match=message):
        FileInput(session).record(tmp_path)


def test_unreadable_manifest_is_an_error(tmp_path: Path) -> None:
    _write_silence(tmp_path / "mic.wav")
    (tmp_path / "session.json").write_text("{")
    with pytest.raises(AudioError, match="Cannot read"):
        FileInput(tmp_path).record(tmp_path)


def test_deeply_nested_manifest_is_an_error(tmp_path: Path) -> None:
    _write_silence(tmp_path / "mic.wav")
    (tmp_path / "session.json").write_text("[" * 200_000)
    with pytest.raises(AudioError, match="Cannot read"):
        FileInput(tmp_path).record(tmp_path)


def test_take_finished_by_another_recorder_before_the_lock_is_kept(
    tmp_path: Path, monkeypatch
) -> None:
    def lock_after_other_take(handle):
        (tmp_path / "mic.wav").write_bytes(b"other take")

    monkeypatch.setattr("meetscribe.audio.take.lock_exclusive", lock_after_other_take)
    opener = Opener()
    with pytest.raises(AudioError, match="already holds"):
        take(tmp_path, opener)
    assert opener.opened == []
    assert (tmp_path / "mic.wav").read_bytes() == b"other take"


def test_lock_failure_that_is_not_contention_is_reported_as_itself(
    tmp_path: Path, monkeypatch
) -> None:
    def unsupported(handle):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr("meetscribe.audio.take.lock_exclusive", unsupported)
    monkeypatch.setattr("meetscribe.checkpoint.lock_exclusive", unsupported)
    with pytest.raises(AudioError, match="No locks available"):
        take(tmp_path, Opener())
    with pytest.raises(MeetscribeError, match="No locks available"):
        Checkpoint(tmp_path / "work", resume=False)


def test_windows_lock_reports_contention(tmp_path: Path, monkeypatch) -> None:
    code = [errno.EACCES]

    def locking(descriptor, mode, size):
        raise OSError(code[0], "lock failed")

    monkeypatch.setattr("meetscribe.checkpoint.sys", SimpleNamespace(platform="win32"))
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(LK_NBLCK=2, locking=locking))
    with pytest.raises(AudioError, match="Another recorder"):
        take(tmp_path, Opener())
    code[0] = errno.EIO
    with pytest.raises(AudioError, match="lock failed"):
        take(tmp_path, Opener())


def test_stopping_before_any_audio_leaves_the_directory_usable(tmp_path: Path) -> None:
    assert take(tmp_path, Opener(tracks=())).tracks == ()
    assert [path.name for path in tmp_path.iterdir()] == [".recording.lock"]
    take(tmp_path, Opener())
    assert (tmp_path / "session.json").is_file()


@pytest.mark.parametrize("chosen", [None, "mine"])
def test_failed_device_selection_removes_only_its_own_directory(
    tmp_path: Path, monkeypatch, chosen: str | None
) -> None:
    monkeypatch.chdir(tmp_path)
    if chosen is not None:
        Path(chosen).mkdir()
    registry = Registry()
    registry.register(
        BackendSpec(
            kind="capture",
            name="fake",
            description="test double",
            device="fake",
            implemented=True,
            factory=lambda config: LinuxCapture(source_lister=lambda: []),
        )
    )
    with pytest.raises(AudioError):
        record_audio(fake_config(), Path(chosen) if chosen else None, registry=registry)
    if chosen is None:
        assert list(Path("recording").iterdir()) == []
    else:
        assert Path(chosen).is_dir()


def test_keep_audio_leaves_out_an_earlier_meeting(tmp_path: Path) -> None:
    mic, system = tmp_path / "a.wav", tmp_path / "b.wav"
    _write_silence(mic)
    _write_silence(system)
    meeting(tmp_path, mic, system=system)
    meeting(tmp_path, mic, keep_audio=True)
    assert [path.name for path in (tmp_path / "note.audio").iterdir()] == ["mic.wav"]
    assert system.is_file()


def test_normalized_audio_is_private_and_removed_after_each_run(tmp_path: Path) -> None:
    mic = tmp_path / "a.wav"
    _write_silence(mic)
    seen = []

    class Asr(FakeAsr):
        def transcribe(self, audio, **kwargs):
            seen.append(audio)
            assert audio.is_file()
            if os.name != "nt":
                assert audio.parent.stat().st_mode & 0o077 == 0
            if len(seen) == 1:
                raise MeetscribeError("ASR failed")
            return super().transcribe(audio, **kwargs)

    asr = Asr()
    with pytest.raises(MeetscribeError, match="ASR failed"):
        meeting(tmp_path, mic, asr=asr)
    meeting(tmp_path, mic, asr=asr, resume=True)
    assert seen[0].parent != seen[1].parent
    assert {path.name for path in (tmp_path / "work").iterdir()} == {".lock", "checkpoint.json"}


@pytest.mark.parametrize("layout", ["both", "system", "added", "directory link", "file link"])
def test_work_directory_never_changes_user_audio(tmp_path: Path, layout: str) -> None:
    mic = tmp_path / "other.wav"
    _write_silence(mic)
    work, audio = tmp_path / "work", tmp_path / "work" / "audio"
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    names = ["system.wav"] if layout in ("system", "added") else ["mic.wav", "system.wav"]
    # A checkpoint from an earlier run proves nothing about who wrote audio/.
    meeting(tmp_path, mic)
    if layout == "directory link":
        audio.symlink_to(recordings, target_is_directory=True)
    else:
        audio.mkdir()
    for name in names:
        if layout == "file link":
            (recordings / name).write_bytes(b"user recording")
            (audio / name).symlink_to(recordings / name)
        else:
            (audio / name).write_bytes(b"user recording")
    if layout == "added":
        _write_silence(audio / "mic.wav")  # Normalized copy from an earlier version.
    before = contents(audio)

    meeting(tmp_path, mic, resume=True)
    meeting(tmp_path, mic)
    assert contents(audio) == before
    assert audio.is_symlink() == (layout == "directory link")
    assert all((audio / name).is_symlink() == (layout == "file link") for name in names)
    assert not list(work.glob(".normalized-*"))


@pytest.mark.parametrize("kind", ["user file", "two tracks"])
def test_private_directory_cleanup_removes_only_this_runs_tracks(tmp_path: Path, kind) -> None:
    mic, system = tmp_path / "a.wav", tmp_path / "b.wav"
    _write_silence(mic)
    _write_silence(system)
    work = tmp_path / "work"

    class Asr(FakeAsr):
        def transcribe(self, audio, **kwargs):
            if kind == "user file":
                (audio.parent / "system.wav").write_bytes(b"user file")
            return super().transcribe(audio, **kwargs)

    if kind == "two tracks":
        meeting(tmp_path, mic, asr=Asr(), system=system)
        assert not list(work.glob(".normalized-*"))
        return
    meeting(tmp_path, mic, asr=Asr())
    (left,) = work.glob(".normalized-*")
    assert contents(left) == {"system.wav": b"user file"}


def test_normalizing_that_fails_on_the_second_track_leaves_no_audio(
    tmp_path: Path, monkeypatch
) -> None:
    import meetscribe.audio.base as base

    mic, system = tmp_path / "a.wav", tmp_path / "b.wav"
    _write_silence(mic)
    _write_silence(system)
    prepare = base.prepare_track

    def fail_on_system(src, dest, track_id):
        prepared = prepare(src, dest, track_id)
        if track_id == "system":
            assert (dest.parent / "mic.wav").is_file()
            raise AudioError("disk full")
        return prepared

    monkeypatch.setattr(base, "prepare_track", fail_on_system)
    with pytest.raises(AudioError, match="disk full"):
        meeting(tmp_path, mic, system=system)
    assert not list((tmp_path / "work").glob(".normalized-*"))


def test_recording_nothing_is_an_error(tmp_path: Path) -> None:
    sink = MemorySink()
    registry = fake_registry(Opener(tracks=()))
    with pytest.raises(AudioError, match="Nothing was recorded"):
        record_audio(fake_config(), tmp_path, registry=registry, duration_s=0, sink=sink)
    assert not [event for event in sink.events if event.status == "done"]
    record_audio(fake_config(), tmp_path, registry=fake_registry(Opener()), duration_s=0)
    assert (tmp_path / "session.json").is_file()


@pytest.mark.parametrize("name", ["session.md", "session"])
def test_note_cannot_replace_a_manifest(tmp_path: Path, name: str) -> None:
    room, other = tmp_path / "room", tmp_path / "other.wav"
    take(room, Opener())
    _write_silence(other)
    before = contents(room)
    note = meeting(tmp_path, other).json_path
    for source in (room, room / "mic.wav", other):
        with pytest.raises(AudioError, match=r"overwrite .*session\.json"):
            meeting(tmp_path, source, output=room / name)
    with pytest.raises(AudioError, match=r"overwrite .*session\.json"):
        summarize_file(AppConfig(), note, output=room / name, summarizer=FakeSummarizer())
    with pytest.raises(AudioError, match=r"overwrite .*session\.json"):
        summarize_file(AppConfig(), room / "session.json", summarizer=FakeSummarizer())
    assert contents(room) == before
    meeting(tmp_path, other, output=room / "session.json")  # Becomes session.json.md.
    assert contents(room)["session.json"] == before["session.json"]


def test_directory_without_manifest_does_not_gain_a_false_one(tmp_path: Path) -> None:
    room = tmp_path / "room"
    room.mkdir()
    _write_silence(room / "mic.wav")
    with pytest.raises(AudioError, match=r"overwrite .*session\.json"):
        meeting(tmp_path, room, output=room / "session.md")
    meeting(tmp_path, room)


def test_note_named_session_can_be_written_again(tmp_path: Path) -> None:
    mic = tmp_path / "a.wav"
    _write_silence(mic)
    for _ in range(2):
        result = meeting(tmp_path, mic, output=tmp_path / "session.md")
    summarize_file(AppConfig(), result.json_path, summarizer=FakeSummarizer())
