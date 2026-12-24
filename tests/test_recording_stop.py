"""How a take ends: slow devices, repeated Ctrl+C, failing helpers, and outside control."""

import signal
import threading
from pathlib import Path

import numpy as np
import pytest

import meetscribe.audio.record as record
from meetscribe.audio.control import RecordingControl
from meetscribe.audio.devices import AudioDevice
from meetscribe.audio.io import read_audio
from meetscribe.errors import AudioError

DEVICES = [("mic", AudioDevice("1", "m", "mic")), ("system", AudioDevice("2", "s", "monitor"))]


class Stream:
    received = 1

    def __init__(self, session, track) -> None:
        self.session, self.track = session, track
        self.closed = False
        self.reason = None

    def feed(self, at: float, level: float = 0.3) -> None:
        self.session.write(self.track, at, np.full(10, level, dtype=np.float32), 10)

    def failure(self):
        return self.reason

    def close(self) -> None:
        self.closed = True


def run(tmp_path, streams, control, *, factory=Stream, events=None, **kwargs):
    def opener(device, track, session, rate):
        streams[track] = factory(session, track)
        return streams[track]

    return record.run_synced_recording(
        tmp_path,
        devices=DEVICES,
        opener=opener,
        sample_rate=10,
        duration_s=None,
        chunk_seconds=0,
        on_chunk=None,
        on_event=events.append if events is not None else None,
        control=control,
        **kwargs,
    )


def test_no_track_keeps_audio_while_another_stream_closes(tmp_path: Path, monkeypatch) -> None:
    now = [0.0]
    control = RecordingControl(clock=lambda: now[0])
    streams = {}

    class SlowMic(Stream):
        def close(self) -> None:
            super().close()
            if self.track == "mic":
                now[0] = 5.0
                streams["system"].feed(0.5)  # Captured half before, half after the stop.
                streams["system"].feed(3.0, 0.9)

    def wait(duration, **kwargs):
        for stream in streams.values():
            stream.feed(0.0)
        now[0] = 1.0

    monkeypatch.setattr(record, "_wait", wait)
    result = run(tmp_path, streams, control, factory=SlowMic)
    assert [track.duration_s for track in result.tracks] == [1.0, 1.0]
    assert read_audio(tmp_path / "system.wav")[0].max() < 0.5
    assert all(stream.closed for stream in streams.values())


def test_repeated_ctrl_c_still_closes_every_stream_and_finishes(tmp_path: Path) -> None:
    streams = {}
    before = signal.getsignal(signal.SIGINT)

    class Interrupted(Stream):
        def close(self) -> None:
            signal.raise_signal(signal.SIGINT)
            super().close()

    class Events(list):
        def append(self, event) -> None:
            if event.status == "recording" and not self:
                for stream in streams.values():
                    stream.feed(0.0)
                super().append(event)
                signal.raise_signal(signal.SIGINT)

    result = run(tmp_path, streams, None, factory=Interrupted, events=Events())
    assert len(result.tracks) == 2
    assert all(stream.closed for stream in streams.values())
    assert (tmp_path / "session.json").is_file()
    assert signal.getsignal(signal.SIGINT) is before


def test_a_close_that_hangs_does_not_block_the_take(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(record, "CLOSE_TIMEOUT", 0.05)
    release = threading.Event()
    streams, events = {}, []

    class Hanging(Stream):
        def close(self) -> None:
            if self.track == "mic":
                release.wait(10)
                self.feed(0.0)
            super().close()

    def wait(duration, **kwargs):
        for stream in streams.values():
            stream.feed(0.0)

    monkeypatch.setattr(record, "_wait", wait)
    result = run(tmp_path, streams, None, factory=Hanging, events=events)
    assert streams["system"].closed
    assert len(result.tracks) == 2
    assert any(e.track_id == "mic" and "did not close" in e.message for e in events)
    size = (tmp_path / "mic.wav").stat().st_size
    release.set()
    for thread in threading.enumerate():
        if thread.name == "meetscribe-close":
            thread.join(10)
    assert (tmp_path / "mic.wav").stat().st_size == size


def test_ctrl_c_while_devices_open_cancels(tmp_path: Path) -> None:
    streams, events = {}, []

    class Early(Stream):
        def start(self) -> None:
            self.feed(0.0)
            signal.raise_signal(signal.SIGINT)

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, streams, None, factory=Early, events=events)
    assert str(tmp_path) in events[-1].message
    assert list(streams) == ["mic"]
    assert streams["mic"].closed


@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_termination_finishes_the_take_and_exits(tmp_path: Path, name: str) -> None:
    if not hasattr(signal, name):
        pytest.skip(f"no {name} on this platform")
    signum = getattr(signal, name)
    streams, messages = {}, []

    class Events(list):
        def append(self, event) -> None:
            messages.append(event.message)
            if event.status == "recording":
                for stream in streams.values():
                    stream.feed(0.0)
                signal.raise_signal(signum)
                raise OSError("the terminal is gone")

    with pytest.raises(SystemExit) as caught:
        run(tmp_path, streams, None, events=Events())
    assert caught.value.code == 128 + signum
    assert all(stream.closed for stream in streams.values())
    assert (tmp_path / "session.json").is_file()
    assert name in messages[-1] and str(tmp_path) in messages[-1]
    assert signal.getsignal(signum) is signal.SIG_DFL


@pytest.mark.parametrize("handler", [signal.SIG_IGN, lambda signum, frame: None])
def test_termination_handlers_of_a_caller_are_left_alone(tmp_path: Path, handler) -> None:
    seen = []

    class Look(Stream):
        def start(self) -> None:
            seen.append(signal.getsignal(signal.SIGTERM))
            self.session.control.stop()

    previous = signal.signal(signal.SIGTERM, handler)
    try:
        run(tmp_path, {}, None, factory=Look)
        assert signal.getsignal(signal.SIGTERM) is handler
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert seen == [handler, handler]


def test_no_signal_handler_is_installed_outside_the_main_thread(tmp_path: Path) -> None:
    seen = []

    class Look(Stream):
        def start(self) -> None:
            seen.append([signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)])
            self.session.control.stop()

    before = [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)]
    worker = threading.Thread(target=run, args=(tmp_path, {}, None), kwargs={"factory": Look})
    worker.start()
    worker.join(10)
    assert seen == [before, before]


@pytest.mark.parametrize("on", ["write", "finish"])
def test_full_disk_is_reported_and_the_take_completed(tmp_path: Path, monkeypatch, on) -> None:
    streams, full = {}, []
    write = record.SyncedWavSession._write_locked

    def limited(self, track_id, samples):
        if full:
            raise OSError(28, "No space left on device")
        write(self, track_id, samples)

    monkeypatch.setattr(record.SyncedWavSession, "_write_locked", limited)
    control = RecordingControl()

    class Events(list):
        def append(self, event) -> None:
            if event.status == "recording" and not full:
                streams["mic"].feed(0.0)
                streams["mic"].feed(1.0)
                streams["system"].feed(0.0)
                full.append(True)
                if on == "finish":
                    control.stop()  # The shorter track cannot be padded.
                else:
                    with pytest.raises(AudioError):
                        streams["mic"].feed(2.0)

    with pytest.raises(AudioError, match="No space left") as caught:
        run(tmp_path, streams, control, events=Events())
    assert str(tmp_path) in str(caught.value)
    assert (tmp_path / "session.json").is_file()
    assert read_audio(tmp_path / "mic.wav")[0].size == 20
    assert all(stream.closed for stream in streams.values())


def test_stream_that_never_worked_ends_the_take_and_keeps_the_mic(tmp_path: Path) -> None:
    streams = {}

    class Denied(Stream):
        def start(self) -> None:
            if self.track == "mic":
                self.feed(0.0)
            else:
                self.received = 0
                self.reason = "helper stopped (1): Screen Recording permission denied"

    with pytest.raises(AudioError, match="permission denied") as caught:
        run(tmp_path, streams, None, factory=Denied)
    assert str(tmp_path) in str(caught.value)
    assert read_audio(tmp_path / "mic.wav")[0].size == 10
    assert (tmp_path / "session.json").is_file()


def test_stream_that_fails_later_is_reported_while_the_mic_goes_on(tmp_path: Path) -> None:
    streams, warned = {}, []
    control = RecordingControl()

    class Events(list):
        def append(self, event) -> None:
            super().append(event)
            if event.status == "recording":
                streams["mic"].feed(0.0)
                streams["system"].feed(0.0)
                streams["system"].reason = "helper stopped (5): display gone"
            if event.status == "warning" and "display gone" in event.message:
                warned.append(event)
                streams["mic"].feed(1.0)
                assert not control.stopped
                control.stop()

    result = run(tmp_path, streams, control, events=Events())
    assert len(warned) == 1
    assert "Other tracks keep recording" in warned[0].message
    assert len(result.tracks) == 2


def test_control_from_another_thread_reaches_the_platform_recorder(tmp_path: Path) -> None:
    from meetscribe.audio.linux import LinuxCapture
    from meetscribe.config import AppConfig, CaptureSettings
    from meetscribe.pipeline import record_audio
    from meetscribe.registry import BackendSpec, Registry

    ready = threading.Event()

    def opener(device, track, session, rate):
        session.write(track, 0.0, np.ones(rate, dtype=np.float32), rate)
        if track == "system":
            ready.set()

    registry = Registry()
    registry.register(
        BackendSpec(
            kind="capture",
            name="fake",
            description="",
            device="fake",
            implemented=True,
            factory=lambda config: LinuxCapture(
                source_lister=lambda: [device for _, device in DEVICES], stream_opener=opener
            ),
        )
    )
    control = RecordingControl()
    config = AppConfig(capture=CaptureSettings(backend="fake"))
    results = []
    worker = threading.Thread(
        target=lambda: results.append(
            record_audio(config, tmp_path / "take", registry=registry, control=control)
        )
    )
    worker.start()
    assert ready.wait(10)
    control.toggle_pause()
    control.stop()
    worker.join(10)
    assert results == [tmp_path / "take"]


@pytest.mark.parametrize("platform", ["linux", "macos", "windows"])
def test_every_platform_recorder_accepts_a_control(tmp_path: Path, platform: str) -> None:
    from meetscribe.audio.linux import LinuxCapture
    from meetscribe.audio.macos import MacOSCapture
    from meetscribe.audio.windows import WindowsCapture

    seen = []

    def opener(device, track, session, rate):
        seen.append(session.control)

    loopback = AudioDevice("2", "Speakers [Loopback]", "loopback")
    capture = {
        "linux": lambda: LinuxCapture(
            source_lister=lambda: [device for _, device in DEVICES], stream_opener=opener
        ),
        "macos": lambda: MacOSCapture(mic_opener=opener, system_opener=opener),
        "windows": lambda: WindowsCapture(
            device_lister=lambda: ([DEVICES[0][1], loopback], "m", "Speakers"),
            stream_opener=opener,
        ),
    }[platform]()
    control = RecordingControl()
    control.stop()
    capture.record(tmp_path, control=control)
    assert seen == [control, control]
