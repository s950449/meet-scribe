import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from meetscribe.audio.linux import LinuxCapture
from meetscribe.audio.live import LiveWorker, make_live_callback
from meetscribe.audio.sync import SyncedWavSession
from meetscribe.config import AppConfig, CaptureSettings
from meetscribe.pipeline import record_audio
from meetscribe.registry import BackendSpec, Registry
from meetscribe.types import TranscriptSegment

CHUNK = np.ones(100, dtype=np.float32)


class Sink:
    def __init__(self) -> None:
        self.messages = []

    def emit(self, event) -> None:
        self.messages.append(event.message or "")


def test_slow_asr_never_holds_up_or_changes_the_recording(tmp_path: Path) -> None:
    release, started = threading.Event(), threading.Event()
    threads = set()

    def slow(track, start, samples):
        threads.add(threading.current_thread())
        started.set()
        assert release.wait(10)

    sink = Sink()
    worker = LiveWorker(slow, sink, capacity=2)

    def take(directory, on_chunk):
        session = SyncedWavSession(
            directory, sample_rate=1000, chunk_seconds=0.1, on_chunk=on_chunk
        )
        for n in range(50):
            session.write("mic", n / 10, np.full(100, (n + 1) / 100, dtype=np.float32), 1000)
            if n == 0 and on_chunk:
                assert started.wait(10)
        session.finish(datetime.now().astimezone())
        return (directory / "mic.wav").read_bytes()

    live = take(tmp_path / "live", worker)  # Finishes while ASR is still in its first chunk.
    assert not release.is_set()
    release.set()
    worker.close()
    assert live == take(tmp_path / "plain", None)
    assert threads == {worker._thread}
    assert sum("falling behind" in message for message in sink.messages) == 1


def test_close_discards_the_queue_and_waits_for_the_current_chunk() -> None:
    release, started = threading.Event(), threading.Event()
    done = []

    def transcribe(track, start, samples):
        started.set()
        assert release.wait(10)
        done.append(start)

    worker = LiveWorker(transcribe, Sink())
    for start in range(3):
        worker("mic", start, CHUNK)
    assert started.wait(10)
    closer = threading.Thread(target=worker.close)
    closer.start()
    while not worker._closed:
        pass
    release.set()
    closer.join(10)
    assert not closer.is_alive() and not worker._thread.is_alive()
    assert done == [0]
    worker("mic", 9, CHUNK)  # Late audio after close is ignored.


@pytest.mark.parametrize("error", [RuntimeError("no GPU"), ValueError("bad")])
def test_asr_failure_is_reported_once(error: Exception) -> None:
    class Broken:
        calls = 0

        def transcribe(self, *args, **kwargs):
            self.calls += 1
            raise error

    asr, sink = Broken(), Sink()
    callback = make_live_callback(asr, "zh", sink, 16000)
    for start in range(3):
        callback("mic", start, CHUNK)
    assert asr.calls == 1
    assert [str(error) in message for message in sink.messages] == [True]


def test_model_warning_comes_once_with_live(tmp_path: Path) -> None:
    from meetscribe.audio.devices import AudioDevice
    from meetscribe.events import log_event

    calls = []

    class Substitute:
        def transcribe(self, *args, on_event, track_id, **kwargs):
            calls.append(track_id)
            on_event(log_event("asr", "Using turbo instead", status="warning"))
            return []

    def opener(device, track, session, rate):
        session.write(track, 0.0, np.full(rate, 0.3, dtype=np.float32), rate)

    devices = [AudioDevice("1", "m", "mic"), AudioDevice("2", "s", "monitor")]
    capture = LinuxCapture(source_lister=lambda: devices, stream_opener=opener, chunk_seconds=0.5)
    registry = Registry()
    for kind, backend in (("asr", Substitute()), ("capture", capture)):
        registry.register(
            BackendSpec(
                kind=kind,
                name="fake",
                description="",
                device="fake",
                implemented=True,
                factory=lambda config, backend=backend: backend,
            )
        )
    config = AppConfig(capture=CaptureSettings(backend="fake"))
    config.asr.backend = "fake"
    sink = Sink()
    record_audio(config, tmp_path / "take", registry=registry, duration_s=0, live=True, sink=sink)
    assert len(calls) > 1
    assert sink.messages.count("Using turbo instead") == 1


def test_run_shows_a_warning_of_the_live_text_only_once(tmp_path: Path, monkeypatch) -> None:
    from typer.testing import CliRunner

    from meetscribe import cli
    from meetscribe.errors import MeetscribeError
    from meetscribe.events import log_event

    def warn(*args, sink, **kwargs):
        sink.emit(log_event("asr", "Using turbo instead", status="warning"))
        return tmp_path

    def stop(*args, **kwargs):
        warn(*args, **kwargs)
        raise MeetscribeError("stopped here")

    monkeypatch.setattr(cli, "record_audio", warn)
    monkeypatch.setattr(cli, "run_meeting", stop)
    result = CliRunner().invoke(cli.app, ["run", "--live", "-o", str(tmp_path / "note.md")])
    assert "stopped here" in result.output
    assert result.output.count("Using turbo instead") == 1


def test_live_recording_survives_failing_asr_and_stops_its_worker(tmp_path: Path) -> None:
    from meetscribe.audio.devices import AudioDevice

    class Broken:
        def transcribe(self, *args, **kwargs):
            raise RuntimeError("no GPU")

    def opener(device, track, session, rate):
        session.write(track, 0.0, np.full(rate, 0.3, dtype=np.float32), rate)

    devices = [AudioDevice("1", "m", "mic"), AudioDevice("2", "s", "monitor")]
    registry = Registry()
    for kind, factory in (
        ("asr", lambda config: Broken()),
        (
            "capture",
            lambda config: LinuxCapture(
                source_lister=lambda: devices, stream_opener=opener, chunk_seconds=0.1
            ),
        ),
    ):
        registry.register(
            BackendSpec(
                kind=kind,
                name="fake",
                description="",
                device="fake",
                implemented=True,
                factory=factory,
            )
        )
    config = AppConfig(capture=CaptureSettings(backend="fake"))
    config.asr.backend = "fake"
    earlier = set(threading.enumerate())  # A failed test may have left a worker.
    results = [
        record_audio(config, tmp_path / name, registry=registry, duration_s=0, live=live)
        for name, live in (("live", True), ("plain", False))
    ]
    for name in ("mic.wav", "system.wav"):
        assert (results[0] / name).read_bytes() == (results[1] / name).read_bytes()
    new = set(threading.enumerate()) - earlier
    assert not [thread for thread in new if thread.name == "meetscribe-live"]


def test_worker_transcribes_on_its_own_thread() -> None:
    seen = threading.Event()

    class Asr:
        def transcribe(self, path, *, track_id, language, on_event):
            assert threading.current_thread().name == "meetscribe-live"
            return [TranscriptSegment("你好", 0.2, 0.8, track_id)]

    class Signal(Sink):
        def emit(self, event) -> None:
            super().emit(event)
            seen.set()

    sink = Signal()
    worker = LiveWorker(make_live_callback(Asr(), "zh", sink, 16000), sink)
    worker("mic", 5.0, CHUNK)
    assert seen.wait(10)
    worker.close()
    assert sink.messages == ["[mic 5.2] 你好"]
