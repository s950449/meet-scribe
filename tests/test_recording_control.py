from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from meetscribe.audio.control import RecordingControl
from meetscribe.audio.sync import SyncedWavSession


def test_pause_clips_both_tracks_and_delayed_buffers(tmp_path: Path) -> None:
    now = [10.0]
    control = RecordingControl(clock=lambda: now[0])
    session = SyncedWavSession(tmp_path, sample_rate=10, control=control)
    session.write("mic", 10.0, np.ones(10), 10)
    now[0] = 11.0
    control.toggle_pause()
    now[0] = 13.0
    control.toggle_pause()
    # Delayed buffers crossing both pause boundaries use the same retained timebase.
    session.write("mic", 11.0, np.ones(30), 10)
    session.write("system", 10.0, np.ones(40), 10)
    result = session.finish(datetime.now().astimezone())
    assert {track.duration_s for track in result.tracks} == {2.0}
    assert all(stats.silence_frames == 0 for stats in session.stats().values())


def test_duration_excludes_pause_and_stop_is_explicit() -> None:
    now = [2.0]
    control = RecordingControl(clock=lambda: now[0])
    now[0] = 5.0
    control.toggle_pause()
    now[0] = 20.0
    assert control.elapsed() == 3.0
    control.toggle_pause()
    now[0] = 22.0
    assert control.elapsed() == 5.0
    control.stop()
    assert control.stopped


def test_stop_from_a_signal_handler_takes_no_lock(monkeypatch) -> None:
    import signal
    import threading

    import pytest

    import meetscribe.audio.record as record

    control = RecordingControl()
    monkeypatch.setattr(threading.Event, "set", lambda self: pytest.fail("an Event has a lock"))
    # The interrupted code may hold the lock. With a lock in the handler this would hang.
    with record._stop_on_signals(control) as ended_by, control._lock:
        signal.raise_signal(signal.SIGINT)
        assert ended_by() == signal.SIGINT
        assert control.stopped


def test_suspension_is_a_pause_that_only_a_toggle_ends() -> None:
    now = [0.0]
    control = RecordingControl(clock=lambda: now[0])
    now[0] = 2.0
    with control._lock:  # As in a signal handler that interrupts the lock's holder.
        control.suspend()
    now[0] = 5.0
    control.suspend()  # Again: still paused, from the first one on.
    assert control.paused and control.elapsed() == 2.0
    control.toggle_pause()
    now[0] = 6.0
    assert not control.paused and control.elapsed() == 3.0
    control.toggle_pause()
    control.suspend()  # During an ordinary pause.
    now[0] = 9.0
    assert control.paused and control.elapsed() == 3.0
    control.toggle_pause()
    assert not control.paused
    now[0] = 10.0
    assert control.elapsed() == 4.0


def test_suspended_time_is_absent_from_saved_audio(tmp_path: Path) -> None:
    now = [0.0]
    control = RecordingControl(clock=lambda: now[0])
    session = SyncedWavSession(tmp_path, sample_rate=10, control=control)
    now[0] = 1.0
    control.suspend()
    now[0] = 3.0
    session.write("mic", 0.0, np.ones(30), 10)
    result = session.finish(datetime.now().astimezone())
    assert [track.duration_s for track in result.tracks] == [1.0]


def test_ctrl_z_is_taken_over_only_during_a_take_and_only_by_default() -> None:
    import signal

    import pytest

    import meetscribe.audio.record as record

    if not hasattr(signal, "SIGTSTP"):
        pytest.skip("POSIX job control only")
    before = signal.getsignal(signal.SIGTSTP)
    try:
        signal.signal(signal.SIGTSTP, signal.SIG_DFL)
        control = RecordingControl()
        with record._stop_on_signals(control) as ended_by:
            assert callable(signal.getsignal(signal.SIGTSTP))  # Children inherit SIG_IGN.
            signal.raise_signal(signal.SIGTSTP)
            assert control.paused and not control.stopped and ended_by() is None
        assert signal.getsignal(signal.SIGTSTP) is signal.SIG_DFL
        for own in (signal.SIG_IGN, lambda *_: None):
            signal.signal(signal.SIGTSTP, own)
            with record._stop_on_signals(control):
                assert signal.getsignal(signal.SIGTSTP) is own
    finally:
        signal.signal(signal.SIGTSTP, before)


def test_a_later_second_sigterm_ends_the_process() -> None:
    import os
    import signal
    import subprocess
    import sys

    import pytest

    if os.name == "nt":
        pytest.skip("POSIX signals only")
    script = """
import signal
from types import SimpleNamespace
import meetscribe.audio.record as record
now = [0.0]
record.time = SimpleNamespace(monotonic=lambda: now[0])
with record._stop_on_signals(record.RecordingControl()):
    signal.raise_signal(signal.SIGHUP)
    now[0] = 1.0
    signal.raise_signal(signal.SIGTERM)  # A logout sends both.
    print("closing", flush=True)
    now[0] = 9.0
    signal.raise_signal(signal.SIGTERM)
    print("still here", flush=True)
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == -signal.SIGTERM, done.stderr
    assert done.stdout == "closing\n"


def test_wait_warns_after_the_process_did_not_run(monkeypatch) -> None:
    from types import SimpleNamespace

    import meetscribe.audio.record as record

    now = [0.0]
    control = RecordingControl(clock=lambda: now[0])
    steps = [0.1, 60.1, 0.1, 0.1]

    class Wake:
        def wait(self, seconds: float) -> None:
            now[0] += steps.pop(0)
            if not steps:
                control.stop()

    monkeypatch.setattr(record, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(record.threading, "Event", Wake)
    events = []
    record._wait(None, control=control, on_event=events.append)
    warnings = [event.message for event in events if event.status == "warning"]
    assert len(warnings) == 1 and "did not respond for 60s" in warnings[0]


@pytest.mark.parametrize("stopped", [False, True])
def test_wait_warns_when_the_take_ended_while_the_process_did_not_run(monkeypatch, stopped) -> None:
    from types import SimpleNamespace

    import meetscribe.audio.record as record

    now = [0.0]
    control = RecordingControl(clock=lambda: now[0])
    steps = [2.0, 8.0]

    class Wake:
        def wait(self, seconds: float) -> None:
            now[0] += steps.pop(0)
            if stopped and not steps:
                control.stop()

    monkeypatch.setattr(record, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(record.threading, "Event", Wake)
    events = []
    record._wait(4.0, control=control, on_event=events.append)
    warnings = [event.message for event in events if event.status == "warning"]
    assert len(warnings) == 1 and "did not respond for 8s" in warnings[0]


def test_signals_are_seen_with_many_open_files(tmp_path: Path) -> None:
    import os
    import signal

    import meetscribe.audio.record as record

    if os.name == "nt":
        pytest.skip("POSIX signals only")
    import fcntl
    import resource

    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    if limits[1] != resource.RLIM_INFINITY and limits[1] < 1200:
        pytest.skip("the system allows too few open files")
    control = RecordingControl()
    session = SyncedWavSession(tmp_path, sample_rate=10, control=control)
    take = record._Take(control, session, datetime.now().astimezone(), None)
    take.signals.add(signal.SIGTERM)
    reader, writer = os.pipe()
    high = -1
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(limits[0], 1200), limits[1]))
        high = fcntl.fcntl(reader, fcntl.F_DUPFD, 1100)
        take.wakeup = high
        take._read_signals()
        assert not control.stopped
        os.write(writer, bytes([signal.SIGTERM]))
        take._read_signals()
        assert control.stopped and take.fatal_signal == signal.SIGTERM
    finally:
        for descriptor in (reader, writer, high):
            if descriptor != -1:
                os.close(descriptor)
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)


def test_long_silence_is_written_in_short_blocks(tmp_path: Path, monkeypatch) -> None:
    blocks, live = [], []
    write = SyncedWavSession._write_locked

    def tracked(self, track_id, samples):
        blocks.append(samples.size)
        write(self, track_id, samples)

    monkeypatch.setattr(SyncedWavSession, "_write_locked", tracked)
    session = SyncedWavSession(
        tmp_path, sample_rate=100, chunk_seconds=1, on_chunk=lambda *chunk: live.append(chunk)
    )
    session.write("system", 0.0, np.ones(100), 100)
    session.write("mic", 0.0, np.ones(100), 100)
    session.write("mic", 3600.0, np.ones(150), 100)  # A gap while recording.
    result = session.finish(datetime.now().astimezone())  # The system track ended early.
    assert max(blocks) <= 150
    assert {track.duration_s for track in result.tracks} == {3601.5}
    assert [round(start) for _, start, _ in live] == [0, 0, 3600]
    assert session.stats()["system"].silence_frames == 3600.5 * 100


def test_monitor_warns_once_until_audio_recovers(tmp_path: Path) -> None:
    now = [10.0]
    control = RecordingControl(clock=lambda: now[0])
    session = SyncedWavSession(tmp_path, sample_rate=10, control=control)
    session.write("mic", 10.0, np.zeros(10), 10)
    events = session.monitor(["mic", "system"], elapsed=6.0)
    assert {e.track_id for e in events if e.status == "warning"} == {"mic", "system"}
    assert not [e for e in session.monitor(["mic", "system"], elapsed=7.0) if e.status == "warning"]
    now[0] = 17.0
    session.write("mic", 17.0, np.ones(10), 10)
    session.monitor(["mic", "system"], elapsed=7.0)
    events = session.monitor(["mic", "system"], elapsed=14.0)
    assert any(e.track_id == "mic" and e.status == "warning" for e in events)
    session.finish(datetime.now().astimezone())


def test_wait_duration_counts_only_active_time(monkeypatch) -> None:
    import meetscribe.audio.record as record

    now = [0.0]
    control = RecordingControl(clock=lambda: now[0])
    ticks = [1.0, 2.0, 12.0, 13.0]

    class Wake:
        def wait(self, seconds: float) -> None:
            now[0] = ticks.pop(0)
            if now[0] in (2.0, 12.0):
                control.toggle_pause()

    monkeypatch.setattr(record.threading, "Event", Wake)
    events = []
    record._wait(3.0, control=control, on_event=events.append)
    assert now[0] == 13.0
    assert control.elapsed() == 3.0
    assert any(event.status == "paused" for event in events)


def test_keyboard_does_not_read_redirected_input(monkeypatch) -> None:
    import meetscribe.audio.record as record

    class Redirected:
        def isatty(self) -> bool:
            return False

        def read(self, size: int) -> str:
            raise AssertionError("must not consume piped input")

    monkeypatch.setattr(record.sys, "stdin", Redirected())
    with record._keyboard(True) as read_key:
        assert read_key() == ""


def test_paused_samples_are_absent_from_saved_audio(tmp_path: Path) -> None:
    from meetscribe.audio.io import read_audio

    now = [0.0]
    control = RecordingControl(clock=lambda: now[0])
    session = SyncedWavSession(tmp_path, sample_rate=10, control=control)
    now[0] = 1.0
    control.toggle_pause()
    now[0] = 2.0
    control.toggle_pause()
    samples = np.concatenate([np.full(10, 0.2), np.full(10, 0.9), np.full(10, 0.4)])
    session.write("mic", 0.0, samples, 10)
    session.finish(datetime.now().astimezone())
    saved, _ = read_audio(tmp_path / "mic.wav")
    np.testing.assert_allclose(
        saved, np.concatenate([np.full(10, 0.2), np.full(10, 0.4)]), atol=0.0001
    )


def test_wait_disables_keyboard_for_json_sink(monkeypatch) -> None:
    from contextlib import contextmanager

    import meetscribe.audio.record as record

    control = RecordingControl()
    enabled_values = []

    @contextmanager
    def keyboard(enabled):
        enabled_values.append(enabled)
        control.stop()
        yield lambda: ""

    class Sink:
        json_events = True

        def emit(self, event):
            pass

    monkeypatch.setattr(record, "_keyboard", keyboard)
    record._wait(None, control=control, on_event=Sink().emit)
    assert enabled_values == [False]


def test_posix_keyboard_reads_burst_and_restores_terminal(monkeypatch) -> None:
    import os

    import pytest

    if os.name == "nt":
        pytest.skip("POSIX terminal only")
    import pty
    import termios

    import meetscribe.audio.record as record

    master, slave = pty.openpty()
    with os.fdopen(slave, "r") as terminal:
        monkeypatch.setattr(record.sys, "stdin", terminal)
        before = termios.tcgetattr(terminal)
        try:
            with record._keyboard(True) as read_key:
                os.write(master, b"pq")
                assert read_key() == "p"
                assert read_key() == "q"
            after = termios.tcgetattr(terminal)
            # Darwin may set the transient PENDIN bit when changing canonical mode.
            after[3] &= ~getattr(termios, "PENDIN", 0)
            before[3] &= ~getattr(termios, "PENDIN", 0)
            assert after == before
        finally:
            os.close(master)


def test_keyboard_leaves_the_terminal_alone_in_the_background(monkeypatch) -> None:
    import os

    import pytest

    if os.name == "nt":
        pytest.skip("POSIX terminal only")
    import pty
    import termios

    import meetscribe.audio.record as record

    foreground = [os.getpgrp() + 1]
    monkeypatch.setattr(record.os, "tcgetpgrp", lambda descriptor: foreground[0])
    master, slave = pty.openpty()
    with os.fdopen(slave, "r") as terminal:
        monkeypatch.setattr(record.sys, "stdin", terminal)
        before = termios.tcgetattr(terminal)
        try:
            with record._keyboard(True) as read_key:
                assert read_key() == ""
                assert termios.tcgetattr(terminal) == before
                foreground[0] = os.getpgrp()  # After fg.
                assert read_key() == ""
                os.write(master, b"p")
                assert read_key() == "p"
        finally:
            os.close(master)


def test_empty_recording_writes_no_session_manifest(tmp_path: Path) -> None:
    session = SyncedWavSession(tmp_path)
    result = session.finish(datetime.now().astimezone())
    assert result.tracks == ()
    assert list(tmp_path.iterdir()) == []


def test_duration_starts_after_device_initialization(tmp_path: Path, monkeypatch) -> None:
    import meetscribe.audio.record as record
    from meetscribe.audio.devices import AudioDevice

    now = [10.0]
    control = RecordingControl(clock=lambda: now[0])

    class Stream:
        def start(self) -> None:
            now[0] += 4.0

        def close(self) -> None:
            pass

    def opener(device, track, session, sample_rate):
        now[0] += 3.0
        return Stream()

    def wait(duration, **kwargs):
        assert duration == 2.0
        assert kwargs["control"] is control
        assert control.elapsed() == 0.0
        now[0] += 2.0
        assert control.elapsed() == 2.0

    monkeypatch.setattr(record, "_wait", wait)
    record.run_synced_recording(
        tmp_path,
        devices=[("mic", AudioDevice("m", "fake", "mic"))],
        opener=opener,
        sample_rate=10,
        duration_s=2.0,
        chunk_seconds=0.0,
        on_chunk=None,
        on_event=None,
        control=control,
    )


def test_start_timer_keeps_injected_pause_and_host_timeline() -> None:
    now = [1.0]
    control = RecordingControl(clock=lambda: now[0])
    now[0] = 2.0
    control.toggle_pause()
    now[0] = 5.0
    control.start_timer()
    assert control.paused
    assert control.elapsed() == 0.0
    now[0] = 7.0
    control.toggle_pause()
    now[0] = 8.0
    assert control.elapsed() == 1.0
    assert control.retained(1.0, 8.0) == [(1.0, 2.0, 1.0), (7.0, 8.0, 2.0)]


def test_monitor_missing_audio_after_long_pause(tmp_path: Path) -> None:
    now = [10.0]
    control = RecordingControl(clock=lambda: now[0])
    session = SyncedWavSession(tmp_path, sample_rate=10, control=control)
    session.write("mic", 10.0, np.ones(10), 10)
    now[0] = 11.0
    control.toggle_pause()
    now[0] = 111.0
    control.toggle_pause()
    session.write("mic", 111.0, np.ones(10), 10)
    now[0] = 117.0
    events = session.monitor(["mic"], elapsed=control.elapsed())
    assert any(e.status == "warning" and dict(e.data)["reason"] == "missing" for e in events)
    assert next(dict(e.data)["peak"] for e in events if e.status == "level") == 0.0
    session.finish(datetime.now().astimezone())


def test_windows_keyboard_ignores_extended_keys(monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    import meetscribe.audio.record as record

    keys = iter(["\xe0", "P", "\x00", "Q", "p", "q"])
    console = SimpleNamespace(kbhit=lambda: True, getwch=lambda: next(keys))
    monkeypatch.setitem(sys.modules, "msvcrt", console)
    monkeypatch.setattr(record, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(record.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    with record._keyboard(True) as read_key:
        assert read_key() == ""
        assert read_key() == ""
        assert read_key() == "p"
        assert read_key() == "q"
