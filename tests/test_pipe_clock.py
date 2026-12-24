"""Placing untimestamped PCM on the host clock, with invented arrival times."""

import io
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from meetscribe.audio.control import RecordingControl
from meetscribe.audio.io import read_audio
from meetscribe.audio.pipe import PcmPipe, PipeClock
from meetscribe.audio.sync import SyncedWavSession

RATE = 1000
BLOCK = 20  # 20 ms, about one ScreenCaptureKit buffer


def record(tmp_path: Path, chunks, control=None):
    """Write (arrival, level) chunks through the clock and return the saved samples."""
    session = SyncedWavSession(tmp_path, sample_rate=RATE, control=control)
    clock = PipeClock(RATE)
    placed = []
    for arrival, level in chunks:
        placed += clock.push(arrival, np.full(BLOCK, level, dtype=np.float32))
    for item in placed + clock.flush():
        session.write(
            "system", item.host_time, item.samples, RATE, early=item.early, late=item.late
        )
    session.finish(datetime.now().astimezone())
    samples, _ = read_audio(tmp_path / "system.wav")
    return samples, session.stats()["system"]


def steady(start: float, seconds: float, level: float = 0.2):
    count = round(seconds * RATE / BLOCK)
    return [(start + (n + 1) * BLOCK / RATE, level) for n in range(count)]


def test_stalls_up_to_the_pipe_capacity_change_nothing(tmp_path: Path) -> None:
    chunks = steady(0, 60)
    late = [(max(at, (at // 5) * 5 + 0.68), level) for at, level in chunks]  # Every 5 s.
    samples, stats = record(tmp_path, late)
    assert (stats.silence_frames, stats.dropped_frames) == (0, 0)
    assert samples.size == 60 * RATE


def test_late_first_reads_do_not_shift_the_track() -> None:
    clock = PipeClock(RATE)
    placed = []
    for arrival, level in steady(0, 5):
        placed += clock.push(max(arrival, 0.6), np.full(BLOCK, level, dtype=np.float32))
    assert placed[0].host_time == pytest.approx(0.0, abs=0.001)


def test_helper_stall_becomes_silence_and_later_audio_is_in_place(tmp_path: Path) -> None:
    samples, stats = record(tmp_path, [*steady(0, 5), *steady(10, 5, 0.6)])
    assert stats.silence_frames == pytest.approx(5 * RATE, abs=BLOCK)
    assert stats.dropped_frames == 0
    assert np.flatnonzero(samples > 0.5)[0] == pytest.approx(10 * RATE, abs=BLOCK)


def test_no_paused_speech_is_kept_after_a_stall(tmp_path: Path) -> None:
    now = [0.0]
    control = RecordingControl(clock=lambda: now[0])
    for at in (15.0, 18.0):
        now[0] = at
        control.toggle_pause()
    # 5 s stall at 5 s, then a pause from 15 s to 18 s with loud speech in it.
    chunks = [*steady(0, 5), *steady(10, 5), *steady(15, 3, 0.9), *steady(18, 5)]
    samples, stats = record(tmp_path, chunks, control)
    assert samples.max() < 0.5
    assert samples.size == pytest.approx(20 * RATE, abs=BLOCK)
    # The stall, and the margin that is dropped after a pause.
    assert stats.silence_frames == pytest.approx(5.3 * RATE, abs=BLOCK)


@pytest.mark.parametrize("backlog", [0.0, 0.3, 0.68])
def test_pause_inside_a_stall_keeps_nothing_doubtful(tmp_path: Path, backlog: float) -> None:
    now = [0.0]
    control = RecordingControl(clock=lambda: now[0])
    for at in (5.0, 9.0):
        now[0] = at
        control.toggle_pause()
    # Speech captured during the pause sat in the pipe until the reader came back at 10 s.
    spoken = [(10.0, 0.9)] * round(backlog * RATE / BLOCK)
    samples, _ = record(tmp_path, [*steady(0, 5), *spoken, *steady(10, 5)], control)
    assert samples.max() < 0.5


@pytest.mark.parametrize("latency", [0.0, 0.1, 0.29])
def test_delayed_speech_from_just_before_resume_is_dropped(tmp_path: Path, latency: float) -> None:
    now = [0.0]
    control = RecordingControl(clock=lambda: now[0])
    for at in (5.0, 8.0):
        now[0] = at
        control.toggle_pause()
    spoken = [*steady(0, 5), *steady(5, 3, 0.9), *steady(8, 5)]
    samples, _ = record(tmp_path, [(at + latency, level) for at, level in spoken], control)
    assert samples.max() < 0.5


def test_small_gap_never_keeps_paused_speech(tmp_path: Path) -> None:
    now = [0.0]
    control = RecordingControl(clock=lambda: now[0])
    for at in (6.0, 8.0):
        now[0] = at
        control.toggle_pause()
    chunks = [*steady(0, 5), *steady(5.4, 0.6), *steady(6, 2, 0.9), *steady(8, 20)]
    samples, stats = record(tmp_path, chunks, control)
    assert samples.max() < 0.5
    assert samples.size == pytest.approx(26 * RATE, abs=60)
    assert stats.silence_frames > 0.3 * RATE


@pytest.mark.parametrize("speed", [1 + 800e-6, 1 - 800e-6])
def test_slow_drift_is_corrected(tmp_path: Path, speed: float) -> None:
    seconds = 900
    chunks = [(at * speed, level) for at, level in steady(0, seconds)]
    samples, stats = record(tmp_path, chunks)
    assert samples.size == pytest.approx(seconds * speed * RATE, abs=0.08 * RATE)
    corrected = stats.silence_frames + stats.dropped_frames
    assert corrected == pytest.approx(0.72 * RATE, abs=0.08 * RATE)


def test_split_samples_are_joined(tmp_path: Path) -> None:
    pcm = (np.arange(4000) % 3000).astype("<i2").tobytes()

    class Stdout(io.BytesIO):
        def read1(self, size: int = -1) -> bytes:
            return super().read1(min(size, 77))  # Odd, so samples straddle reads.

    session = SyncedWavSession(tmp_path, sample_rate=RATE)
    PcmPipe(SimpleNamespace(stdout=Stdout(pcm)), "fake", session, "system", RATE)._read()
    session.finish(datetime.now().astimezone())
    samples, _ = read_audio(tmp_path / "system.wav")
    np.testing.assert_allclose(samples * 32768, np.arange(4000) % 3000, atol=1.1)
