"""Read s16le mono PCM from a child process and place it on the host clock.

Used for the macOS ScreenCaptureKit helper and for ``parec`` on Linux. Neither
stream carries timestamps, so the clock is inferred from when bytes arrive.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from meetscribe.audio.control import PAUSE_MARGIN_SECONDS
from meetscribe.audio.sync import SyncedWavSession
from meetscribe.errors import AudioError

# A 64 KiB pipe holds 0.68 s of 48 kHz s16le. Anything later than that was not in the pipe.
JITTER_SECONDS = 0.7
# Samples wait this long, so a late burst is told apart from a real gap before they are written.
HOLD_SECONDS = 1.5
# Smaller gaps and clock drift are corrected once every read in this window agrees.
WINDOW_SECONDS = 10.0
TOLERANCE_SECONDS = 0.05


@dataclass(frozen=True, slots=True)
class PlacedAudio:
    """Samples with a host time. They were captured in [host - early, host + late]."""

    host_time: float
    samples: np.ndarray
    early: float
    late: float


class PipeClock:
    """Estimate when piped samples were captured.

    Delivery can only be late, never early. The smallest lateness seen over a
    while is therefore the clock, and a single late read says nothing. When all
    reads stay late, samples are missing (or the device runs slow) and the
    clock is anchored again.
    """

    def __init__(self, rate: int, latency: float = 0.0) -> None:
        self._rate = rate
        # The smallest delay cannot be seen from here, so allow for it after a pause.
        self._early = TOLERANCE_SECONDS + PAUSE_MARGIN_SECONDS + latency
        self._received = 0
        self._placed = 0
        self._origin: float | None = None  # Host time of sample 0.
        self._held: deque[tuple[float, float, np.ndarray]] = deque()
        self._recent: deque[tuple[float, float]] = deque()
        # Origin before the last gap, while samples may still come from before it.
        self._before_gap: float | None = None
        self._since_gap = 0

    def push(self, arrived: float, samples: np.ndarray) -> list[PlacedAudio]:
        """Add samples whose last one arrived at ``arrived``; return those now placed."""
        self._received += int(samples.size)
        origin = arrived - self._received / self._rate
        self._held.append((arrived, origin, samples))
        self._recent.append((arrived, origin))
        while self._recent[0][0] < arrived - WINDOW_SECONDS:
            self._recent.popleft()
        placed = []
        while self._held[0][0] <= arrived - HOLD_SECONDS:
            placed.append(self._place())
        return placed

    def flush(self) -> list[PlacedAudio]:
        return [self._place() for _ in range(len(self._held))]

    def _place(self) -> PlacedAudio:
        latest = min(origin for _, origin, _ in self._held)
        lowest = min(origin for _, origin in self._recent)
        if self._origin is None:
            self._origin = latest
        elif latest - self._origin > JITTER_SECONDS:
            self._before_gap = self._origin
            self._since_gap = 0
            self._origin = latest
            self._recent = deque((arrived, origin) for arrived, origin, _ in self._held)
        elif abs(lowest - self._origin) > TOLERANCE_SECONDS:
            self._origin = lowest
        _, own, samples = self._held.popleft()
        early = self._early
        if self._before_gap is not None:
            if self._since_gap >= JITTER_SECONDS * self._rate and own - latest <= TOLERANCE_SECONDS:
                self._before_gap = None
            else:
                early += max(0.0, self._origin - self._before_gap)
        placed = PlacedAudio(
            host_time=self._origin + self._placed / self._rate,
            samples=samples,
            early=early,
            late=max(0.0, latest - self._origin),
        )
        self._placed += int(samples.size)
        self._since_gap += int(samples.size)
        return placed


class PcmPipe:
    """Feed one child process's stdout into a recording session.

    Start the child with ``process_group=0``. A wrapper script and the recorder it
    started can then be stopped together, and Ctrl+C reaches only this process.
    """

    def __init__(
        self,
        proc: subprocess.Popen[bytes],
        label: str,
        session: SyncedWavSession,
        track_id: str,
        rate: int,
        *,
        source: str = "",
        latency: float = 0.0,
    ) -> None:
        self._proc = proc
        self._label = label
        self._session = session
        self._track_id = track_id
        self._rate = rate
        self._source = source  # With a name, a "Stream moved to device" message is a failure.
        self._latency = latency
        self._stopping = False
        self._ended = False
        self._notice: str | None = None
        self._moved = ""
        self._failure: str | None = None
        self._messages: deque[str] = deque(maxlen=3)
        self._threads: list[threading.Thread] = []
        self.received = 0

    def start(self) -> None:
        for name, target in (("stderr", self._drain), ("audio", self._run)):
            thread = threading.Thread(
                target=target, name=f"meetscribe-{self._track_id}-{name}", daemon=True
            )
            thread.start()
            self._threads.append(thread)

    def failure(self) -> str | None:
        """Why the stream ended by itself, or None."""
        return self._failure

    def notice(self) -> str | None:
        """Something the user should check while recording goes on, or None."""
        return self._notice

    def request_stop(self) -> None:
        self._stopping = True
        self._signal(signal.SIGTERM)

    def close(self) -> None:
        self.request_stop()
        reader = self._threads[-1] if self._threads else None
        if reader is not None:
            reader.join(timeout=2)
        if reader is None or reader.is_alive():  # Something still holds the pipe.
            self._signal(signal.SIGKILL)
        try:
            self._proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            self._signal(signal.SIGKILL)
            self._proc.wait()
        # A process that left the group may still write. The reader then closes the pipe.
        self._ended = True
        for thread in reversed(self._threads):
            thread.join(timeout=0.5)
        if not self._threads:
            for stream in (self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    stream.close()
        if self._failure and not self.received:
            raise AudioError(self._failure)

    def _signal(self, signum: int) -> None:
        if self._proc.returncode is not None:
            return  # Reaped, so the group ID may belong to others by now.
        try:
            os.killpg(self._proc.pid, signum)
        except (ProcessLookupError, PermissionError):  # No group, or only a zombie on macOS.
            self._proc.send_signal(signum)

    def _run(self) -> None:
        try:
            self._follow()
        finally:
            if self._proc.stdout is not None:
                self._proc.stdout.close()

    def _follow(self) -> None:
        try:
            self._read()
        except Exception as exc:
            self._failure = f"{self._label}: {exc}"
            self._signal(signal.SIGTERM)
            return
        if self._stopping:
            return
        try:
            code: int | str = self._proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            code = "output closed"
        self._threads[0].join(timeout=1)  # The reason is on stderr.
        detail = self._moved or "\n".join(self._messages)
        self._failure = f"{self._label} stopped ({code})" + (f": {detail}" if detail else ".")

    def _read(self) -> None:
        stdout = self._proc.stdout
        assert stdout is not None
        clock = PipeClock(self._rate, self._latency)
        block = self._rate // 10 * 2
        rest = b""
        # read1 returns what is there, so audio from before and after a stall is not one block.
        while chunk := stdout.read1(block):  # type: ignore[attr-defined]
            if self._ended:
                break
            arrived = time.monotonic()
            data = rest + chunk
            usable = len(data) - len(data) % 2
            rest = data[usable:]
            if usable:
                pcm = np.frombuffer(data[:usable], dtype="<i2").astype(np.float32) / 32768.0
                self.received += int(pcm.size)
                self._write(clock.push(arrived, pcm))
        self._write(clock.flush())

    def _write(self, placed: list[PlacedAudio]) -> None:
        for item in placed:
            if self._moved:
                return  # Samples still held may come from the other device.
            self._session.write(
                self._track_id,
                item.host_time,
                item.samples,
                self._rate,
                early=item.early,
                late=item.late,
            )

    def _drain(self) -> None:
        stderr = self._proc.stderr
        if stderr is None:
            return
        with stderr:
            rest = ""
            # parec can repeat a status with only carriage returns, so never wait for a newline.
            while raw := stderr.read1(4096):  # type: ignore[attr-defined]
                *lines, rest = re.split(r"[\r\n]", rest + raw.decode("utf-8", errors="replace"))
                rest = rest[-4096:]
                for line in lines:
                    self._message(line)
            self._message(rest)

    def _message(self, text: str) -> None:
        line = text.replace("\x1b[K", "").strip()
        if not line or line.startswith("Time: "):
            return
        self._messages.append(line[:500])
        if not self._source:
            return
        # Wording from pacat.c; the environment keeps it untranslated.
        found = re.match(r"(Connected|Stream moved) to device (\S+) \(", line)
        if found is None or found[2] in {self._source, "(null)", "unknown"}:
            return
        if found[1] == "Connected":
            # PipeWire derives this name from its graph, so a difference is not proof.
            self._notice = (
                f"The audio server reports {found[2]} instead of {self._source}. "
                "Check that this is the device you want to record."
            )
        else:
            self._moved = f"{self._source} went away and the stream moved to {found[2]}"
            self._signal(signal.SIGTERM)
