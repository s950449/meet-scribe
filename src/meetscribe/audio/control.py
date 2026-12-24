"""Thread-safe recording controls and a shared pause timeline."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

# Audio reaches us later than it was spoken. After a pause this much is dropped on top of any
# latency a device reports, because it may have been said before the user resumed.
PAUSE_MARGIN_SECONDS = 0.25


class RecordingControl:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.started = clock()
        self._lock = threading.Lock()
        self._pauses: list[tuple[float, float | None]] = []
        self._stopped_at: float | None = None
        self._suspensions: list[float] = []  # Only ever appended to, see suspend().
        self._resumed = 0

    @property
    def stopped(self) -> bool:
        return self._stopped_at is not None

    @property
    def paused(self) -> bool:
        with self._lock:
            pauses = self._timeline()
            return bool(pauses and pauses[-1][1] is None)

    def stop(self) -> None:
        """End the take now. Audio captured later is discarded, whoever delivers it."""
        # No lock, and no Event, which has one: a signal handler calls this while its own
        # thread may hold it.
        if self._stopped_at is None:
            self._stopped_at = self.clock()

    @property
    def suspensions(self) -> int:
        return len(self._suspensions)

    def suspend(self) -> None:
        """Pause from a signal handler. Unlike ``toggle_pause`` this never resumes."""
        # No lock, as in stop(). One append cannot be lost to a toggle that it interrupts.
        self._suspensions.append(self.clock())

    def _timeline(self) -> list[tuple[float, float | None]]:
        """The pauses, with a suspension that nobody has resumed yet as the last one."""
        waiting = self._suspensions[self._resumed :]
        if not waiting or (self._pauses and self._pauses[-1][1] is None):
            return list(self._pauses)
        ended = self._pauses[-1][1] if self._pauses else None
        began = waiting[0] if ended is None else max(waiting[0], ended)
        return [*self._pauses, (began, None)]

    def toggle_pause(self) -> None:
        with self._lock:
            # A suspension that arrives from here on is not counted, so it still pauses.
            seen = len(self._suspensions)
            now = self.clock()
            self._pauses = self._timeline()
            self._resumed = seen
            if self._pauses and self._pauses[-1][1] is None:
                self._pauses[-1] = (self._pauses[-1][0], now)
            else:
                self._pauses.append((now, None))

    def start_timer(self) -> None:
        """Start the duration budget when all capture devices are ready.

        Pause intervals remain on the host timeline so delayed audio buffers
        retain their correct alignment. An injected control keeps its pause and
        stop state.
        """
        with self._lock:
            self.started = self.clock()

    def elapsed(self) -> float:
        now = self.clock()
        with self._lock:
            return max(
                0.0,
                now
                - self.started
                - sum(
                    max(0.0, (end if end is not None else now) - max(start, self.started))
                    for start, end in self._timeline()
                ),
            )

    def retained(
        self, start: float, end: float, *, early: float = 0.0, late: float = 0.0
    ) -> list[tuple[float, float, float]]:
        """Return retained host ranges and their pause-adjusted start times.

        Audio that may really be up to ``early`` seconds older or ``late`` seconds
        newer than its host time is dropped when it could belong to a pause.
        """
        with self._lock:
            pauses = self._timeline()
        if self._stopped_at is not None:
            end = min(end, self._stopped_at)
        cursor = start
        removed = 0.0
        result = []
        for began, right in pauses:
            left = began - late
            stop = float("inf") if right is None else right + early
            if left >= end:
                break
            if right is not None and stop <= cursor:
                removed += right - began
                continue
            if cursor < left:
                result.append((cursor, min(left, end), cursor - removed))
            cursor = max(cursor, stop)
            if right is None:
                return result
            removed += right - began
            if cursor >= end:
                return result
        if cursor < end:
            result.append((cursor, end, cursor - removed))
        return result
