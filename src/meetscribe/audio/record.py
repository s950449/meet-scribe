"""Shared start/stop loop used by the platform recorders."""

from __future__ import annotations

import os
import select
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from meetscribe.audio.control import RecordingControl
from meetscribe.audio.devices import AudioDevice
from meetscribe.audio.sync import ChunkCallback, SyncedWavSession
from meetscribe.audio.take import claim_recording
from meetscribe.errors import AudioError, MeetscribeError
from meetscribe.events import log_event, stage_event
from meetscribe.types import CaptureResult, ProgressEvent

StreamOpener = Callable[[AudioDevice, str, SyncedWavSession, int], object]
CLOSE_TIMEOUT = 5.0  # Per stream. A driver that hangs must not keep the take unfinished.
RESCUE_AFTER = 2.0  # How long output may block after a stop before _Take finishes by itself.


def run_synced_recording(
    output_dir: Path,
    *,
    devices: list[tuple[str, AudioDevice]],
    opener: StreamOpener,
    sample_rate: int,
    duration_s: float | None,
    chunk_seconds: float,
    on_chunk: ChunkCallback | None,
    on_event: Callable[[ProgressEvent], None] | None,
    control: RecordingControl | None = None,
) -> CaptureResult:
    """Record until the duration, a stop key, Ctrl+C, or ``control.stop()``.

    SIGTERM and SIGHUP finish the files too, then raise ``SystemExit(128 + signal)``.

    Streams may offer ``request_stop()``, which must not block, and ``failure()``,
    which says why a stream ended by itself.
    """
    control = control or RecordingControl()
    started_at = datetime.now().astimezone()
    with claim_recording(output_dir):
        session = SyncedWavSession(
            output_dir=output_dir,
            sample_rate=sample_rate,
            chunk_seconds=chunk_seconds if on_chunk is not None else 0.0,
            on_chunk=on_chunk,
            control=control,
        )
        take = _Take(control, session, started_at, duration_s)
        streams = take.streams
        failed: dict[str, str] = {}
        fatal: list[str] = []
        noticed: set[str] = set()
        body_error: BaseException | None = None
        with _stop_on_signals(control, take) as ended_by, take.watched():
            try:
                for track_id, device in devices:
                    stream = opener(device, track_id, session, sample_rate)
                    streams.append((track_id, stream))
                    start = getattr(stream, "start", None)
                    if callable(start):
                        start()
                    if ended_by() is not None:
                        raise KeyboardInterrupt
                control.start_timer()
                session.reset_monitor()
                with take.may_block():
                    if on_event is not None:
                        names = ", ".join(f"{track}={device.name}" for track, device in devices)
                        on_event(log_event("capture", f"Recording {names}. Ctrl+C stops."))
                    _wait(
                        duration_s,
                        control=control,
                        session=session,
                        track_ids=[track for track, _ in devices],
                        on_event=on_event,
                        ended=lambda: (
                            session.error is not None
                            or _streams_ended(control, streams, failed, fatal, noticed, on_event)
                        ),
                    )
            except BaseException as exc:
                body_error = exc
            control.stop()  # From here on no track keeps new audio, however long closing takes.
            result = take.finish()
            saved = f"The audio recorded so far is in {output_dir}." if result.tracks else ""
            signum = ended_by()
            if signum is not None and signum != signal.SIGINT:
                if not take.rescued:
                    with take.may_block():
                        name = signal.Signals(signum).name
                        _tell(on_event, f"Stopped by {name}. {saved}".strip())
                raise SystemExit(128 + signum)
    close_error = take.close_error
    error = session.error or close_error
    if session.error is None and body_error is not None:
        if saved and not take.rescued:
            _tell(on_event, saved)
        raise body_error
    if fatal or error is not None:
        problem = str(session.error or (fatal[0] if fatal else error))
        raise AudioError(f"{problem}\n{saved}".strip()) from error
    if on_event is not None:
        for event in take.warnings:
            on_event(event)
        for track_id, stats in session.stats().items():
            on_event(
                log_event(
                    "capture",
                    (
                        f"{track_id}: {stats.frames / sample_rate:.2f}s, "
                        f"silence {stats.silence_frames / sample_rate:.3f}s, "
                        f"dropped {stats.dropped_frames / sample_rate:.3f}s"
                    ),
                    track_id=track_id,
                )
            )
    return result


class _Take:
    """Release the devices and complete the files once, from whichever thread gets there.

    The main thread normally does. It can be stuck, though: writing to a pipe that
    nobody reads blocks for as long as the reader likes, and then neither a signal
    nor the duration would reach the recorders. A watching thread covers that.
    Everything the signal handler reads or sets here is a plain attribute.
    """

    def __init__(
        self,
        control: RecordingControl,
        session: SyncedWavSession,
        started_at: datetime,
        duration_s: float | None,
    ) -> None:
        self.control = control
        self.streams: list[tuple[str, object]] = []
        self.warnings: list[ProgressEvent] = []
        self.close_error: MeetscribeError | None = None
        self.rescued = False  # The files were completed while the main thread was stuck.
        self.blocking_since: float | None = None  # Set while the main thread may write output.
        self.wakeup: int | None = None  # Readable when a signal arrives, handler or not.
        self.signals: set[int] = set()  # Those that this take handles.
        self.fatal_signal: int | None = None
        self._session = session
        self._started_at = started_at
        self._duration_s = duration_s
        self._lock = threading.Lock()
        self._closed = 0
        self._result: CaptureResult | None = None
        self._done = False

    @contextmanager
    def may_block(self) -> Iterator[None]:
        self.blocking_since = time.monotonic()
        try:
            yield
        finally:
            self.blocking_since = None

    @contextmanager
    def watched(self) -> Iterator[None]:
        thread = threading.Thread(
            target=self._watch,
            args=(threading.get_ident(),),
            name="meetscribe-stop",
            daemon=True,
        )
        thread.start()
        try:
            yield
        finally:
            self._done = True
            thread.join(1)  # It must not read the wakeup pipe after that is closed.

    def finish(self) -> CaptureResult:
        with self._lock:
            self._release()
            while self._closed < len(self.streams):
                track_id, stream = self.streams[self._closed]
                self._closed += 1
                error, closed = _close(stream)
                self.close_error = self.close_error or error
                if not closed:
                    message = f"{track_id}: the device did not close within {CLOSE_TIMEOUT:g}s"
                    self.warnings.append(
                        stage_event("capture", "warning", track_id=track_id, message=message)
                    )
            if self._result is None:
                self._result = self._session.finish(self._started_at)
            return self._result

    def _release(self) -> None:
        for _, stream in list(self.streams):
            request_stop = getattr(stream, "request_stop", None)
            if callable(request_stop):
                with suppress(Exception):
                    request_stop()

    def _watch(self, main: int) -> None:
        released = False
        stopped = 0.0
        nudged: float | None = None
        while not self._done:
            self._read_signals()
            since = self.blocking_since
            if not self.control.stopped:
                # One second of grace leaves an ordinary end to the main thread.
                limit = self._duration_s or 0
                if limit > 0 and since is not None and self.control.elapsed() >= limit + 1:
                    self.control.stop()
                continue
            if since is None:  # The main thread is opening or closing the devices itself.
                continue
            if not released:
                released = True
                stopped = time.monotonic()
                with self._lock:
                    if self._result is None:
                        self._release()
            if time.monotonic() - max(since, stopped) < RESCUE_AFTER:
                continue
            if not self.rescued:
                with suppress(Exception):  # The main thread meets the same error, if it can.
                    self.finish()
                self.rescued = True
            signum = self.fatal_signal
            if signum is None or not hasattr(signal, "pthread_kill"):
                continue
            if nudged is None:
                nudged = time.monotonic()
                signal.pthread_kill(main, signum)  # The handler now raises SystemExit.
            elif time.monotonic() - nudged > RESCUE_AFTER:
                # Stuck where no handler can run, such as on a lock that a blocked writer
                # holds. The signal's default action would have ended the process as well.
                os._exit(128 + signum)

    def _read_signals(self) -> None:
        """Wait a moment for signals, and act on them even if the main thread cannot."""
        wakeup = self.wakeup
        if wakeup is None:
            time.sleep(0.05)
            return
        poller = select.poll()  # select() fails on descriptors above 1023.
        poller.register(wakeup, select.POLLIN)
        if not poller.poll(50):
            return
        for signum in os.read(wakeup, 512):
            if signum not in self.signals:
                continue
            if signum == getattr(signal, "SIGTSTP", None):
                if not self.control.paused:
                    self.control.suspend()
            else:
                self.control.stop()
                if signum != signal.SIGINT:
                    self.fatal_signal = signum


@contextmanager
def _stop_on_signals(
    control: RecordingControl, take: _Take | None = None
) -> Iterator[Callable[[], int | None]]:
    """Let Ctrl+C, SIGTERM, and SIGHUP stop the take, and hold off more until it is finished.

    Yields a function that names the signal, if any. Signals other than SIGINT
    are taken over only where they have their default action, so a caller's own
    handler and ``nohup`` keep working. The handlers must not take any lock:
    the interrupted code may hold it.

    Ctrl+Z pauses. Suspending only this process would leave the recorders running,
    and ignoring the key would record while the user believes that it has stopped.
    """
    received: list[tuple[int, float]] = []
    previous: dict[int, Any] = {}

    def stop(signum: int, frame: object) -> None:
        del frame
        control.stop()
        now = time.monotonic()
        fatal = [at for number, at in received if number != signal.SIGINT]
        received.append((signum, now))
        if take is not None and take.rescued:
            if take.blocking_since is not None:  # The files are complete: leave the write.
                raise KeyboardInterrupt if signum == signal.SIGINT else SystemExit(128 + signum)
            return
        # A closing terminal or a logout sends several at once. A later one is an order.
        if signum != signal.SIGINT and fatal and now - fatal[0] > CLOSE_TIMEOUT:
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)

    def suspend(signum: int, frame: object) -> None:
        del signum, frame  # A function, not SIG_IGN, which the recorders would inherit.
        control.suspend()

    def ended_by() -> int | None:
        numbers = [number for number, _ in received]
        return next((n for n in numbers if n != signal.SIGINT), numbers[0] if numbers else None)

    pipe: tuple[int, int] | None = None
    other = -1
    try:
        if threading.current_thread() is threading.main_thread():
            if take is not None and hasattr(select, "poll"):  # Not on Windows.
                pipe = os.pipe()
                os.set_blocking(pipe[1], False)
                other = signal.set_wakeup_fd(pipe[1], warn_on_full_buffer=False)
                if other != -1:  # An event loop's own. Without ours the handlers must do.
                    signal.set_wakeup_fd(other)
                else:
                    take.wakeup = pipe[0]
            for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGTSTP"):
                if not hasattr(signal, name):  # Windows has only the first two.
                    continue
                signum = getattr(signal, name)
                handler = signal.getsignal(signum)
                if handler is not None and (name == "SIGINT" or handler is signal.SIG_DFL):
                    previous[signum] = handler
                    if take is not None:
                        take.signals.add(signum)
                    signal.signal(signum, suspend if name == "SIGTSTP" else stop)
        yield ended_by
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if pipe is not None:
            if other == -1:
                signal.set_wakeup_fd(-1)
            os.close(pipe[1])
            os.close(pipe[0])


def _tell(on_event: Callable[[ProgressEvent], None] | None, message: str) -> None:
    """Report without replacing the reason the take ended. The terminal may be gone."""
    if on_event is not None:
        with suppress(Exception):
            on_event(log_event("capture", message))


def _close(stream: object) -> tuple[MeetscribeError | None, bool]:
    """Close one stream. Returns its error, and whether it closed in time."""
    close = getattr(stream, "close", None)
    if not callable(close):
        return None, True
    errors: list[MeetscribeError] = []

    def run() -> None:
        try:
            close()
        except MeetscribeError as exc:
            errors.append(exc)
        except Exception:
            return

    thread = threading.Thread(target=run, name="meetscribe-close", daemon=True)
    thread.start()
    thread.join(CLOSE_TIMEOUT)
    return (errors[0] if errors else None), not thread.is_alive()


def _streams_ended(
    control: RecordingControl,
    streams: list[tuple[str, object]],
    failed: dict[str, str],
    fatal: list[str],
    noticed: set[str],
    on_event: Callable[[ProgressEvent], None] | None,
) -> bool:
    """Report streams that ended by themselves. True when the take cannot go on.

    A stream that never delivered audio is a setup problem, so recording ends
    while the user can still fix it. One that fails later leaves the others running.
    """
    for track_id, stream in streams:
        notice = getattr(stream, "notice", None)
        text = notice() if callable(notice) else None
        if text and track_id not in noticed and on_event is not None:
            noticed.add(track_id)
            on_event(
                stage_event(
                    "capture",
                    "warning",
                    track_id=track_id,
                    message=f"{track_id}: {text}",
                    reason="device",
                )
            )
        failure = getattr(stream, "failure", None)
        message = failure() if callable(failure) and track_id not in failed else None
        if not message or control.stopped:
            continue
        failed[track_id] = message
        if not getattr(stream, "received", 0):
            fatal.append(message)
            return True
        if on_event is not None:
            rest = "Other tracks keep recording." if len(failed) < len(streams) else "Stopping."
            text = f"{track_id}: no longer recorded. {message}\n{rest}"
            on_event(
                stage_event("capture", "warning", track_id=track_id, message=text, reason="ended")
            )
    return bool(failed) and len(failed) == len(streams)


@contextmanager
def _keyboard(enabled: bool) -> Iterator[Callable[[], str]]:
    """Restore terminal flags even on interruption; never consume redirected stdin."""
    if not enabled or not sys.stdin.isatty():
        yield lambda: ""
        return
    if os.name == "nt":
        import msvcrt

        console: Any = msvcrt

        def read_console() -> str:
            if not console.kbhit():
                return ""
            key: str = console.getwch()
            if key in {"\x00", "\xe0"}:
                # Extended keys include a scan-code character (e.g. down is P).
                console.getwch()
                return ""
            return key

        yield read_console
        return
    import termios
    import tty

    descriptor = sys.stdin.fileno()
    previous: list[Any] | None = None
    ready = False

    def prepare() -> bool:
        # Touching the terminal from the background would suspend us, but not the recorders.
        nonlocal previous, ready
        if not _in_foreground(descriptor):
            ready = False
        elif not ready:  # At the start, and again after ``fg``.
            previous = previous or termios.tcgetattr(descriptor)
            tty.setcbreak(descriptor)
            ready = True
        return ready

    def read_terminal() -> str:
        if not prepare() or not select.select([descriptor], [], [], 0)[0]:
            return ""
        return os.read(descriptor, 1).decode("ascii", errors="ignore")

    try:
        prepare()
        yield read_terminal
    finally:
        if previous is not None and _in_foreground(descriptor):
            termios.tcsetattr(descriptor, termios.TCSADRAIN, previous)


def _in_foreground(descriptor: int) -> bool:
    """False when the shell has the terminal, as after Ctrl+Z under ``uv run`` or with ``&``."""
    try:
        return os.tcgetpgrp(descriptor) == os.getpgrp()
    except OSError:  # Not the controlling terminal, so there is no job control.
        return True


def _suspended_message(keyboard: bool) -> str:
    text = "Ctrl+Z pauses the recording; nothing is kept until you resume. "
    if keyboard and sys.stdin.isatty():
        return text + "Press p to resume or q to finish (after fg, if the shell took over)."
    return text + "Without a keyboard it cannot be resumed here; Ctrl+C finishes the take."


def _wait(
    duration_s: float | None,
    *,
    control: RecordingControl | None = None,
    session: SyncedWavSession | None = None,
    track_ids: list[str] | None = None,
    on_event: Callable[[ProgressEvent], None] | None = None,
    ended: Callable[[], bool] | None = None,
) -> None:
    control = control or RecordingControl()
    if duration_s is not None and duration_s <= 0:
        return
    main_thread = threading.current_thread() is threading.main_thread()
    sink = getattr(on_event, "__self__", None)
    keyboard_enabled = main_thread and not getattr(sink, "json_events", False)
    wake = threading.Event()
    next_status = 0.0
    last_paused: bool | None = None
    suspensions = 0
    last_loop = time.monotonic()

    def check_awake() -> None:
        nonlocal last_loop
        now = time.monotonic()
        asleep, last_loop = now - last_loop, now
        if asleep > 5.0 and not control.paused and on_event is not None:
            text = (
                f"meetscribe did not respond for {asleep:.0f}s; it was suspended or its "
                "output was blocked. Audio from that time may be in the recording."
            )
            on_event(stage_event("capture", "warning", message=text, reason="asleep"))

    try:
        with _keyboard(keyboard_enabled) as read_key:
            if keyboard_enabled and sys.stdin.isatty() and on_event is not None:
                on_event(log_event("capture", "p: pause/resume, q: stop, Ctrl+C: stop"))
            while not control.stopped:
                check_awake()  # First: a key or the duration may end or change the take.
                key = read_key().lower()
                if key == "p":
                    control.toggle_pause()
                elif key == "q":
                    control.stop()
                    break
                if ended is not None and ended():
                    break
                elapsed = control.elapsed()
                if duration_s is not None and elapsed >= duration_s:
                    break
                paused = control.paused
                if control.suspensions != suspensions:
                    suspensions = control.suspensions
                    if on_event is not None:
                        on_event(log_event("capture", _suspended_message(keyboard_enabled)))
                if on_event is not None and (elapsed >= next_status or paused != last_paused):
                    state = "paused" if paused else "recording"
                    on_event(
                        stage_event(
                            "capture",
                            state,
                            message=f"{state}: {elapsed:.1f}s recorded",
                            elapsed_s=round(elapsed, 1),
                        )
                    )
                    if not paused and session is not None:
                        for event in session.monitor(track_ids or [], elapsed=elapsed):
                            on_event(event)
                    next_status = elapsed + 1.0
                    last_paused = paused
                wake.wait(0.1)
            check_awake()  # A signal or the watching thread may have ended the loop.
    except KeyboardInterrupt:
        control.stop()
