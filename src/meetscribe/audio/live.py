"""Optional chunked transcription while a recording is still running.

Segments emitted here are progress only. ``run --live`` still transcribes the
finished wavs so diarization and the Markdown note see the whole meeting.
"""

from __future__ import annotations

import queue
import tempfile
import threading
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

import numpy as np

from meetscribe.audio.io import TARGET_SAMPLE_RATE, resample_linear, write_wav_mono
from meetscribe.events import log_event, stage_event
from meetscribe.types import EventSink


def make_live_callback(
    asr: object,
    language: str | None,
    sink: EventSink,
    sample_rate: int,
) -> Callable[[str, float, np.ndarray], None]:
    state = {"failed": False}

    def on_chunk(track_id: str, start_s: float, samples: np.ndarray) -> None:
        if state["failed"] or samples.size == 0:
            return
        try:
            audio = resample_linear(
                np.asarray(samples, dtype=np.float32),
                sample_rate,
                TARGET_SAMPLE_RATE,
            )
            with tempfile.TemporaryDirectory(prefix="meetscribe-live-") as tmp:
                path = Path(tmp) / "chunk.wav"
                write_wav_mono(path, audio, TARGET_SAMPLE_RATE)
                segments = asr.transcribe(  # type: ignore[attr-defined]
                    path,
                    track_id=track_id,
                    language=language,
                    on_event=sink.emit,
                )
            for segment in segments:
                absolute = start_s + segment.start
                sink.emit(
                    stage_event(
                        "live",
                        "segment",
                        track_id=track_id,
                        message=f"[{track_id} {absolute:.1f}] {segment.text}",
                        start=round(absolute, 3),
                        text=segment.text,
                    )
                )
        except Exception as exc:
            state["failed"] = True
            sink.emit(
                log_event("live", f"Live transcription stopped: {exc}. Recording is not affected.")
            )

    return on_chunk


class LiveWorker:
    """Run live transcription on one thread, away from the threads that record.

    Recording only queues chunks. When ASR falls behind, chunks are skipped
    here; the finished files still hold them. Chunks queued before a pause are
    still transcribed. ``close`` discards the queue and waits for the chunk in
    progress, because the full files are transcribed afterwards.
    """

    def __init__(
        self,
        transcribe: Callable[[str, float, np.ndarray], None],
        sink: EventSink,
        *,
        capacity: int = 4,
    ) -> None:
        self._transcribe = transcribe
        self._sink = sink
        self._queue: queue.Queue[tuple[str, float, np.ndarray] | None] = queue.Queue(capacity)
        self._closed = False
        self._behind = False
        self._thread = threading.Thread(target=self._run, name="meetscribe-live", daemon=True)
        self._thread.start()

    def __call__(self, track_id: str, start_s: float, samples: np.ndarray) -> None:
        if self._closed:
            return
        try:
            self._queue.put_nowait((track_id, start_s, samples))
        except queue.Full:
            self._behind = True  # The worker reports it; printing here could block recording.

    def close(self, timeout: float = 30.0) -> None:
        self._closed = True
        with suppress(queue.Empty):
            while True:
                self._queue.get_nowait()
        with suppress(queue.Full):
            self._queue.put_nowait(None)
        with suppress(KeyboardInterrupt):  # Ctrl+C skips the wait. The take is already saved.
            self._thread.join(timeout)

    def _run(self) -> None:
        reported = False
        while not self._closed:
            item = self._queue.get()
            if item is None:
                return
            with suppress(Exception):
                self._transcribe(*item)
                if self._behind and not reported:
                    reported = True
                    self._sink.emit(
                        log_event(
                            "live",
                            "Live transcription is falling behind, so some live text is skipped. "
                            "Recording is not affected.",
                        )
                    )
