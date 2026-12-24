"""Capture protocol and the shared resample step."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from meetscribe.audio.control import RecordingControl
from meetscribe.audio.io import NoAudio, prepare_track, reading_problems
from meetscribe.checkpoint import make_private_dir
from meetscribe.events import stage_event
from meetscribe.types import AudioTrack, CaptureCapabilities, CaptureResult, ProgressEvent


class AudioCapture(Protocol):
    """Record or load mic and system audio on one timebase.

    Implementations write ``mic.wav`` and, when system audio exists,
    ``system.wav``. Timestamps elsewhere in the pipeline are seconds from the
    start of this take.
    """

    name: str

    def capabilities(self) -> CaptureCapabilities:
        """Declare tracks and the native audio device."""

    def record(
        self,
        output_dir: Path,
        *,
        duration_s: float | None = None,
        on_event: Callable[[ProgressEvent], None] | None = None,
        on_chunk: Callable[..., None] | None = None,
        control: RecordingControl | None = None,
    ) -> CaptureResult:
        """Capture until ``duration_s`` elapses, or load files for file input.

        ``control`` lets another thread, such as a GUI's, pause or stop.
        """


def normalize_tracks(
    capture: CaptureResult,
    output_dir: Path,
    *,
    on_event: Callable[[ProgressEvent], None] | None = None,
) -> CaptureResult:
    """Resample every track to 16 kHz mono PCM.

    A take that was killed right after its start can have an empty track. It is left out
    with a warning, unless no track has audio.
    """

    make_private_dir(output_dir)
    if on_event is not None:
        on_event(stage_event("normalize", "start", message="Resampling tracks to 16 kHz mono"))
    tracks: list[AudioTrack] = []
    empty: list[tuple[AudioTrack, NoAudio]] = []
    for track in capture.tracks:
        dest = output_dir / f"{track.track_id}.wav"
        try:
            prepared = prepare_track(track.path, dest, track.track_id)
        except NoAudio as exc:
            empty.append((track, exc))
            continue
        tracks.append(prepared)
        if on_event is not None:
            # Only now is it true that the audio in the file is used.
            for problem in reading_problems(track.path, prepared.duration_s):
                on_event(
                    stage_event("normalize", "warning", track_id=track.track_id, message=problem)
                )
            on_event(
                stage_event(
                    "normalize",
                    "track",
                    track_id=track.track_id,
                    message=f"Normalized {track.track_id} ({prepared.duration_s:.1f}s)",
                    duration_s=round(prepared.duration_s, 3),
                )
            )
    if empty and not tracks:
        raise empty[0][1]
    for track, reason in empty:
        if on_event is not None:
            message = f"{reason}. The transcript will not have the {track.track_id} track."
            on_event(stage_event("normalize", "warning", track_id=track.track_id, message=message))
    if on_event is not None:
        on_event(stage_event("normalize", "done", message="Audio is 16 kHz mono"))
    return CaptureResult(
        tracks=tuple(tracks),
        started_at=capture.started_at,
        timebase=capture.timebase,
    )
