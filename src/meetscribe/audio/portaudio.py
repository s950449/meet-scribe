"""One sounddevice input stream, shared by the macOS and Linux recorders."""

from __future__ import annotations

import time
from typing import Any

from meetscribe.audio.control import PAUSE_MARGIN_SECONDS
from meetscribe.audio.sync import SyncedWavSession
from meetscribe.errors import AudioError, BackendNotInstalled, MeetscribeError


class SoundDeviceStream:
    def __init__(
        self,
        device: int | str | None,
        track_id: str,
        session: SyncedWavSession,
        sample_rate: int,
        *,
        extra: str,
    ) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise BackendNotInstalled(
                f"sounddevice is not installed. Run: uv sync --extra {extra}"
            ) from exc
        self._name = f"{track_id} device {'default' if device is None else device!r}"

        early = PAUSE_MARGIN_SECONDS

        def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            del time_info, status
            host = time.monotonic() - frames / sample_rate
            session.write(track_id, host, indata[:, 0].copy(), sample_rate, early=early)
            if session.stopped:  # Stop the device even if closing another one blocks.
                raise sd.CallbackStop

        try:
            self._stream = sd.InputStream(
                device=device,
                channels=1,
                samplerate=sample_rate,
                dtype="float32",
                callback=callback,
                blocksize=max(1, sample_rate // 10),
            )
        except MeetscribeError:
            raise
        except Exception as exc:  # PortAudioError, or ValueError for an unknown name.
            raise AudioError(f"Could not open {self._name}: {exc}") from exc
        early += max(0.0, float(self._stream.latency))

    def start(self) -> None:
        try:
            self._stream.start()
        except Exception as exc:
            raise AudioError(f"Could not start {self._name}: {exc}") from exc

    def close(self) -> None:
        try:
            self._stream.stop()
        finally:
            self._stream.close()
