"""macOS capture: Core Audio mic plus a ScreenCaptureKit system-audio helper.

ScreenCaptureKit's audio callback is a completion-handler API that PyObjC only
wraps awkwardly, and the process that calls it must hold the Screen Recording
permission. A small Swift helper (``scripts/macos/SystemAudioCapture.swift``)
is the capture path: it writes 48 kHz s16le mono PCM to stdout, and
``meetscribe.audio.pipe`` places it on the host clock.
The microphone stays in-process through sounddevice.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from meetscribe.audio.control import RecordingControl
from meetscribe.audio.devices import AudioDevice
from meetscribe.audio.pipe import PcmPipe
from meetscribe.audio.portaudio import SoundDeviceStream
from meetscribe.audio.record import run_synced_recording
from meetscribe.audio.sync import ChunkCallback, SyncedWavSession
from meetscribe.errors import AudioError
from meetscribe.types import CaptureCapabilities, CaptureResult, ProgressEvent

SYSTEM_DEVICE = AudioDevice(id="screencapturekit", name="ScreenCaptureKit", kind="monitor")


class MacOSCapture:
    name = "macos"

    def __init__(
        self,
        *,
        sample_rate: int = 48_000,
        mic_device: str = "",
        system_device: str = "",
        chunk_seconds: float = 5.0,
        helper: str = "",
        mic_opener: Callable | None = None,
        system_opener: Callable | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.mic_device = mic_device
        self.system_device = system_device
        self.chunk_seconds = chunk_seconds
        self.helper = helper
        self._mic_opener = mic_opener
        self._system_opener = system_opener

    def capabilities(self) -> CaptureCapabilities:
        return CaptureCapabilities(
            mic=True,
            system_audio=True,
            separate_tracks=True,
            device="screencapturekit",
        )

    def record(
        self,
        output_dir: Path,
        *,
        duration_s: float | None = None,
        on_event: Callable[[ProgressEvent], None] | None = None,
        on_chunk: ChunkCallback | None = None,
        control: RecordingControl | None = None,
    ) -> CaptureResult:
        mic = AudioDevice(
            id=self.mic_device or "default",
            name=self.mic_device or "default input",
            kind="mic",
        )
        if self.system_device not in {"", SYSTEM_DEVICE.id}:
            raise AudioError(
                f"macOS cannot record the system device {self.system_device!r}. ScreenCaptureKit "
                "always records all system audio. Remove --system-device (or system_device)."
            )

        # Found before the microphone opens, so a setup mistake leaves no partial take.
        binary = "" if self._system_opener is not None else self._helper_path()

        def opener(
            device: AudioDevice,
            track_id: str,
            session: SyncedWavSession,
            sample_rate: int,
        ) -> object:
            if track_id == "system":
                if self._system_opener is not None:
                    return self._system_opener(device, track_id, session, sample_rate)
                return _SystemHelper(binary, session, track_id, sample_rate)
            if self._mic_opener is not None:
                return self._mic_opener(device, track_id, session, sample_rate)
            name: int | str | None = None if device.id in {"", "default"} else device.id
            if isinstance(name, str) and name.isdigit():
                name = int(name)
            return SoundDeviceStream(name, track_id, session, sample_rate, extra="capture-macos")

        return run_synced_recording(
            output_dir,
            devices=[("mic", mic), ("system", SYSTEM_DEVICE)],
            opener=opener,
            sample_rate=self.sample_rate,
            duration_s=duration_s,
            chunk_seconds=self.chunk_seconds,
            on_chunk=on_chunk,
            on_event=on_event,
            control=control,
        )

    def _helper_path(self) -> str:
        configured = (
            self.helper.strip()
            or os.environ.get(
                "MEETSCRIBE_SYSTEM_AUDIO_BIN",
                "",
            ).strip()
        )
        if configured:
            helper = Path(configured).expanduser()
            if not helper.is_file():
                raise AudioError(
                    f"MEETSCRIBE_SYSTEM_AUDIO_BIN is not a file: {configured}. "
                    "Correct it, or unset it to use meetscribe-system-audio from PATH."
                )
            return str(helper)
        found = shutil.which("meetscribe-system-audio")
        if found:
            return found
        raise AudioError(
            "macOS system audio needs the ScreenCaptureKit helper. From the repo:\n"
            "  mkdir -p ~/.local/bin\n"
            "  swiftc -parse-as-library -O -o ~/.local/bin/meetscribe-system-audio "
            "scripts/macos/SystemAudioCapture.swift\n"
            '  export PATH="$HOME/.local/bin:$PATH"\n'
            "Grant Screen Recording permission to the terminal, then record again. "
            "The microphone still uses Core Audio through sounddevice "
            "(uv sync --extra capture-macos)."
        )


HELPER_RATE = 48_000


class _SystemHelper(PcmPipe):
    """Read s16le mono PCM from the Swift helper. The helper always writes 48 kHz."""

    def __init__(
        self,
        binary: str,
        session: SyncedWavSession,
        track_id: str,
        sample_rate: int,
    ) -> None:
        del sample_rate
        try:
            proc = subprocess.Popen(
                [binary],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                process_group=0,
            )
        except OSError as exc:
            raise AudioError(f"Could not start {binary}: {exc}") from exc
        super().__init__(proc, "ScreenCaptureKit helper", session, track_id, HELPER_RATE)
