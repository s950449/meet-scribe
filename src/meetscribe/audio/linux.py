"""PulseAudio / PipeWire capture: default mic plus the sink monitor."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

from meetscribe.audio.control import RecordingControl
from meetscribe.audio.devices import AudioDevice, choose_linux_devices, parse_pactl_short
from meetscribe.audio.pipe import PcmPipe
from meetscribe.audio.portaudio import SoundDeviceStream
from meetscribe.audio.record import StreamOpener, run_synced_recording
from meetscribe.audio.sync import ChunkCallback, SyncedWavSession
from meetscribe.errors import AudioError, BackendNotInstalled
from meetscribe.programs import find_program
from meetscribe.types import CaptureCapabilities, CaptureResult, ProgressEvent

LATENCY_MS = 50  # Requested from the server.


class LinuxCapture:
    """Record the microphone and the default sink's ``.monitor`` source.

    ``pactl`` names the devices and ``parec`` reads them, through PulseAudio or
    PipeWire's compatibility layer. PortAudio builds often support only ALSA and
    JACK, where those names do not exist; it is used only when the tools are missing.
    """

    name = "linux"

    def __init__(
        self,
        *,
        sample_rate: int = 48_000,
        mic_device: str = "",
        system_device: str = "",
        chunk_seconds: float = 5.0,
        source_lister: Callable[[], list[AudioDevice]] | None = None,
        default_lister: Callable[[], tuple[str, str]] | None = None,
        stream_opener: StreamOpener | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.mic_device = mic_device
        self.system_device = system_device
        self.chunk_seconds = chunk_seconds
        self._source_lister = source_lister
        self._default_lister = default_lister
        self._stream_opener = stream_opener

    def capabilities(self) -> CaptureCapabilities:
        return CaptureCapabilities(
            mic=True,
            system_audio=True,
            separate_tracks=True,
            device="pipewire",
        )

    def list_sources(self) -> list[AudioDevice]:
        if self._source_lister is not None:
            return self._source_lister()
        return list_pulse_sources()

    def list_defaults(self) -> tuple[str, str]:
        if self._default_lister is not None:
            return self._default_lister()
        return default_pulse_devices() if self._source_lister is None else ("", "")

    def record(
        self,
        output_dir: Path,
        *,
        duration_s: float | None = None,
        on_event: Callable[[ProgressEvent], None] | None = None,
        on_chunk: ChunkCallback | None = None,
        control: RecordingControl | None = None,
    ) -> CaptureResult:
        sources = self.list_sources()
        default_source, default_sink = self.list_defaults()
        mic, system = choose_linux_devices(
            sources,
            mic_device=self.mic_device,
            system_device=self.system_device,
            default_source=default_source,
            default_sink=default_sink,
        )
        opener = self._stream_opener or _open_source
        return run_synced_recording(
            output_dir,
            devices=[("mic", mic), ("system", system)],
            opener=opener,
            sample_rate=self.sample_rate,
            duration_s=duration_s,
            chunk_seconds=self.chunk_seconds,
            on_chunk=on_chunk,
            on_event=on_event,
            control=control,
        )


def list_pulse_sources() -> list[AudioDevice]:
    pactl = find_program("pactl")
    if pactl is None:
        return _sources_from_sounddevice()
    completed = _pactl(pactl, "list", "short", "sources")
    if completed.returncode != 0:
        raise AudioError(completed.stderr.strip() or "pactl list short sources failed")
    sources = parse_pactl_short(completed.stdout)
    if sources:
        return sources
    return _sources_from_sounddevice()


def default_pulse_devices() -> tuple[str, str]:
    """Names of the default source and sink, or "" where the server reports none."""
    pactl = find_program("pactl")
    if pactl is None:
        return "", ""
    found = []
    for command, label in (("get-default-source", "Source"), ("get-default-sink", "Sink")):
        completed = _pactl(pactl, command)
        name = completed.stdout.strip()
        if completed.returncode != 0:  # pactl before 15 has only `pactl info`.
            lines = _pactl(pactl, "info").stdout.splitlines()
            prefix = f"Default {label}: "
            name = next((line[len(prefix) :] for line in lines if line.startswith(prefix)), "")
        found.append("" if name.startswith("@") else name.strip())
    return found[0], found[1]


def _pactl(pactl: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            [pactl, *arguments],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
            env=_untranslated(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AudioError(f"pactl failed: {exc}") from exc


def _sources_from_sounddevice() -> list[AudioDevice]:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise BackendNotInstalled(
            "Linux capture needs PulseAudio/PipeWire (`pactl`) or sounddevice. "
            "uv sync --extra capture-linux"
        ) from exc
    devices: list[AudioDevice] = []
    for index, info in enumerate(sd.query_devices()):
        if int(info.get("max_input_channels") or 0) < 1:
            continue
        name = str(info["name"])
        kind = "monitor" if "monitor" in name.lower() else "mic"
        devices.append(AudioDevice(id=str(index), name=name, kind=kind, api="portaudio"))
    return devices


def _open_source(
    device: AudioDevice,
    track_id: str,
    session: SyncedWavSession,
    sample_rate: int,
) -> object:
    if device.api == "portaudio":
        index = int(device.id)
        return SoundDeviceStream(index, track_id, session, sample_rate, extra="capture-linux")
    parec = find_program("parec")
    if parec is None:
        index = _portaudio_index(device.name)
        return SoundDeviceStream(index, track_id, session, sample_rate, extra="capture-linux")
    command = [
        parec,
        "--raw",
        "--verbose",  # Reports when the server moves the stream to another device.
        f"--device={device.name}",
        "--format=s16le",
        f"--rate={sample_rate}",
        "--channels=1",
        f"--latency-msec={LATENCY_MS}",
        "--client-name=meetscribe",
        # PipeWire: end the stream instead of moving it when the device goes away.
        "--property=node.dont-reconnect=true",
        "--property=node.dont-fallback=true",
    ]
    try:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_untranslated(),
            process_group=0,
        )
    except OSError as exc:
        raise AudioError(f"Could not start {parec}: {exc}") from exc
    return PcmPipe(
        proc,
        "parec",
        session,
        track_id,
        sample_rate,
        source=device.name,
        latency=LATENCY_MS / 1000,
    )


def _portaudio_index(name: str) -> int:
    """Without parec, accept only a PortAudio input with exactly this name."""
    matches = [device for device in _sources_from_sounddevice() if device.name == name]
    if len(matches) != 1:
        raise AudioError(
            f"Cannot open {name}: parec was not found, and PortAudio has no input of that name. "
            "Install the package that provides parec (pulseaudio-utils or libpulse)."
        )
    return int(matches[0].id)


def _untranslated() -> dict[str, str]:
    return {**os.environ, "LC_ALL": "C", "LANGUAGE": ""}
