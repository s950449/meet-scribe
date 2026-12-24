"""Pure device selection for PulseAudio, WASAPI, and listings."""

from __future__ import annotations

from dataclasses import dataclass

from meetscribe.errors import AudioError


@dataclass(frozen=True, slots=True)
class AudioDevice:
    id: str
    name: str
    kind: str  # mic | monitor | output | loopback
    sample_rate: int | None = None
    channels: int | None = None
    api: str = ""  # pulse | portaudio, on Linux where names come from either


def parse_pactl_short(text: str) -> list[AudioDevice]:
    """Parse ``pactl list short sources``."""

    devices: list[AudioDevice] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split("\t")
        if len(parts) < 2:
            parts = stripped.split()
        if len(parts) < 2:
            continue
        index, name = parts[0], parts[1]
        kind = "monitor" if name.endswith(".monitor") else "mic"
        devices.append(AudioDevice(id=index, name=name, kind=kind, api="pulse"))
    return devices


def choose_linux_devices(
    sources: list[AudioDevice],
    *,
    mic_device: str = "",
    system_device: str = "",
    default_source: str = "",
    default_sink: str = "",
) -> tuple[AudioDevice, AudioDevice]:
    """Select the default source and the default sink's monitor, unless named.

    A monitor is never used as the microphone, nor a microphone as system audio.
    """
    mics = [device for device in sources if device.kind != "monitor"]
    monitors = [device for device in sources if device.kind == "monitor"]
    if not monitors:
        raise AudioError(
            "No PulseAudio/PipeWire monitor source was found. "
            "System audio is the sink's `.monitor` source. "
            "Run `pactl list short sources` and pass --system-device, "
            "or start the meeting app so a sink exists."
        )
    if not mics:
        raise AudioError(
            "No microphone source was found; only monitors of speakers are available. "
            "Connect or enable a microphone and check `pactl list short sources`."
        )
    if mic_device:
        mic = _match(mics, mic_device, "microphone")
    else:
        # The default source may be a monitor. Then only an unambiguous microphone will do.
        named = [device for device in mics if device.name == default_source]
        mic = _only(named or mics, "microphone", default_source, "--mic-device")
    if system_device:
        system = _match(monitors, system_device, "system monitor")
    else:
        monitor = f"{default_sink}.monitor"
        named = [device for device in monitors if device.name == monitor]
        if default_sink and not named:
            raise AudioError(
                f"The default output {default_sink} has no monitor source. "
                "Pass --system-device. Known: " + ", ".join(device.name for device in monitors)
            )
        system = _only(named or monitors, "system monitor", default_sink, "--system-device")
    return mic, system


def choose_wasapi_devices(
    devices: list[AudioDevice],
    *,
    mic_device: str = "",
    system_device: str = "",
    default_input: str = "",
    default_output: str = "",
) -> tuple[AudioDevice, AudioDevice]:
    """Select a capture device and a WASAPI loopback device.

    ``devices`` uses kind ``mic`` for inputs and ``loopback`` for loopback endpoints.
    """

    mics = [device for device in devices if device.kind == "mic"]
    loopbacks = [device for device in devices if device.kind == "loopback"]
    for found, label in ((mics, "microphone"), (loopbacks, "WASAPI loopback")):
        if not found:
            raise AudioError(f"No {label} was found. Run `meetscribe devices`.")
    if mic_device:
        mic = _match(mics, mic_device, "microphone")
    else:
        named = [device for device in mics if device.name == default_input]
        mic = _only(named or mics, "microphone", default_input, "--mic-device")
    if system_device:
        system = _match(loopbacks, system_device, "WASAPI loopback")
    else:
        # PyAudioWPatch names the loopback after its output, with a suffix.
        wanted = default_output.lower()
        named = [device for device in loopbacks if device.name.lower().startswith(wanted)]
        exact = [device for device in named if device.name == f"{default_output} [Loopback]"]
        if default_output and not named:
            raise AudioError(
                f"The default output {default_output!r} has no loopback device. "
                "Pass --system-device. Known: " + ", ".join(device.name for device in loopbacks)
            )
        system = _only(exact or named, "WASAPI loopback", default_output, "--system-device")
    return mic, system


def _only(devices: list[AudioDevice], label: str, default: str, option: str) -> AudioDevice:
    """Return the one candidate. Picking among several could record the wrong device."""
    if len(devices) == 1:
        return devices[0]
    reason = f"the default is {default}" if default else "the system reports no default"
    raise AudioError(
        f"Cannot tell which {label} to record; {reason}. Pass {option} with one of: "
        + ", ".join(f"{device.name} ({device.id})" for device in devices)
    )


def _match(devices: list[AudioDevice], query: str, label: str) -> AudioDevice:
    """Match an id or a full name first, then a part of the name that fits one device."""
    needle = query.lower()
    for matches in (
        [device for device in devices if device.id == query],
        [device for device in devices if device.name == query],
        [device for device in devices if device.name.lower() == needle],
        [device for device in devices if needle in device.name.lower()],
    ):
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise AudioError(
                f"{query!r} matches more than one {label}. Use a full name or an index: "
                + ", ".join(f"{device.name} ({device.id})" for device in matches)
            )
    raise AudioError(
        f"No {label} matched {query!r}. Known: " + ", ".join(device.name for device in devices)
    )
