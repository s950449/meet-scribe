"""Device choice and capture back ends, with fake tools and fake audio libraries."""

import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from meetscribe.audio import linux, portaudio, windows
from meetscribe.audio.control import RecordingControl
from meetscribe.audio.devices import AudioDevice, choose_linux_devices, choose_wasapi_devices
from meetscribe.audio.io import read_audio
from meetscribe.audio.linux import LinuxCapture
from meetscribe.audio.macos import MacOSCapture, _SystemHelper
from meetscribe.audio.pipe import PcmPipe
from meetscribe.audio.portaudio import SoundDeviceStream
from meetscribe.audio.sync import SyncedWavSession
from meetscribe.audio.windows import WindowsCapture, _open_wasapi, list_wasapi_devices
from meetscribe.cli import app
from meetscribe.errors import AudioError, MeetscribeError
from meetscribe.probe import system_audio_path

posix = pytest.mark.skipif(os.name == "nt", reason="uses executable scripts")

HEADSET = "bluez_input.AA_BB.0"
HEADSET_MONITOR = "bluez_output.AA_BB.1.monitor"
LAPTOP = "alsa_input.pci.analog-stereo"
LAPTOP_MONITOR = "alsa_output.pci.analog-stereo.monitor"


def source(name: str, number: int = 0) -> AudioDevice:
    kind = "monitor" if name.endswith(".monitor") else "mic"
    return AudioDevice(str(number), name, kind, api="pulse")


SOURCES = [
    source(name, n) for n, name in enumerate((LAPTOP_MONITOR, LAPTOP, HEADSET_MONITOR, HEADSET))
]


def names(*args, **kwargs):
    return tuple(device.name for device in choose_linux_devices(*args, **kwargs))


def test_linux_uses_the_defaults_not_the_first_listed() -> None:
    chosen = names(SOURCES, default_source=HEADSET, default_sink="bluez_output.AA_BB.1")
    assert chosen == (HEADSET, HEADSET_MONITOR)


def test_linux_default_source_that_is_a_monitor() -> None:
    sink = LAPTOP_MONITOR.removesuffix(".monitor")
    with pytest.raises(AudioError, match="--mic-device"):
        names(SOURCES, default_source=LAPTOP_MONITOR, default_sink=sink)
    chosen = names(SOURCES[:2], default_source=LAPTOP_MONITOR, default_sink=sink)
    assert chosen == (LAPTOP, LAPTOP_MONITOR)


def test_linux_never_records_a_monitor_as_the_microphone() -> None:
    monitors = [SOURCES[0], SOURCES[2]]
    with pytest.raises(AudioError, match="No microphone"):
        names(monitors, default_source=LAPTOP_MONITOR, default_sink="alsa_output.pci.analog-stereo")
    with pytest.raises(AudioError, match="No microphone"):
        names(SOURCES, mic_device=LAPTOP_MONITOR)


def test_linux_unclear_choice_is_an_error() -> None:
    with pytest.raises(AudioError, match="Cannot tell which microphone"):
        names(SOURCES)
    with pytest.raises(AudioError, match="has no monitor"):
        names(SOURCES, default_source=LAPTOP, default_sink="hdmi")
    with pytest.raises(AudioError, match="more than one"):
        names(SOURCES, mic_device="_input")


def test_named_devices_match_exactly_first_and_never_cross_kinds() -> None:
    usb = [source("usb", 1), source("usb.2", 2), source("usb.monitor", 10), source("usb.2.monitor")]
    assert names(usb, mic_device="usb", system_device="10") == ("usb", "usb.monitor")
    chosen = names(SOURCES, mic_device=LAPTOP, system_device="bluez")
    assert chosen == (LAPTOP, HEADSET_MONITOR)
    with pytest.raises(AudioError, match="No system monitor"):
        names(SOURCES, mic_device=LAPTOP, system_device=HEADSET)


def program(path: Path, body: str) -> None:
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)


PACTL = f"""
import sys
arguments = sys.argv[1:]
if arguments == ["list", "short", "sources"]:
    for number, name in enumerate({[device.name for device in SOURCES]!r}):
        print(number, name, "PipeWire", "s16le 2ch 48000Hz", "SUSPENDED", sep="\\t")
elif arguments == ["info"]:
    print("Default Sink: bluez_output.AA_BB.1")
    print("Default Source: {HEADSET}")
else:
    sys.exit(1)
"""

# Sends a constant level per device in real time and notes its arguments and pid.
PAREC = """
import os, sys, time
from pathlib import Path
here = Path(__file__).parent
device = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--device="))
with open(here / "calls", "a") as calls:
    calls.write(repr((os.getpid(), sys.argv[1:])) + "\\n")
level = 3000 if "input" in device else 9000
block = level.to_bytes(2, "little") * 320
while True:
    sys.stdout.buffer.write(block)
    sys.stdout.buffer.flush()
    time.sleep(0.02)
"""


@pytest.fixture
def tools(tmp_path: Path, monkeypatch) -> Path:
    directory = tmp_path / "bin"
    directory.mkdir()
    program(directory / "pactl", PACTL)
    program(directory / "parec", PAREC)
    monkeypatch.setenv("PATH", str(directory))
    return directory


def calls(tools: Path):
    path = tools / "calls"
    return [eval(line) for line in path.read_text().splitlines()] if path.exists() else []


def running(pid: int) -> bool:
    """Linux only. A process that has ended but was not reaped yet does not count."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except FileNotFoundError:
        return False


def assert_gone(pid: int) -> None:
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


# --version is harmless if the guard ever fails.
@pytest.mark.parametrize(
    "command",
    [
        ["parec", "--version"],
        [b"/usr/bin/parec", "--version"],
        ["env", "parec", "--version"],
        ["sh", "-c", "exec parec --version"],
        "true; parec --version",
    ],
)
def test_the_suite_cannot_start_a_real_recorder(command) -> None:
    with pytest.raises(AudioError, match="must not open"):
        subprocess.Popen(command, shell=isinstance(command, str))
    if isinstance(command, str):
        with pytest.raises(AudioError, match="must not open"):
            os.system(command)


def test_children_of_the_suite_cannot_reach_an_audio_server() -> None:
    names = ["PULSE_SERVER", "PIPEWIRE_REMOTE", "PULSE_RUNTIME_PATH", "ALSA_CONFIG_PATH"]
    script = f"import os; print(*(os.environ.get(name) for name in {names}))"
    child = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=True
    )
    assert child.stdout.split() == ["unix:/nonexistent", *["/nonexistent"] * 2, "/dev/null"]
    result = CliRunner().invoke(app, ["--version"], env={"OTHER": "1"})
    assert result.exit_code == 0
    assert os.environ["PULSE_SERVER"] == "unix:/nonexistent"


@posix
def test_linux_records_the_defaults_through_parec(tmp_path: Path, tools: Path) -> None:
    control, heard = RecordingControl(), set()

    def on_event(event) -> None:
        if dict(event.data).get("peak"):
            heard.add(event.track_id)
        if len(heard) == 2:
            control.stop()

    result = LinuxCapture(sample_rate=16000).record(
        tmp_path / "take", duration_s=30, control=control, on_event=on_event
    )
    started = calls(tools)
    devices = sorted(arg for _, args in started for arg in args if arg.startswith("--device="))
    assert devices == [f"--device={HEADSET}", f"--device={HEADSET_MONITOR}"]
    for pid, args in started:
        assert {"--raw", "--format=s16le", "--rate=16000", "--channels=1"} <= set(args)
        assert "--property=node.dont-reconnect=true" in args
        assert_gone(pid)
    levels = [round(read_audio(track.path)[0].max() * 32768, -2) for track in result.tracks]
    assert levels == [3000, 9000]


@posix
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_a_terminated_record_command_leaves_a_complete_take(
    tmp_path: Path, tools: Path, name: str
) -> None:
    take = tmp_path / "take"
    # A real process, with the fake tools as its only PATH.
    child = subprocess.Popen(
        [sys.executable, "-m", "meetscribe", "record", "--backend", "linux", "-o", str(take)],
        env={**os.environ, "PYTHONPATH": str(Path(linux.__file__).parents[2])},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while not (take / "system.wav").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        child.send_signal(getattr(signal, name))
        output, _ = child.communicate(timeout=30)
    finally:
        child.kill()
    assert child.returncode == 128 + getattr(signal, name), output
    assert f"Stopped by {name}" in output and str(take) in output
    assert (take / "session.json").is_file()
    assert len(calls(tools)) == 2
    for pid, _ in calls(tools):
        assert_gone(pid)


RECORD = [sys.executable, "-m", "meetscribe", "--json-events", "record", "--backend", "linux"]

# Another thread, as with --live, blocks on standard output and holds its lock.
HOLD_OUTPUT = """
import sys, threading, time
from pathlib import Path
from meetscribe.cli import app

take = Path(sys.argv[1])

def hold():
    while not (take / "system.wav").exists():
        time.sleep(0.01)
    sys.stdout.buffer.write(b"x" * 100000)

threading.Thread(target=hold, daemon=True).start()
app(["--json-events", "record", "--backend", "linux", "-o", str(take)])
"""


@posix
@pytest.mark.parametrize("command", [RECORD, [sys.executable, "-c", HOLD_OUTPUT]])
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_a_stop_releases_the_devices_while_output_is_blocked(
    tmp_path: Path, tools: Path, command: list[str], name: str
) -> None:
    import fcntl

    if not hasattr(fcntl, "F_SETPIPE_SZ"):
        pytest.skip("needs a small pipe")
    take = tmp_path / "take"
    reader, writer = os.pipe()  # Nobody reads it until the command has ended.
    fcntl.fcntl(writer, fcntl.F_SETPIPE_SZ, 4096)
    os.write(writer, b"." * 3500)
    child = subprocess.Popen(
        [*command, *(["-o"] if command is RECORD else []), str(take)],
        env={**os.environ, "PYTHONPATH": str(Path(linux.__file__).parents[2])},
        stdout=writer,
        stderr=subprocess.DEVNULL,
    )
    os.close(writer)
    try:
        wait_until(lambda: (take / "system.wav").exists())
        time.sleep(3)  # Status events fill the rest of the pipe.
        assert child.poll() is None
        child.send_signal(getattr(signal, name))
        sent = time.monotonic()
        wait_until(lambda: not any(running(pid) for pid, _ in calls(tools)))
        assert time.monotonic() - sent < 2
        assert child.wait(timeout=20) == 128 + getattr(signal, name)
    finally:
        child.kill()
        child.wait()
        output = os.read(reader, 65536)
        os.close(reader)
    assert b"Stopped by" not in output  # It really was blocked.
    assert (take / "session.json").is_file()
    assert read_audio(take / "mic.wav")[0].size == read_audio(take / "system.wav")[0].size
    assert len(calls(tools)) == 2


@posix
def test_the_duration_releases_the_devices_while_output_is_blocked(
    tmp_path: Path, tools: Path
) -> None:
    import fcntl

    if not hasattr(fcntl, "F_SETPIPE_SZ"):
        pytest.skip("needs a small pipe")
    take = tmp_path / "take"
    reader, writer = os.pipe()
    fcntl.fcntl(writer, fcntl.F_SETPIPE_SZ, 4096)
    os.write(writer, b"." * 3500)
    child = subprocess.Popen(
        [*RECORD, "--duration", "3", "-o", str(take)],
        env={**os.environ, "PYTHONPATH": str(Path(linux.__file__).parents[2])},
        stdout=writer,
        stderr=subprocess.DEVNULL,
    )
    os.close(writer)
    try:
        wait_until(lambda: (take / "session.json").exists())
        assert not any(running(pid) for pid, _ in calls(tools))
        assert child.poll() is None  # It still waits for a reader.
        with os.fdopen(reader, "rb") as output:
            assert b'"done"' in output.read()
        assert child.wait(timeout=20) == 0
    finally:
        child.kill()
        child.wait()


@posix
def test_ctrl_z_pauses_and_does_not_suspend(tmp_path: Path, tools: Path) -> None:
    take = tmp_path / "take"
    child = subprocess.Popen(
        [*RECORD, "-o", str(take)],
        env={**os.environ, "PYTHONPATH": str(Path(linux.__file__).parents[2])},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        wait_until(lambda: (take / "system.wav").exists())
        time.sleep(1)
        child.send_signal(signal.SIGTSTP)
        time.sleep(3)
        waited, _ = os.waitpid(child.pid, os.WNOHANG | os.WUNTRACED)
        assert waited == 0  # Neither stopped nor ended.
        child.send_signal(signal.SIGINT)
        output, _ = child.communicate(timeout=30)
    finally:
        child.kill()
    assert child.returncode == 0, output
    assert "Ctrl+Z pauses the recording" in output and '"paused"' in output
    samples, rate = read_audio(take / "mic.wav")
    assert samples.size / rate < 3  # Without the pause it would be more than 4 s.


@posix
def test_linux_child_processes_end_when_recording_fails(tmp_path: Path, tools: Path) -> None:
    def broken(event) -> None:
        raise RuntimeError("sink failed")

    with pytest.raises(RuntimeError, match="sink failed"):
        LinuxCapture(sample_rate=16000).record(tmp_path / "take", on_event=broken)
    assert len(calls(tools)) <= 2
    for pid, _ in calls(tools):
        assert_gone(pid)


@posix
def test_linux_reports_a_parec_error_at_once(tmp_path: Path, tools: Path) -> None:
    program(tools / "parec", 'import sys; sys.exit("Stream error: No such entity")')
    with pytest.raises(AudioError, match="No such entity"):
        LinuxCapture(sample_rate=16000).record(tmp_path / "take")


@posix
def test_linux_discards_audio_after_the_server_moves_the_stream(
    tmp_path: Path, tools: Path
) -> None:
    # PulseAudio may move a monitor stream to a microphone when the headset disappears.
    program(
        tools / "parec",
        f"""
import sys, time
print("Stream moved to device {HEADSET} (1, not suspended).", file=sys.stderr, flush=True)
while True:
    sys.stdout.buffer.write(bytes([0, 64]) * 320)
    sys.stdout.buffer.flush()
    time.sleep(0.02)
""",
    )
    session = SyncedWavSession(tmp_path / "take", sample_rate=16000)
    stream = linux._open_source(SOURCES[2], "system", session, 16000)
    stream.start()
    deadline = time.monotonic() + 10
    while stream.failure() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "moved to" in stream.failure()
    session.finish(datetime.now().astimezone())
    assert not (tmp_path / "take" / "system.wav").exists()


def wait_until(condition) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


@posix
def test_another_device_at_connect_is_a_warning(tmp_path: Path, tools: Path) -> None:
    status = "Time: 1.0 sec; Latency: 50 usec.        \\r"
    program(
        tools / "parec",
        f"""
import sys, time
device = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--device="))
other = device if "input" in device else "{HEADSET}"
print(f"Connected to device {{other}} (index: 7, suspended: no).", file=sys.stderr, flush=True)
sys.stderr.write("{status}" * 20000)
sys.stderr.flush()
while True:
    sys.stdout.buffer.write(bytes(640))
    sys.stdout.buffer.flush()
    time.sleep(0.02)
""",
    )
    control, warnings = RecordingControl(), []

    def on_event(event) -> None:
        if event.status == "warning":
            warnings.append(event)
            control.stop()

    LinuxCapture(sample_rate=16000).record(
        tmp_path / "take", duration_s=30, control=control, on_event=on_event
    )
    assert [event.track_id for event in warnings] == ["system"]
    assert HEADSET in warnings[0].message and HEADSET_MONITOR in warnings[0].message


def test_status_without_newlines_stays_bounded(tmp_path: Path) -> None:
    longest = []

    class Stderr:
        left = 200

        def read1(self, size):
            longest.append(len(sys._getframe(1).f_locals["rest"]))
            self.left -= 1
            return b"x" * size if self.left else b""

        def __enter__(self):
            return self

        def __exit__(self, *error) -> None:
            pass

    pipe = PcmPipe(SimpleNamespace(stderr=Stderr()), "fake", SyncedWavSession(tmp_path), "mic", 10)
    pipe._drain()
    assert max(longest) <= 4096
    assert [len(message) for message in pipe._messages] == [500]


def fake_sounddevice(
    monkeypatch, *inputs: str, error: Exception | None = None, latency=0.0, streams=None
):
    opened = []
    streams = [] if streams is None else streams

    class InputStream:
        def __init__(self, device=None, **kwargs) -> None:
            if error is not None:
                raise error
            opened.append(device)
            self.latency = latency
            streams.append(kwargs)

    module = ModuleType("sounddevice")
    module.query_devices = lambda: [{"name": name, "max_input_channels": 2} for name in inputs]
    module.InputStream = InputStream
    monkeypatch.setitem(sys.modules, "sounddevice", module)
    return opened


def test_linux_without_parec_needs_an_exact_portaudio_name(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: None)
    session = SyncedWavSession(tmp_path)
    monitor = source("headset.monitor")
    opened = fake_sounddevice(monkeypatch, "headset", "default", "headset.monitor (ALSA)")
    with pytest.raises(AudioError, match="parec was not found"):
        linux._open_source(monitor, "system", session, 48000)
    assert opened == []
    opened = fake_sounddevice(monkeypatch, "headset", "headset.monitor")
    linux._open_source(monitor, "system", session, 48000)
    assert opened == [1]


def test_microphone_latency_is_allowed_for_after_a_pause(tmp_path: Path, monkeypatch) -> None:
    streams, now = [], [0.0]
    fake_sounddevice(monkeypatch, latency=0.4, streams=streams)
    monkeypatch.setattr(portaudio, "time", SimpleNamespace(monotonic=lambda: now[0]))
    control = RecordingControl(clock=lambda: now[0])
    session = SyncedWavSession(tmp_path, sample_rate=100, control=control)
    SoundDeviceStream(None, "mic", session, 100, extra="capture-linux")
    for spoken in range(100):  # Tenths of a second; paused from 3 s to 6 s.
        now[0] = spoken / 10
        if spoken in (30, 60):
            control.toggle_pause()
        now[0] += 0.1 + 0.6  # Delivered later than the device admits.
        level = 0.9 if 30 <= spoken < 60 else 0.2
        streams[0]["callback"](np.full((10, 1), level, dtype=np.float32), 10, None, None)
    session.finish(datetime.now().astimezone())
    samples, _ = read_audio(tmp_path / "mic.wav")
    assert 0.1 < samples.max() < 0.5


def test_portaudio_errors_are_meetscribe_errors(tmp_path: Path, monkeypatch) -> None:
    fake_sounddevice(monkeypatch, error=ValueError("No input device matching 'x'"))
    device = AudioDevice("3", "x", "mic", api="portaudio")
    with pytest.raises(MeetscribeError, match="No input device"):
        linux._open_source(device, "mic", SyncedWavSession(tmp_path), 48000)


@posix
def test_devices_marks_the_defaults(tools: Path, monkeypatch) -> None:
    monkeypatch.setattr("platform.system", lambda: "Linux")
    output = CliRunner().invoke(app, ["devices"]).stdout
    marked = [line.split()[2] for line in output.splitlines() if "(default)" in line]
    assert marked == [HEADSET_MONITOR, HEADSET]


@posix
def test_devices_starts_pactl_by_its_full_path(tools: Path, monkeypatch) -> None:
    started, run = [], subprocess.run

    def record(command, **kwargs):
        started.append(command[0])
        return run(command, **kwargs)

    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr(subprocess, "run", record)
    monkeypatch.chdir(tools.parent)
    # A relative directory comes first, as in PATH=bin:$PATH.
    monkeypatch.setenv("PATH", tools.name + os.pathsep + os.environ["PATH"])
    assert CliRunner().invoke(app, ["devices"]).exit_code == 0
    assert started and set(started) == {str(tools / "pactl")}


def test_run_rejects_system_without_a_source(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "meetscribe.cli.record_audio", lambda *a, **k: pytest.fail("must not record")
    )
    result = CliRunner().invoke(app, ["run", "--system", str(tmp_path / "system.wav")])
    assert result.exit_code == 1
    assert "--system" in result.output


# Windows


def fake_wasapi(monkeypatch, *, default_output: int = 1, fail_open: bool = False, latency=0.0):
    module = ModuleType("pyaudiowpatch")
    module.paWASAPI, module.paInt16, module.paContinue, module.paComplete = 13, 8, 0, 1
    module.instances = []
    infos = [
        {"name": "Mic (USB)", "maxInputChannels": 1},
        {"name": "Speakers (Realtek)", "maxOutputChannels": 2},
        {"name": "HDMI (Intel)", "maxOutputChannels": 2},
        {"name": "HDMI (Intel) [Loopback]", "maxInputChannels": 2, "isLoopbackDevice": True},
        {"name": "Speakers (Realtek) [Loopback]", "maxInputChannels": 2, "isLoopbackDevice": True},
    ]

    class PyAudio:  # Like the real class, it has no paWASAPI attribute.
        def __init__(self) -> None:
            self.terminated = False
            module.instances.append(self)

        def get_host_api_info_by_type(self, kind):
            assert kind == 13
            return {"index": 2, "defaultInputDevice": 0, "defaultOutputDevice": default_output}

        def get_device_count(self):
            return len(infos)

        def get_device_info_by_index(self, index):
            return {"hostApi": 2, "defaultSampleRate": 48000.0, **infos[index]}

        def open(self, **kwargs):
            if fail_open:
                raise OSError(-9996, "Invalid device")
            self.options = kwargs
            return SimpleNamespace(
                start_stream=lambda: None,
                stop_stream=lambda: None,
                close=lambda: None,
                get_input_latency=lambda: latency,
            )

        def terminate(self) -> None:
            self.terminated = True

    module.PyAudio = PyAudio
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", module)
    return module


def test_windows_capture_starts_with_the_default_loopback(tmp_path: Path, monkeypatch) -> None:
    module = fake_wasapi(monkeypatch)
    control = RecordingControl()

    def on_event(event) -> None:
        if event.status != "recording":
            return
        for audio in module.instances[1:]:
            frames = np.full(4800 * audio.options["channels"], 8000, dtype="<i2").tobytes()
            assert audio.options["stream_callback"](frames, 4800, None, None) == (None, 0)
        control.stop()
        assert audio.options["stream_callback"](frames, 4800, None, None) == (None, 1)

    result = WindowsCapture().record(tmp_path, control=control, on_event=on_event)
    opened = [audio.options["input_device_index"] for audio in module.instances[1:]]
    assert opened == [0, 4]
    assert len(result.tracks) == 2
    assert all(audio.terminated for audio in module.instances)


def test_windows_latency_is_allowed_for_after_a_pause(tmp_path: Path, monkeypatch) -> None:
    module, now = fake_wasapi(monkeypatch, latency=0.4), [0.0]
    monkeypatch.setattr(windows, "time", SimpleNamespace(monotonic=lambda: now[0]))
    control = RecordingControl(clock=lambda: now[0])
    session = SyncedWavSession(tmp_path, sample_rate=100, control=control)
    _open_wasapi(AudioDevice("0", "Mic", "mic", 100, 1), "mic", session, 100)
    for at in (1.0, 3.0):
        now[0] = at
        control.toggle_pause()
    callback = module.instances[0].options["stream_callback"]
    for at, level in ((0.5, 3000), (3.6, 30000), (4.0, 3000)):
        now[0] = at
        callback(np.full(10, level, dtype="<i2").tobytes(), 10, None, None)
    session.finish(datetime.now().astimezone())
    samples, _ = read_audio(tmp_path / "mic.wav")
    assert 0.05 < samples.max() < 0.5


def test_windows_does_not_pick_an_arbitrary_loopback(monkeypatch) -> None:
    fake_wasapi(monkeypatch)
    devices, default_input, _ = list_wasapi_devices()
    for output, message in (("Headset (BT)", "has no loopback"), ("", "Cannot tell which")):
        with pytest.raises(AudioError, match=message):
            choose_wasapi_devices(devices, default_input=default_input, default_output=output)
    _, system = choose_wasapi_devices(
        devices, default_input=default_input, system_device="HDMI", default_output="Headset (BT)"
    )
    assert system.name == "HDMI (Intel) [Loopback]"


def test_windows_open_failure_is_reported(tmp_path: Path, monkeypatch) -> None:
    module = fake_wasapi(monkeypatch, fail_open=True)
    device = AudioDevice("0", "Mic (USB)", "mic", 48000, 1)
    with pytest.raises(MeetscribeError, match="Invalid device"):
        _open_wasapi(device, "mic", SyncedWavSession(tmp_path), 48000)
    assert module.instances[0].terminated


# macOS


def silent_mic(device, track, session, rate):
    session.write(track, time.monotonic(), np.full(rate, 0.2, dtype=np.float32), rate)


def test_macos_rejects_a_system_device(tmp_path: Path) -> None:
    capture = MacOSCapture(system_device="BlackHole", mic_opener=lambda *a: pytest.fail("opened"))
    with pytest.raises(AudioError, match="BlackHole"):
        capture.record(tmp_path)


def test_macos_configured_helper_must_exist(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MEETSCRIBE_SYSTEM_AUDIO_BIN", str(tmp_path / "missing"))
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/other-helper")
    with pytest.raises(AudioError, match="MEETSCRIBE_SYSTEM_AUDIO_BIN is not a file"):
        MacOSCapture(mic_opener=lambda *a: pytest.fail("opened")).record(tmp_path / "take")


@pytest.mark.parametrize("value", ["./helper", "helper", "~/helper"])
def test_macos_configured_helper_is_never_looked_up_on_path(
    tmp_path: Path, monkeypatch, value: str
) -> None:
    here, installed = tmp_path / "here", tmp_path / "bin"
    for directory in (here, installed):
        directory.mkdir()
        (directory / "helper").write_text("")
        (directory / "helper").chmod(0o755)
    monkeypatch.chdir(here)
    monkeypatch.setenv("HOME", str(here))
    monkeypatch.setenv("USERPROFILE", str(here))
    monkeypatch.setenv("PATH", str(installed))
    monkeypatch.setenv("MEETSCRIBE_SYSTEM_AUDIO_BIN", value)
    started = []

    def refuse(binary, *args):
        started.append(binary)
        raise AudioError("stop")

    def mic(*args):
        return SimpleNamespace(stop=lambda: None, close=lambda: None)

    monkeypatch.setattr("meetscribe.audio.macos._SystemHelper", refuse)
    with pytest.raises(AudioError, match="stop"):
        MacOSCapture(mic_opener=mic).record(tmp_path / "take", duration_s=0)
    assert started == [str(here / "helper")] == [system_audio_path()]


@posix
@pytest.mark.parametrize("leaves_group", [False, True])
def test_macos_wrapper_script_cannot_leave_a_recorder_behind(
    tmp_path: Path, leaves_group: bool
) -> None:
    pid_file, wrapper = tmp_path / "pid", tmp_path / "helper"
    recorder = tmp_path / "recorder"
    program(
        recorder,
        f"""
import os, pathlib, signal, time
if {leaves_group}:
    os.setsid()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))
while True:
    os.write(1, bytes(1920))
    time.sleep(0.02)
""",
    )
    wrapper.write_text(f"#!/bin/sh\n{recorder}\necho done >&2\n")  # No exec.
    wrapper.chmod(0o755)
    session = SyncedWavSession(tmp_path / "take")
    helper = _SystemHelper(str(wrapper), session, "system", 48000)
    helper.start()
    wait_until(lambda: helper.received)
    helper.close()
    received = helper.received
    pid = int(pid_file.read_text())

    def gone() -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    wait_until(gone)  # Killed with its group, or by the closed pipe.
    assert helper.received == received
    session.finish(datetime.now().astimezone())


@posix
def test_macos_helper_that_exits_early_is_reported_while_recording(tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    program(helper, 'import sys; sys.exit("Screen Recording permission denied")')
    # No duration and no stop: only the helper's exit can end this take.
    with pytest.raises(AudioError, match="Screen Recording permission denied"):
        MacOSCapture(helper=str(helper), mic_opener=silent_mic).record(tmp_path / "take")
    assert read_audio(tmp_path / "take" / "mic.wav")[0].max() > 0.1


@posix
def test_macos_helper_that_crashes_later_leaves_the_mic_recording(tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    program(
        helper,
        "import sys; sys.stdout.buffer.write(bytes(9600)); sys.stdout.flush(); "
        'sys.exit("display gone")',
    )
    control, events = RecordingControl(), []

    def on_event(event) -> None:
        events.append(event)
        if event.status == "warning":
            control.stop()

    result = MacOSCapture(helper=str(helper), mic_opener=silent_mic).record(
        tmp_path / "take", control=control, on_event=on_event
    )
    assert "display gone" in next(e.message for e in events if e.status == "warning")
    assert [track.track_id for track in result.tracks] == ["mic", "system"]


def _open_parec(tmp_path: Path) -> None:
    device = linux.AudioDevice(id="1", name="mic", kind="mic", api="pulse")
    linux._open_source(device, "mic", SyncedWavSession(tmp_path / "take"), 16000)


def test_pulse_programs_from_a_relative_path_entry_are_absolute(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "bin").mkdir()
    for name in ("pactl", "parec"):
        (tmp_path / "bin" / name).write_text("")
        (tmp_path / "bin" / name).chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "bin")
    started = []

    def refuse(command, **kwargs):
        started.append(command[0])
        raise OSError("not started")

    monkeypatch.setattr(linux.subprocess, "Popen", refuse)
    monkeypatch.setattr(linux.subprocess, "run", refuse)
    for call in (linux.list_pulse_sources, linux.default_pulse_devices):
        with pytest.raises(AudioError, match="not started"):
            call()
    with pytest.raises(AudioError, match="not started"):
        _open_parec(tmp_path)
    folder = tmp_path / "bin"
    assert started == [str(folder / "pactl"), str(folder / "pactl"), str(folder / "parec")]


def test_guard_still_stops_the_real_recorder(tmp_path: Path, monkeypatch) -> None:
    # The lookup finds a parec outside the tests' directory, as it would the real one. Nothing
    # exists at this path, so that nothing could start even without the guard.
    monkeypatch.setattr("meetscribe.programs.shutil.which", lambda name: f"/nonexistent/{name}")
    with pytest.raises(AudioError, match="Tests must not open a real input stream"):
        _open_parec(tmp_path)
