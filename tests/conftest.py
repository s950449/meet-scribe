from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from meetscribe.errors import AudioError

# Never undone, so that child processes and threads that outlive a test inherit it: no audio
# server or device can be reached, whatever starts the recorder.
NO_AUDIO = {
    "PULSE_SERVER": "unix:/nonexistent",
    "PIPEWIRE_REMOTE": "/nonexistent",
    "PULSE_RUNTIME_PATH": "/nonexistent",
    "JACK_NO_START_SERVER": "1",
    "ALSA_CONFIG_PATH": "/dev/null",
}
os.environ.update(NO_AUDIO)

_LEAKY_PREFIXES = ("MEETSCRIBE_", "SLACK_", "OPENAI_")


@pytest.fixture(autouse=True)
def isolated_user_state(tmp_path_factory: pytest.TempPathFactory, monkeypatch) -> None:
    """Keep the developer's config, tokens, and outbox out of every test."""

    root: Path = tmp_path_factory.mktemp("user-state")
    for name in list(os.environ):
        if name.startswith(_LEAKY_PREFIXES):
            monkeypatch.delenv(name)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(root / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(root / "state"))


_RECORDERS = {"parec", "parecord", "pacat", "pw-record", "pw-cat", "arecord"}
_RECORDERS.add("meetscribe-system-audio")


@pytest.fixture(autouse=True)
def no_real_audio_device(monkeypatch, tmp_path_factory) -> None:
    """Where an audio library is installed, a test must fail rather than record the room."""

    def blocked(*args: object, **kwargs: object) -> None:
        raise AudioError("Tests must not open a real input stream")

    # A second layer for recorders that are programs. A fake one in a test's directory may run.
    root = tmp_path_factory.getbasetemp().resolve()

    def check(*commands: object) -> None:
        for command in commands:
            parts = [command] if isinstance(command, (str, bytes, os.PathLike)) else list(command)
            for part in map(os.fsdecode, parts):
                for word in {part, *re.split(r"[\s;&|()'\"`]+", part)}:  # Also inside sh -c "...".
                    if Path(word).name not in _RECORDERS:
                        continue
                    if not Path(shutil.which(word) or word).resolve().is_relative_to(root):
                        blocked()

    popen, system = subprocess.Popen.__init__, os.system

    def guarded(self, args, *rest: object, **kwargs: object) -> None:
        check(args, kwargs.get("executable") or "")
        popen(self, args, *rest, **kwargs)

    def guarded_system(command):
        check(command)
        return system(command)

    monkeypatch.setattr(subprocess.Popen, "__init__", guarded)
    monkeypatch.setattr(os, "system", guarded_system)
    for name in ("posix_spawn", "posix_spawnp"):
        spawn = getattr(os, name, None)
        if spawn is not None:

            def guarded_spawn(path, argv, *rest, _spawn=spawn, **kwargs):
                check(path, argv)
                return _spawn(path, argv, *rest, **kwargs)

            monkeypatch.setattr(os, name, guarded_spawn)

    if importlib.util.find_spec("pyaudiowpatch") is not None:
        monkeypatch.setattr("pyaudiowpatch.PyAudio.open", blocked)
    spec = importlib.util.find_spec("sounddevice")
    if spec is None:
        return

    fake = ModuleType("sounddevice")
    fake.__spec__ = spec
    fake.InputStream = blocked
    fake.query_devices = list
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
