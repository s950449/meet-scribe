from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from meetscribe.errors import AudioError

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


@pytest.fixture(autouse=True)
def no_real_audio_device(monkeypatch) -> None:
    """Where an audio library is installed, a test must fail rather than record the room."""

    def blocked(*args: object, **kwargs: object) -> None:
        raise AudioError("Tests must not open a real input stream")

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
