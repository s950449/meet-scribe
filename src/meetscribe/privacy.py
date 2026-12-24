"""Turn off usage reporting in the optional packages.

The CLI and its MCP worker call ``apply_privacy_defaults`` before any backend is
imported. Importing meetscribe changes nothing, so an application that uses it as
a library calls the function itself, before it imports one of these packages.
"""

from __future__ import annotations

import os
import sys

ENV_DEFAULTS = {
    # pyannote.audio reports each pipeline run, with the length of the recording.
    "PYANNOTE_METRICS_ENABLED": "0",
    # ONNX Runtime, which faster-whisper installs. It reads this when it is imported.
    "ORT_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    # A stored Hugging Face login is not needed for public models. HF_TOKEN still reaches
    # pyannote, which gets it as an argument.
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
}


def apply_privacy_defaults() -> None:
    """Set the defaults in this process. Variables that are already set win."""

    for name, value in ENV_DEFAULTS.items():
        os.environ.setdefault(name, value)
    # OpenVINO reports every import and has no variable against it, only CI=true or a consent
    # file in the home directory. It uses its own no-op stub when this package cannot be
    # imported, and None makes that import fail.
    sys.modules.setdefault("openvino_telemetry", None)  # type: ignore[arg-type]
