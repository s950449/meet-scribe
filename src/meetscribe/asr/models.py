"""Map the configured checkpoint onto each backend's on-disk format.

Breeze-ASR-25 is a Transformers Whisper checkpoint. MLX, GGML, and OpenVINO
each need a converted copy. Known public conversions are used when they exist.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from meetscribe import files
from meetscribe.errors import ModelMissing
from meetscribe.hub import local_path, shadow_note, split_revision
from meetscribe.programs import user_path

BREEZE = "MediaTek-Research/Breeze-ASR-25"
TURBO = "openai/whisper-large-v3-turbo"

# Community MLX conversions that mlx-whisper can download directly.
MLX_REPOS = {
    BREEZE: "schsu/breeze-asr-25-mlx",
    TURBO: "mlx-community/whisper-large-v3-turbo",
}

GGML_FILES = {
    BREEZE: "ggml-breeze-asr-25.bin",
    TURBO: "ggml-large-v3-turbo.bin",
}

GGML_TURBO_URL = (
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/"
    "5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo.bin"
)

OPENVINO_DIRS = {
    BREEZE: "breeze-asr-25-ov",
    TURBO: "whisper-large-v3-turbo-ov",
}

# Other names of the same checkpoint, for which the exported turbo model is no substitute.
_TURBO_NAMES = {
    TURBO,
    "turbo",
    "large-v3-turbo",
    "whisper-large-v3-turbo",
    "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    MLX_REPOS[TURBO],
}

# The converted copies that stand in for another model.
SUBSTITUTE_FILES = {GGML_FILES[TURBO], OPENVINO_DIRS[TURBO]}

_OPENVINO_MARKERS = (
    "openvino_encoder_model.xml",
    "openvino_decoder_model.xml",
    "openvino_model.xml",
    "generation_config.json",
)


def default_model_dir(environ: Mapping[str, str] | None = None, home: Path | None = None) -> Path:
    env = os.environ if environ is None else environ
    configured = env.get("MEETSCRIBE_MODEL_DIR", "").strip()
    if configured:
        return user_path(configured, "MEETSCRIBE_MODEL_DIR")
    home_dir = Path.home() if home is None else home
    return home_dir / ".cache" / "meetscribe" / "models"


def resolve_mlx_repo(model: str, fallback_model: str) -> tuple[str, str | None]:
    """Return an MLX repo id or a local directory, plus an optional warning."""

    selected = model.strip() or fallback_model.strip()
    local = existing_path(selected)
    if local is not None:
        return str(local), None
    note = shadow_note(selected)
    converted = converted_repo(selected, MLX_REPOS)
    if converted is not None:
        return converted, note
    lowered = selected.lower()
    if "mlx" in lowered or selected.startswith("mlx-community/"):
        return selected, note
    fallback = MLX_REPOS.get(fallback_model.strip(), MLX_REPOS[TURBO])
    warning = (
        f"{selected} has no pinned MLX conversion. mlx-whisper will load {fallback}. "
        "Convert it with scripts/convert_mlx.py on Apple Silicon."
    )
    return fallback, join_notes(warning, note)


def resolve_ggml_file(model: str, fallback_model: str, model_dir: Path) -> tuple[Path, str | None]:
    """Return a GGML file. Breeze falls back to large-v3-turbo when only that file exists."""

    selected = model.strip() or fallback_model.strip()
    direct = existing_path(selected)
    if direct is not None and direct.is_file():
        return direct, None
    note = shadow_note(selected)

    filename = GGML_FILES.get(selected, f"{_slug(selected)}.bin")
    wanted = model_dir / filename
    if files.is_file(wanted):
        return wanted, note

    if selected == BREEZE:
        turbo = model_dir / GGML_FILES[TURBO]
        warning = (
            f"GGML weights for {BREEZE} were not found at {wanted}. "
            "Convert them with scripts/convert_ggml.py."
        )
        if files.is_file(turbo):
            return turbo, join_notes(warning + f" Using {turbo.name} until then.", note)
        raise ModelMissing(join_notes(_ggml_missing(model_dir, wanted, turbo), note))

    missing = _ggml_missing(model_dir, wanted, model_dir / GGML_FILES[TURBO])
    raise ModelMissing(join_notes(missing, note))


def resolve_openvino_dir(
    model: str,
    fallback_model: str,
    model_dir: Path,
) -> tuple[Path, str | None]:
    """Return an OpenVINO IR directory exported by optimum-cli."""

    selected = model.strip() or fallback_model.strip()
    direct = existing_path(selected)
    if direct is not None:
        if _is_openvino_dir(direct):
            return direct, None
        raise ModelMissing(
            f"{direct} is not an OpenVINO model directory. "
            "Export the model with scripts/export_openvino.py and use the directory it writes."
        )
    note = shadow_note(selected)

    wanted_name = OPENVINO_DIRS.get(selected, OPENVINO_DIRS[TURBO])
    wanted = model_dir / wanted_name
    if _is_openvino_dir(wanted):
        if selected == BREEZE or selected in _TURBO_NAMES:
            return wanted, note
        warning = (
            f"There is no known OpenVINO IR for {selected}. Using {wanted.name} instead. "
            "To use your own, export it with scripts/export_openvino.py and set [asr].model "
            "to the path of its directory."
        )
        return wanted, join_notes(warning, note)

    if selected == BREEZE:
        turbo = model_dir / OPENVINO_DIRS[TURBO]
        warning = (
            f"OpenVINO IR for {BREEZE} was not found at {wanted}. "
            "Export it with scripts/export_openvino.py."
        )
        if _is_openvino_dir(turbo):
            return turbo, join_notes(warning + f" Using {turbo.name} until then.", note)
        raise ModelMissing(join_notes(_openvino_missing(model_dir, wanted, turbo), note))
    missing = _openvino_missing(model_dir, wanted, model_dir / OPENVINO_DIRS[TURBO])
    raise ModelMissing(join_notes(missing, note))


def is_substitute(saved: str, model: str, fallback_model: str) -> bool:
    """Whether a saved transcript used a converted turbo that was not asked for.

    This is for when the lookup fails, which would say it otherwise.
    """

    selected = model.strip() or fallback_model.strip()
    if Path(saved).name not in SUBSTITUTE_FILES:
        return False
    try:
        if local_path(selected) is not None:
            return False  # An explicit path never has a substitute.
    except ModelMissing:
        return False
    turbo = selected in _TURBO_NAMES or f"{_slug(selected)}.bin" in SUBSTITUTE_FILES
    return not turbo


def existing_path(model: str) -> Path | None:
    """The local model that an explicit path names. Other names are never looked up here."""

    path = local_path(model)
    if path is not None and not path.exists():
        raise ModelMissing(f"Model path not found: {path}")
    return path


def converted_repo(model: str, repos: Mapping[str, str]) -> str | None:
    """The published conversion of a checkpoint. A revision of the original does not fit it."""

    name, revision = split_revision(model)
    converted = repos.get(name)
    if converted is not None and revision is not None:
        raise ModelMissing(
            f"{name} is loaded from the conversion {converted}, which has its own revisions. "
            f"Use {converted}@<revision>."
        )
    return converted


def join_notes(text: str, note: str | None) -> str:
    return text if note is None else f"{text}\n{note}"


def _is_openvino_dir(path: Path) -> bool:
    return files.is_dir(path) and any(files.is_file(path / name) for name in _OPENVINO_MARKERS)


def _slug(value: str) -> str:
    return value.replace("/", "-")


def _ggml_missing(model_dir: Path, wanted: Path, turbo: Path) -> str:
    return (
        "GGML model not found. whisper.cpp / Vulkan needs a .bin file.\n"
        f"  expected: {wanted}\n"
        f"  or the fallback: {turbo}\n"
        f"Download the turbo weights from {GGML_TURBO_URL} into {model_dir}, "
        f"or run scripts/convert_ggml.py for {BREEZE}."
    )


def _openvino_missing(model_dir: Path, wanted: Path, turbo: Path) -> str:
    return (
        "OpenVINO IR directory not found.\n"
        f"  expected: {wanted}\n"
        f"  or the fallback: {turbo}\n"
        "Export with scripts/export_openvino.py."
    )
