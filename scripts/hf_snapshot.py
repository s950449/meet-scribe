"""Download one pinned revision of a checkpoint for the conversion scripts."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

BREEZE = "MediaTek-Research/Breeze-ASR-25"
# The commits that were current on 2026-12-24. Another model is loaded from its main branch.
REVISIONS = {
    BREEZE: "cffe7ccb404d025296a00758d0a33468bec3a9d0",
    "openai/whisper-large-v3-turbo": "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
}
# The names that the converters load. Beside other ones they would fall back to a pickle.
SAFE_WEIGHTS = ("model.safetensors", "model.safetensors.index.json")
NO_REPORTING = {"HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--revision",
        default="",
        help="Commit, tag or branch to download. Default: the pinned commit, or main",
    )
    parser.add_argument(
        "--allow-pickle",
        action="store_true",
        help="Accept pytorch_model*.bin weights. Loading such a file can run code from the model",
    )


def user_path(value: str) -> Path:
    """An absolute path. Without ``./``, a program could take it for an option or a model name."""

    try:
        return Path(value).expanduser().absolute()
    except RuntimeError as exc:
        raise SystemExit(f"Path not found: {value} ({exc})") from exc


def present(path: Path) -> bool:
    """Path.exists(), which on Python 3.14 also says no when permission is denied."""

    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        raise SystemExit(f"Cannot access {path}: {exc.strerror}") from exc
    return True


def snapshot(
    model: str,
    revision: str,
    *,
    allow_pickle: bool,
    extra: tuple[str, ...] = (),
    pickle_first: bool = False,
) -> Path:
    """Return a local directory. A path has to start with ./, ../, ~ or /.

    Without ``allow_pickle`` the directory must have safetensors weights. ``pickle_first`` is
    for a converter that loads pytorch_model.bin even beside them.
    """

    for name, value in NO_REPORTING.items():
        os.environ.setdefault(name, value)
    path = _directory(model, revision, allow_pickle, extra)
    if allow_pickle:
        return path
    if not any((path / name).exists() for name in SAFE_WEIGHTS):
        raise SystemExit(f"{path} has no safetensors weights. See --allow-pickle.")
    if pickle_first and present(path / "pytorch_model.bin"):
        raise SystemExit(
            f"{path} holds pytorch_model.bin, which the converter prefers. Loading it can run "
            "code from the model; pass --allow-pickle to accept that."
        )
    return path


def _directory(model: str, revision: str, allow_pickle: bool, extra: tuple[str, ...]) -> Path:
    if model.startswith((".", "~")) or Path(model).is_absolute():
        path = user_path(model)
        if not present(path) or not path.is_dir():
            raise SystemExit(f"Model directory not found: {path}")
        return path
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("huggingface_hub is missing. Run the command in --help.") from exc
    revision = revision or REVISIONS.get(model, "main")
    # Skip training state (optimizer, scheduler, random_states_*.pkl): ~15 GB for Breeze.
    patterns = ["*.json", "*.txt", "model*.safetensors", *extra]
    if allow_pickle:
        patterns.append("pytorch_model*.bin")
    print(f"Fetching {model} at {revision} from Hugging Face", file=sys.stderr)
    return Path(snapshot_download(model, revision=revision, allow_patterns=patterns))
