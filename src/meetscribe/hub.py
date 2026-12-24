"""Models from the Hugging Face Hub: pinned revisions, and the local cache first."""

from __future__ import annotations

import logging
import os
import re
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from importlib import import_module
from pathlib import Path
from typing import Any

from meetscribe import files as paths
from meetscribe.errors import BackendNotInstalled, ModelMissing
from meetscribe.events import log_event
from meetscribe.net import display_url
from meetscribe.types import ProgressEvent

# The commits that were current on 2026-12-24. A revision belongs to one repository, so any
# other model id is loaded without one.
PINNED_REVISIONS = {
    "pyannote/speaker-diarization-community-1": "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee",
    "schsu/breeze-asr-25-mlx": "6e48985d562fcf19e80daf8bebf84fb994fb3cc7",
    "mlx-community/whisper-large-v3-turbo": "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb",
    "mobiuslabsgmbh/faster-whisper-large-v3-turbo": "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
    "Systran/faster-whisper-large-v3": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
    "Systran/faster-whisper-large-v2": "f0fe81560cb8b68660e564f55dd99207059c092e",
    "Systran/faster-whisper-large-v1": "b07c8d4be0be90092aa01a29c975077acb8d15c9",
    "Systran/faster-whisper-medium": "08e178d48790749d25932bbc082711ddcfdfbc4f",
    "Systran/faster-whisper-medium.en": "a29b04bd15381511a9af671baec01072039215e3",
    "Systran/faster-whisper-small": "536b0662742c02347bc0e980a01041f333bce120",
    "Systran/faster-whisper-small.en": "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
    "Systran/faster-whisper-base": "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
    "Systran/faster-whisper-base.en": "3d3d5dee26484f91867d81cb899cfcf72b96be6c",
    "Systran/faster-whisper-tiny": "d90ca5fe260221311c53c58e660288d3deb8d356",
    "Systran/faster-whisper-tiny.en": "0d3d19a32d3338f10357c0889762bd8d64bbdeba",
    "Systran/faster-distil-whisper-large-v3": "c3058b475261292e64a0412df1d2681c06260fab",
}


def split_revision(model: str) -> tuple[str, str | None]:
    """Split ``owner/name@revision``."""

    repo, _, revision = model.partition("@")
    return repo, revision or None


def model_version(model: str) -> str:
    """The model with the revision that is loaded for it, or its full path, for checkpoints."""

    path = local_path(model)
    if path is not None:
        return str(path.resolve())
    repo, revision = split_revision(model)
    return f"{repo}@{revision or PINNED_REVISIONS.get(repo) or 'main'}"


def local_path(model: str) -> Path | None:
    """The path in an explicit form: ./, ../, ~ or absolute. Any other name is a model id.

    It is returned as an absolute one: ``str(Path("./x"))`` is ``x``, a model id again.
    """

    if not (re.match(r"~|\.{1,2}([/\\]|$)", model) or Path(model).is_absolute()):
        return None
    try:
        path = Path(model).expanduser().absolute()
    except RuntimeError as exc:
        raise ModelMissing(f"Model path not found: {model} ({exc})") from exc
    # A file keeps its name: in the Hugging Face cache it is a link to one without a name.
    return path.resolve() if paths.is_dir(path) else path.parent.resolve() / path.name


def shadow_note(model: str) -> str | None:
    """Say that a file or directory in the current directory has the name of the model id."""

    try:
        if not model or not Path(model).exists():
            return None
    except OSError:  # Only a hint: a folder without permission, or a name that is too long.
        return None
    return (
        f"{model} also exists in the current directory and is not used, because a plain name "
        f"is a model id. Write ./{model} to load it."
    )


def fetch_snapshot(
    model: str,
    files: Sequence[str],
    *,
    required: Sequence[str],
    pinned_files: Sequence[str] = (),
    stage: str,
    setting: str,
    token: str | None = None,
    on_event: Callable[[ProgressEvent], None] | None = None,
) -> Path:
    """Return the local directory of a model, downloading it only when the cache lacks it.

    ``files`` and ``required`` are patterns; a cached copy counts when it has every required
    one, and at the pinned revision also every one of ``pinned_files``. ``setting`` names
    the option in which the user can choose another revision.
    """

    try:
        snapshot_download: Any = import_module("huggingface_hub").snapshot_download
        constants: Any = import_module("huggingface_hub.constants")
    except ImportError as exc:
        raise BackendNotInstalled(
            "huggingface_hub is not installed. It comes with the extra of this backend."
        ) from exc

    repo, chosen = split_revision(model)
    pinned = PINNED_REVISIONS.get(repo)
    revision = chosen or pinned or "main"

    needed = [*required, *pinned_files] if revision == pinned else [*required]

    def missing(path: Path, names: Sequence[str]) -> list[str]:
        # An interrupted download can leave a link without its file.
        return [name for name in names if not any(map(paths.exists, path.glob(name)))]

    try:
        cached = Path(
            snapshot_download(
                repo, revision=revision, allow_patterns=list(files), local_files_only=True
            )
        )
        if not missing(cached, needed):
            return cached
    except (OSError, ValueError):
        pass  # Not cached, or only in part.

    folder = Path(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
    ref = folder / "refs" / revision  # The library notes the commit of a branch here.
    _check_readable(folder, folder / "refs", folder / "snapshots", folder / "blobs", ref)
    wanted = folder / "snapshots" / (ref.read_text().strip() if paths.is_file(ref) else revision)
    _check_readable(*(wanted / name for name in {".", *(str(Path(n).parent) for n in needed)}))
    if chosen is None:
        # The wanted one may be there in part, after a download that did not finish.
        copies = list((folder / "snapshots").glob("*"))
        _check_readable(*copies)
        others = [path for path in copies if path != wanted and not missing(path, required)]
        if others:
            other = max(others, key=lambda path: path.stat().st_mtime).name
            raise ModelMissing(
                f"The local cache has another revision of {repo}, and nothing was downloaded.\n"
                f"  cached: {other}\n"
                f"  wanted: {revision}\n"
                f"Set {setting} to {repo}@{revision} to download the wanted revision, "
                f"or to {repo}@{other} to use the cached one."
            )

    state = "is not in the local cache"
    if wanted.is_dir():
        names = ", ".join(missing(wanted, needed))
        state = "is incomplete in the local cache" + (f" (missing: {names})" if names else "")
    host = display_url(constants.ENDPOINT)
    if constants.HF_HUB_OFFLINE:
        raise ModelMissing(
            f"{repo} at revision {revision} {state}, and HF_HUB_OFFLINE "
            f"prevents the download from {host}. Run once without it to complete the model."
        )
    message = f"{repo} {state}. Downloading revision {revision} from {host}."
    if on_event is not None:
        on_event(log_event(stage, message, model=repo, revision=revision, host=host))
    else:
        print(message, file=sys.stderr, flush=True)
    try:
        with _clean_log(token):
            path = Path(
                snapshot_download(
                    repo,
                    revision=revision,
                    allow_patterns=list(files),
                    # The pinned repositories are public or, like pyannote's, get a token
                    # explicitly.
                    token=token or (False if pinned else None),
                )
            )
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # HTTP errors are not all OSError; a panic in hf_xet is neither.
        reason = (
            f"Could not download {repo} at revision {revision} from {host}: "
            f"{type(exc).__name__}: {_without_secrets(str(exc), token)}"
        )
        if not pinned:
            reason += (
                "\nFor a private repository, log in to Hugging Face and set "
                "HF_HUB_DISABLE_IMPLICIT_TOKEN=0."
            )
        raise ModelMissing(reason) from exc
    if absent := missing(path, needed):
        raise ModelMissing(f"{repo} at revision {revision} has no {', '.join(absent)}.")
    return path


def _check_readable(*places: Path) -> None:
    """Stop where a part of the cache would seem to be missing, and be downloaded again."""

    for place in places:
        mode = os.R_OK | (os.X_OK if paths.is_dir(place) else 0)
        if paths.exists(place) and not os.access(place, mode):
            raise ModelMissing(
                f"No permission to read {place} in the model cache. Nothing was downloaded."
            )


@contextmanager
def _clean_log(token: str | None) -> Iterator[None]:
    """Keep signed URLs out of the lines that the library logs while it downloads."""

    def clean(record: logging.LogRecord) -> bool:
        with suppress(TypeError, ValueError):  # A malformed record, which logging reports.
            record.msg, record.args = _without_secrets(record.getMessage(), token), None
        return True

    # A filter sees only what is logged to its own logger, not to those below it.
    loggers = [
        logging.getLogger(name)
        for name in list(logging.Logger.manager.loggerDict)
        if name.split(".")[0] in {"huggingface_hub", "httpx", "httpx2", "httpcore", "httpcore2"}
    ]
    for logger in loggers:
        logger.addFilter(clean)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(clean)


def _without_secrets(text: str, token: str | None) -> str:
    """Remove tokens, and the path and query of URLs: a download URL can be signed."""

    if token:
        text = text.replace(token, "…")
    text = re.sub(r"https?://[^\s'\"<>)]+", lambda match: display_url(match[0]), text)
    text = re.sub(r"\?\S*=\S*", "?…", text)
    return re.sub(r"\bhf_\w+|(?<=Bearer )\S+", "…", text)
