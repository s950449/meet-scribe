"""CTranslate2 Whisper via faster-whisper. Optional extra: ``meetscribe[faster-whisper]``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from meetscribe import files
from meetscribe.asr.models import converted_repo, existing_path, join_notes
from meetscribe.errors import BackendNotInstalled
from meetscribe.events import log_event
from meetscribe.hub import fetch_snapshot, shadow_note, split_revision
from meetscribe.types import AsrCapabilities, ProgressEvent, TranscriptSegment, WordTimestamp

# Hugging Face ids that are not CTranslate2 checkpoints, mapped to community CT2 builds.
CT2_ALIASES = {
    "openai/whisper-large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "openai/whisper-large-v3": "Systran/faster-whisper-large-v3",
    "openai/whisper-large-v2": "Systran/faster-whisper-large-v2",
    "openai/whisper-medium": "Systran/faster-whisper-medium",
    "openai/whisper-small": "Systran/faster-whisper-small",
}

# faster-whisper's own short names. The full id is needed for the pinned revision.
BUILTIN_CT2_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "base": "Systran/faster-whisper-base",
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "small.en": "Systran/faster-whisper-small.en",
    "medium": "Systran/faster-whisper-medium",
    "medium.en": "Systran/faster-whisper-medium.en",
    "large-v1": "Systran/faster-whisper-large-v1",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
}

CT2_FILES = (
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
)

# Of the pinned repositories, only those with 128 mel bins have a preprocessor_config.json.
CT2_128_MEL_REPOS = {
    BUILTIN_CT2_REPOS[name] for name in ("large-v3", "large-v3-turbo", "distil-large-v3")
}

INITIAL_PROMPT = "以下是繁體中文與英文夾雜的會議，技術術語保留英文。"


def resolve_ct2_model(model: str, fallback_model: str) -> tuple[str, str | None]:
    """Pick a CTranslate2 id.

    MediaTek Breeze-ASR-25 is a Transformers checkpoint. faster-whisper cannot
    load it, so this backend substitutes the configured fallback and returns a
    warning the pipeline can show.
    """

    selected = model.strip()
    if not selected:
        selected = fallback_model.strip()
    local = existing_path(selected)
    if local is not None:
        return str(local), None
    note = shadow_note(selected)
    converted = converted_repo(selected, CT2_ALIASES)
    if converted is not None:
        return converted, note
    if (
        split_revision(selected)[0] in BUILTIN_CT2_REPOS
        or "faster-whisper" in selected
        or selected.startswith("Systran/")
    ):
        return selected, note

    fallback = fallback_model.strip() or "openai/whisper-large-v3-turbo"
    ct2_fallback = CT2_ALIASES.get(
        fallback,
        fallback if "faster-whisper" in fallback else "large-v3-turbo",
    )
    warning = (
        f"{selected} is not a CTranslate2 checkpoint. faster-whisper will load {ct2_fallback}. "
        "Use the mlx-whisper backend on Apple Silicon for MediaTek-Research/Breeze-ASR-25."
    )
    return ct2_fallback, join_notes(warning, note)


class FasterWhisperAsr:
    """CPU Whisper. Word timestamps come from faster-whisper's alignment pass."""

    name = "faster-whisper"

    def __init__(
        self,
        *,
        model: str,
        fallback_model: str,
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "zh",
    ) -> None:
        self.requested_model = model
        self.model_id, self.model_warning = resolve_ct2_model(model, fallback_model)
        self.device = "cpu" if device in {"", "auto"} else device
        self.compute_type = compute_type
        self.language = language
        self._model: Any = None

    def capabilities(self) -> AsrCapabilities:
        return AsrCapabilities(
            streaming=False,
            word_timestamps=True,
            device=self.device,
        )

    def transcribe(
        self,
        audio: Path,
        *,
        track_id: str,
        language: str | None = None,
        on_event: Callable[[ProgressEvent], None] | None = None,
    ) -> list[TranscriptSegment]:
        if self.model_warning and on_event is not None:
            # Not a warning by status, on purpose: the default model, Breeze, always causes it, and
            # the MCP server would report it for every job.
            on_event(log_event("asr", self.model_warning, model=self.model_id))
        if self._model is None:  # Kept: --live calls this for every chunk.
            self._model = _load_model(self.model_id, self.device, self.compute_type, on_event)
        chosen = language if language is not None else _blank_to_none(self.language)
        segments_iter, info = self._model.transcribe(
            str(audio),
            language=chosen,
            word_timestamps=True,
            vad_filter=False,
            initial_prompt=INITIAL_PROMPT,
        )
        detected = getattr(info, "language", None)
        results: list[TranscriptSegment] = []
        for segment in segments_iter:
            words = tuple(
                WordTimestamp(text=word.word, start=float(word.start), end=float(word.end))
                for word in (getattr(segment, "words", None) or [])
            )
            text = (segment.text or "").strip()
            if not text:
                continue
            results.append(
                TranscriptSegment(
                    text=text,
                    start=float(segment.start),
                    end=float(segment.end),
                    track_id=track_id,
                    words=words,
                    language=detected,
                )
            )
        return results


def _blank_to_none(language: str) -> str | None:
    if language.strip().lower() in {"", "auto", "detect"}:
        return None
    return language


def full_model_id(model_id: str) -> str:
    """Replace a short name such as ``small`` and keep the revision."""

    name, revision = split_revision(model_id)
    repo = BUILTIN_CT2_REPOS.get(name, name)
    return repo if revision is None else f"{repo}@{revision}"


def _load_model(
    model_id: str,
    device: str,
    compute_type: str,
    on_event: Callable[[ProgressEvent], None] | None = None,
) -> Any:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise BackendNotInstalled(
            "faster-whisper is not installed. Install it with: uv sync --extra faster-whisper"
        ) from exc
    path = existing_path(model_id)
    if path is None:
        full_id = full_model_id(model_id)
        pinned_files = ["tokenizer.json", "vocabulary.*"]
        if split_revision(full_id)[0] in CT2_128_MEL_REPOS:
            pinned_files.append("preprocessor_config.json")
        path = fetch_snapshot(
            full_id,
            CT2_FILES,
            required=("config.json", "model.bin"),
            pinned_files=pinned_files,
            stage="asr",
            setting="[asr].model",
            on_event=on_event,
        )
    if not files.is_file(path / "tokenizer.json") and on_event is not None:
        on_event(
            log_event(
                "asr",
                f"{path} has no tokenizer.json. faster-whisper takes the one of "
                "openai/whisper-tiny and may contact huggingface.co for it.",
            )
        )
    return WhisperModel(str(path), device=device, compute_type=compute_type)
