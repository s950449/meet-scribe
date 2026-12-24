"""pyannote speaker-diarization-community-1.

Remote participants share the system track, so that file is diarized and the
microphone track stays a single local speaker named ``Me``. A lone mixed file
is diarized as a whole. Overlapping turns are marked.

pyannote checkpoints are Python pickles, so loading one can run its code. The
default model is pinned to one commit. ``MEETSCRIBE_DIARIZATION_MODEL`` selects
another model or revision; use only models that you trust.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from meetscribe import files
from meetscribe.diarization.simple import MIC_SPEAKER
from meetscribe.errors import BackendNotInstalled, MeetscribeError
from meetscribe.events import log_event
from meetscribe.hub import fetch_snapshot, local_path, split_revision
from meetscribe.types import AudioTrack, DiarizationCapabilities, ProgressEvent, SpeakerTurn

DEFAULT_MODEL = "pyannote/speaker-diarization-community-1"
MODEL_ENV = "MEETSCRIBE_DIARIZATION_MODEL"
MODEL_FILES = (
    "config.yaml",
    "embedding/pytorch_model.bin",
    "plda/plda.npz",
    "plda/xvec_transform.npz",
    "segmentation/pytorch_model.bin",
)


class PyannoteDiarizer:
    name = "pyannote"

    def __init__(
        self,
        *,
        hf_token: str | None = None,
        model: str | None = None,
        pipeline_loader: Callable[[], object] | None = None,
    ) -> None:
        self.hf_token = hf_token
        model = model or os.environ.get(MODEL_ENV, "").strip() or DEFAULT_MODEL
        self._local = local_path(model)
        if self._local is not None:
            self.model = str(self._local)
        else:
            self.model = model if "/" in model else f"pyannote/{model}"
        self._pipeline_loader = pipeline_loader

    def capabilities(self) -> DiarizationCapabilities:
        return DiarizationCapabilities(
            streaming=False,
            overlap=True,
            device="cpu",
            requires_token=True,
        )

    def diarize(
        self,
        tracks: list[AudioTrack],
        *,
        on_event: Callable[[ProgressEvent], None] | None = None,
    ) -> list[SpeakerTurn]:
        if not tracks:
            return []
        if not self.hf_token and self._pipeline_loader is None and self._local is None:
            raise BackendNotInstalled(
                "pyannote diarization needs a Hugging Face token. Set HF_TOKEN. "
                "Accept the model conditions for pyannote/speaker-diarization-community-1. "
                "The token is read from the environment and is not stored in config.toml."
            )
        pipeline = self._load_pipeline(on_event)
        mic_tracks = [track for track in tracks if track.track_id == "mic"]
        other_tracks = [track for track in tracks if track.track_id != "mic"]
        turns: list[SpeakerTurn] = []
        if other_tracks:
            for track in mic_tracks:
                turns.append(
                    SpeakerTurn(
                        speaker_id=MIC_SPEAKER,
                        start=0.0,
                        end=track.duration_s,
                        track_id=track.track_id,
                    )
                )
            targets = other_tracks
        else:
            targets = tracks
        for track in targets:
            if on_event is not None:
                on_event(log_event("diarize", f"pyannote on {track.track_id}", model=self.model))
            output = pipeline(str(track.path))
            turns.extend(_turns_from_output(output, track.track_id))
        return _mark_overlaps(turns)

    def _load_pipeline(self, on_event: Callable[[ProgressEvent], None] | None = None) -> Any:
        if self._pipeline_loader is not None:
            return self._pipeline_loader()
        try:
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise BackendNotInstalled(
                "pyannote.audio is not installed. uv sync --extra diarization"
            ) from exc
        repo, revision = split_revision(self.model)
        if self._local is not None:
            if not self._local.exists():
                raise MeetscribeError(f"Model path not found: {self._local}")
            pipeline = Pipeline.from_pretrained(str(self._local))
        elif repo == DEFAULT_MODEL:
            snapshot = fetch_snapshot(
                self.model,
                MODEL_FILES,
                required=MODEL_FILES,
                stage="diarize",
                setting=MODEL_ENV,
                token=self.hf_token,
                on_event=on_event,
            )
            pipeline = Pipeline.from_pretrained(str(snapshot / "config.yaml"))
        else:
            try:
                shadowed = files.exists(Path(repo))
            except MeetscribeError as exc:
                raise MeetscribeError(
                    f"{exc}. pyannote would load a directory of that name instead of the model. "
                    f"Correct {MODEL_ENV}, or run from another directory."
                ) from exc
            if shadowed:
                raise MeetscribeError(
                    f"{repo} also exists in the current directory, and pyannote would load that. "
                    f"Set {MODEL_ENV} to ./{repo} to use it, or run from another directory."
                )
            if on_event is not None:
                on_event(
                    log_event(
                        "diarize",
                        f"Loading {self.model}. pyannote may contact huggingface.co for it "
                        "and for the models that it names.",
                    )
                )
            try:
                pipeline = Pipeline.from_pretrained(repo, revision=revision, token=self.hf_token)
            except TypeError:  # pyannote.audio 3
                pipeline = Pipeline.from_pretrained(self.model, use_auth_token=self.hf_token)
        if pipeline is None:
            raise MeetscribeError(
                f"Could not load {self.model}. "
                "Accept the Hugging Face conditions and check HF_TOKEN."
            )
        return pipeline


def _turns_from_output(output: object, track_id: str) -> list[SpeakerTurn]:
    annotation = getattr(output, "speaker_diarization", output)
    turns: list[SpeakerTurn] = []
    for speech_turn, speaker in _iter_annotation(annotation):
        start = float(getattr(speech_turn, "start", 0.0))
        end = float(getattr(speech_turn, "end", start))
        turns.append(
            SpeakerTurn(
                speaker_id=str(speaker),
                start=start,
                end=end,
                track_id=track_id,
            )
        )
    return turns


def _iter_annotation(annotation: Any) -> Iterable[tuple[Any, str]]:
    itertracks = getattr(annotation, "itertracks", None)
    if callable(itertracks):
        for turn, _track, speaker in itertracks(yield_label=True):
            yield turn, str(speaker)
        return
    if not isinstance(annotation, Iterable):
        return
    for item in annotation:
        if isinstance(item, tuple) and len(item) == 3:
            turn, _track, speaker = item
            yield turn, str(speaker)
        elif isinstance(item, tuple) and len(item) == 2:
            turn, speaker = item
            yield turn, str(speaker)


def _mark_overlaps(turns: list[SpeakerTurn]) -> list[SpeakerTurn]:
    marked: list[SpeakerTurn] = []
    for turn in turns:
        overlaps = False
        for other in turns:
            if (
                other is turn
                or other.track_id != turn.track_id
                or other.speaker_id == turn.speaker_id
            ):
                continue
            if _overlap(turn.start, turn.end, other.start, other.end) > 0:
                overlaps = True
                break
        marked.append(replace(turn, overlap=turn.overlap or overlaps))
    return marked


def _overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))
