"""Capture, recognize, diarize, polish, summarize, and write a meeting note.

A Qt, GTK, or Electron shell should call these functions and pass its own
``EventSink``. The CLI is one sink that can print JSONL.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from meetscribe.asr.base import AsrBackend
from meetscribe.audio.base import normalize_tracks
from meetscribe.audio.control import RecordingControl
from meetscribe.audio.file_input import FileInput
from meetscribe.audio.take import MANIFEST, ensure_unused, listed_tracks, new_recording_dir
from meetscribe.checkpoint import Checkpoint, atomic_text, file_fingerprint, fingerprint
from meetscribe.config import AppConfig, language_hint
from meetscribe.diarization.base import DiarizationBackend
from meetscribe.document import document_to_dict, load_document
from meetscribe.errors import AudioError
from meetscribe.events import log_event, stage_event
from meetscribe.fidelity import change_reasons
from meetscribe.hardware import HardwareInfo, detect_hardware, recommended_diarization
from meetscribe.llm.factory import build_polisher, build_summarizer
from meetscribe.llm.polisher import IdentityPolisher
from meetscribe.llm.summarizer import ExtractiveSummarizer
from meetscribe.merge import assign_speakers
from meetscribe.net import display_url
from meetscribe.registry import Registry, build_registry
from meetscribe.render.markdown import render_markdown
from meetscribe.types import (
    AttributedUtterance,
    AudioTrack,
    EventSink,
    MeetingDocument,
    MeetingSummary,
    ProgressEvent,
    SpeakerTurn,
    TranscriptSegment,
)

if TYPE_CHECKING:
    from meetscribe.audio.live import LiveWorker

PENDING_SUMMARY = "（尚未摘要。執行 meetscribe summarize 以產生摘要。）"
# Raise this when polishing accepts or stores replies differently, so that --resume polishes
# and summarizes again instead of reusing the older result.
POLISH_VERSION = 3
AGENT_PENDING_SUMMARY = "（等待外部 agent 潤飾與摘要。）"
NO_SUMMARY = "（未產生摘要。）"


def _pending_overview(polish_mode: str) -> str:
    return {"agent": AGENT_PENDING_SUMMARY, "none": NO_SUMMARY}.get(polish_mode, PENDING_SUMMARY)


class _Polisher(Protocol):
    def polish(
        self,
        utterances: Sequence[AttributedUtterance],
        *,
        on_event: Callable[[ProgressEvent], None] | None = None,
    ) -> tuple[AttributedUtterance, ...]:
        """Rewrite utterances."""


class _Summarizer(Protocol):
    def summarize(
        self,
        utterances: Sequence[AttributedUtterance],
        *,
        title: str,
        speaker_map: dict[str, str] | None = None,
        on_event: Callable[[ProgressEvent], None] | None = None,
    ) -> MeetingSummary:
        """Write a meeting summary."""


@dataclass(frozen=True, slots=True)
class MeetingResult:
    document: MeetingDocument
    markdown_path: Path
    json_path: Path


def record_audio(
    config: AppConfig,
    output_dir: Path | None = None,
    *,
    duration_s: float | None = None,
    live: bool = False,
    sink: EventSink | None = None,
    registry: Registry | None = None,
    hardware: HardwareInfo | None = None,
    control: RecordingControl | None = None,
) -> Path:
    """Record mic and system audio onto one host-clock timeline.

    Returns the directory of the take: ``output_dir``, which must not hold an
    earlier one, or a new timestamped directory under ``recording/``. A GUI can
    run this in a worker thread and pause or stop it through ``control``.
    """

    events = sink or _Null()
    reg = registry or build_registry()
    hw = hardware or detect_hardware()
    name = reg.resolve_capture(config.capture.backend, hw)
    if name == "file":
        raise AudioError(
            "The file backend loads existing audio. "
            "Use `meetscribe transcribe <file>` or select macos, windows, or linux."
        )
    capture = reg.create("capture", name, config)
    created = output_dir is None
    if output_dir is None:
        output_dir = new_recording_dir(Path("recording"))
    ensure_unused(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    worker: LiveWorker | None = None
    live_wait = 30.0
    try:
        events.emit(
            stage_event(
                "capture",
                "start",
                message=f"Recording with {name} to {output_dir}. Ctrl+C stops.",
                backend=name,
                output_dir=str(output_dir),
                duration_s=duration_s,
            )
        )
        if live:
            from meetscribe.audio.live import LiveWorker, make_live_callback

            asr_name = reg.resolve_asr(config.asr.backend, hw)
            asr = reg.create("asr", asr_name, config)
            sample_rate = int(getattr(capture, "sample_rate", config.capture.sample_rate))
            worker = LiveWorker(
                make_live_callback(asr, language_hint(config.asr.language), events, sample_rate),
                events,
            )
            events.emit(
                log_event(
                    "live",
                    f"Live transcription with {asr_name} every {config.capture.chunk_seconds:g}s",
                )
            )
        # A registered backend written before ``control`` existed still works without it.
        extra = {} if control is None else {"control": control}
        result = capture.record(  # type: ignore[attr-defined]
            output_dir,
            duration_s=duration_s,
            on_event=events.emit,
            on_chunk=worker,
            **extra,
        )
        if not result.tracks:
            raise AudioError(
                f"Nothing was recorded: no audio arrived for {output_dir}. "
                "Check the devices with `meetscribe devices` and record again."
            )
    except BaseException as exc:
        if isinstance(exc, SystemExit):  # SIGTERM or SIGHUP: there may be little time left.
            live_wait = 2.0
        if created:
            with suppress(OSError):  # Only an empty directory can be removed this way.
                output_dir.rmdir()
        raise
    finally:
        if worker is not None:
            worker.close(live_wait)
    events.emit(stage_event("capture", "done", message=f"Saved audio to {output_dir}"))
    return output_dir


def run_meeting(
    config: AppConfig,
    *,
    mic: Path | None = None,
    system: Path | None = None,
    output: Path | None = None,
    title: str | None = None,
    sink: EventSink | None = None,
    registry: Registry | None = None,
    hardware: HardwareInfo | None = None,
    asr: AsrBackend | None = None,
    diarizer: DiarizationBackend | None = None,
    polisher: _Polisher | None = None,
    summarizer: _Summarizer | None = None,
    do_polish: bool = True,
    do_summary: bool = True,
    keep_audio: bool = False,
    work_dir: Path | None = None,
    resume: bool = False,
    environ: Mapping[str, str] | None = None,
) -> MeetingResult:
    """Run the file pipeline from audio through Markdown."""

    if mic is None:
        raise AudioError("Pass a microphone recording, or a session directory with mic.wav")
    events = sink or _Null()
    reg = registry or build_registry()
    hw = hardware or detect_hardware()
    scratch = (work_dir or default_work_dir(config, mic, output)).expanduser()
    checkpoint = Checkpoint(scratch, resume=resume)
    normalized_files: list[Path] = []
    try:
        events.emit(log_event("checkpoint", f"Checkpoints: {scratch}", work_dir=str(scratch)))
        captured = FileInput(mic=mic, system=system).record(scratch / "raw")
        events.emit(
            stage_event(
                "capture",
                "done",
                message=f"Loaded {len(captured.tracks)} track(s)",
                tracks=len(captured.tracks),
            )
        )
        source_paths = {track.path.resolve() for track in captured.tracks}
        # A new directory each time: anything already in the work directory may be the user's.
        audio_dir = Path(tempfile.mkdtemp(prefix=".normalized-", dir=scratch))
        normalized_files = [audio_dir / f"{track.track_id}.wav" for track in captured.tracks]
        normalized = normalize_tracks(captured, audio_dir, on_event=events.emit)
        inputs = [(track.track_id, file_fingerprint(track.path)) for track in captured.tracks]
        asr_config = asdict(config.asr)
        asr_config["resolved_backend"] = getattr(asr, "name", None) or reg.resolve_asr(
            config.asr.backend, hw
        )
        segments: list[TranscriptSegment] = []
        for track, source in zip(normalized.tracks, inputs, strict=True):
            key = fingerprint((source, asr_config))
            segments.extend(
                checkpoint.stage(
                    "asr:" + track.track_id,
                    key,
                    partial(_transcribe, config, [track], events, reg, hw, asr),
                )
            )
        diar_key = fingerprint(
            (inputs, config.diarization.backend, getattr(diarizer, "name", None))
        )
        turns = checkpoint.stage(
            "diarize", diar_key, lambda: _diarize(config, normalized.tracks, events, reg, diarizer)
        )
        events.emit(stage_event("merge", "start", message="Assigning speakers"))
        utterances = assign_speakers(segments, turns)
        events.emit(
            stage_event(
                "merge",
                "done",
                message=f"Assigned speakers to {len(utterances)} utterance(s)",
                utterances=len(utterances),
            )
        )
        meeting_title = title or _title_from_path(mic)
        document = MeetingDocument(
            title=meeting_title,
            started_at=captured.started_at,
            summary=MeetingSummary(overview=_pending_overview(config.llm.polish_mode)),
            utterances=tuple(utterances),
            speaker_map=dict(config.speaker_map),
        )
        destination = _resolve_output(config, output, document)
        output_paths = {destination.resolve(), destination.with_suffix(".json").resolve()}
        if source_paths & output_paths or any(
            target.exists() and source.samefile(target)
            for source in source_paths
            for target in output_paths
        ):
            raise AudioError("Output would overwrite source audio. Choose another --output.")
        _protect_manifest(destination, mic)
        if config.llm.polish_mode in {"agent", "none"}:
            result = _write(document, destination, events)
            if config.llm.polish_mode == "agent":
                from meetscribe.agent import agent_payload

                handoff = result.json_path.with_suffix(".agent.json")
                atomic_text(
                    handoff,
                    json.dumps(agent_payload(result.json_path), ensure_ascii=False, indent=2)
                    + "\n",
                )
                events.emit(log_event("agent", f"Agent handoff: {handoff}", handoff=str(handoff)))
            if keep_audio:
                _keep_audio(normalized.tracks, scratch, result.markdown_path)
            return result
        _write(document, destination, events)
        llm_config = asdict(config.llm)
        llm_config.pop("api_key_env", None)
        polish_key = fingerprint(
            (
                POLISH_VERSION,
                inputs,
                asr_config,
                diar_key,
                utterances,
                llm_config,
                do_polish,
                getattr(polisher, "name", None),
            )
        )
        polished = checkpoint.stage(
            "polish",
            polish_key,
            lambda: _polish(config, utterances, events, polisher, do_polish, environ),
        )
        document.utterances = tuple(polished)
        _write(document, destination, events)
        summary_key = fingerprint(
            (
                polish_key,
                polished,
                llm_config,
                do_summary,
                meeting_title,
                config.speaker_map,
                getattr(summarizer, "name", None),
            )
        )
        document.summary = checkpoint.stage(
            "summary",
            summary_key,
            lambda: _summarize(
                config, polished, events, summarizer, do_summary, meeting_title, environ
            ),
        )
        result = _write(document, destination, events)
        if keep_audio:
            _keep_audio(normalized.tracks, scratch, result.markdown_path)
        return result
    except BaseException:
        events.emit(
            log_event(
                "checkpoint",
                f'Processing interrupted. Resume with source "{mic}" and '
                f'--resume --work-dir "{scratch}", using the same options.',
                source=str(mic),
                work_dir=str(scratch),
            )
        )
        raise
    finally:
        _remove_normalized(normalized_files)
        checkpoint.close()


def default_work_dir(config: AppConfig, source: Path, output: Path | None) -> Path:
    """Choose a stable recovery directory without depending on file contents."""
    if output is not None:
        target = Path(output).expanduser()
        if not target.suffix:
            target = target.with_suffix(".md")
        return target.with_name(target.name + ".work")
    key = fingerprint(str(source.expanduser().resolve()))[:12]
    return config.output_dir.expanduser() / ".meetscribe-work" / f"{source.stem}-{key}"


def summarize_file(
    config: AppConfig,
    json_path: Path,
    *,
    output: Path | None = None,
    sink: EventSink | None = None,
    summarizer: object | None = None,
    environ: Mapping[str, str] | None = None,
) -> MeetingResult:
    """Fill in the summary for a transcript JSON sidecar and rewrite Markdown."""

    from meetscribe.agent import REVISION_NOTICE, with_notice

    events = sink or _Null()
    destination = output or json_path.with_suffix(".md")
    _protect_manifest(destination)
    document = load_document(json_path)
    speaker_map = dict(document.speaker_map)
    speaker_map.update(config.speaker_map)
    document.speaker_map = speaker_map
    events.emit(stage_event("summarize", "start", message="Summarizing transcript"))
    chosen = summarizer or build_summarizer(config, environ)
    if isinstance(chosen, ExtractiveSummarizer):
        events.emit(
            log_event(
                "summarize",
                "Writing an extractive summary without calling the LLM endpoint "
                f"at {display_url(config.llm.base_url)}.",
            )
        )
    agent_revision = document.summary.overview.startswith(REVISION_NOTICE)
    document.summary = chosen.summarize(  # type: ignore[attr-defined]
        document.utterances,
        title=document.title,
        speaker_map=document.speaker_map,
        on_event=events.emit,
    )
    if agent_revision:
        document.summary = with_notice(document.summary)
    events.emit(stage_event("summarize", "done", message="Summary ready"))
    return _write(document, destination, events)


def _transcribe(
    config: AppConfig,
    tracks: Sequence[AudioTrack],
    events: EventSink,
    registry: Registry,
    hardware: HardwareInfo,
    asr: AsrBackend | None,
) -> list[TranscriptSegment]:
    if asr is None:
        name = registry.resolve_asr(config.asr.backend, hardware)
        asr = _checked(registry.create("asr", name, config), "transcribe")
        events.emit(log_event("asr", f"ASR backend: {name}", backend=name, model=config.asr.model))
    else:
        events.emit(log_event("asr", f"ASR backend: {getattr(asr, 'name', 'custom')}"))
    language = language_hint(config.asr.language)
    segments: list[TranscriptSegment] = []
    for track in tracks:
        events.emit(
            stage_event(
                "asr",
                "start",
                track_id=track.track_id,
                message=f"Transcribing {track.track_id}",
            )
        )
        track_segments = asr.transcribe(
            track.path,
            track_id=track.track_id,
            language=language,
            on_event=events.emit,
        )
        segments.extend(track_segments)
        events.emit(
            stage_event(
                "asr",
                "done",
                track_id=track.track_id,
                message=f"{track.track_id}: {len(track_segments)} segment(s)",
                segments=len(track_segments),
            )
        )
    return segments


def _diarize(
    config: AppConfig,
    tracks: Sequence[AudioTrack],
    events: EventSink,
    registry: Registry,
    diarizer: DiarizationBackend | None,
) -> list[SpeakerTurn]:
    if diarizer is None:
        name = config.diarization.backend
        if name == "auto":
            name = recommended_diarization(len(tracks))
        diarizer = _checked(registry.create("diarization", name, config), "diarize")
    else:
        name = getattr(diarizer, "name", "custom")
    events.emit(stage_event("diarize", "start", message=f"Diarizing with {name}", backend=name))
    turns = diarizer.diarize(list(tracks), on_event=events.emit)
    events.emit(
        stage_event(
            "diarize",
            "done",
            message=f"{len(turns)} speaker turn(s)",
            turns=len(turns),
        )
    )
    return turns


def _polish(
    config: AppConfig,
    utterances: Sequence[AttributedUtterance],
    events: EventSink,
    polisher: _Polisher | None,
    do_polish: bool,
    environ: Mapping[str, str] | None,
) -> tuple[AttributedUtterance, ...]:
    chosen: _Polisher
    if not do_polish:
        chosen = IdentityPolisher(reason="Polishing skipped")
    else:
        chosen = polisher if polisher is not None else build_polisher(config, environ)
    if isinstance(chosen, IdentityPolisher):
        events.emit(stage_event("polish", "skip", message=chosen.reason))
    else:
        events.emit(
            stage_event(
                "polish",
                "start",
                message=(
                    f"Polishing with {_active_model(chosen, config)} "
                    f"at {display_url(config.llm.base_url)}"
                ),
            )
        )
    polished = tuple(chosen.polish(utterances, on_event=events.emit))
    if not isinstance(chosen, IdentityPolisher):
        events.emit(_polish_outcome(polished))
    return polished


def _polish_outcome(polished: Sequence[AttributedUtterance]) -> ProgressEvent:
    total = len(polished)
    raw = sum(item.polished_text is None for item in polished)
    flagged = sum(
        item.polished_text is not None and bool(change_reasons(item.text, item.polished_text))
        for item in polished
    )
    status, message = "done", "Transcript polished" if polished else "No utterances to polish"
    if raw and raw == total:
        status = "skip"
        message = (
            f"Nothing was polished: the LLM gave no usable text for {total} utterance(s). "
            "The note keeps the raw transcript"
        )
    elif raw:
        message = f"Polished {total - raw} of {total} utterances; {raw} kept as raw text"
    if flagged:
        message += f"; {flagged} marked in the note because they differ a lot from the raw text"
    return stage_event(
        "polish", status, message=message, utterances=total, unpolished=raw, flagged=flagged
    )


def _summarize(
    config: AppConfig,
    utterances: Sequence[AttributedUtterance],
    events: EventSink,
    summarizer: _Summarizer | None,
    do_summary: bool,
    title: str,
    environ: Mapping[str, str] | None,
) -> MeetingSummary:
    if not do_summary:
        events.emit(stage_event("summarize", "skip", message="Summary skipped"))
        return MeetingSummary(overview=PENDING_SUMMARY)
    chosen = summarizer or build_summarizer(config, environ)
    if isinstance(chosen, ExtractiveSummarizer):
        events.emit(
            log_event(
                "summarize",
                "Writing an extractive summary without calling the LLM endpoint.",
            )
        )
    else:
        events.emit(
            stage_event(
                "summarize",
                "start",
                message=(
                    f"Summarizing with {_active_model(chosen, config)} "
                    f"at {display_url(config.llm.base_url)}"
                ),
            )
        )
    summary = chosen.summarize(
        utterances,
        title=title,
        speaker_map=dict(config.speaker_map),
        on_event=events.emit,
    )
    events.emit(stage_event("summarize", "done", message="Summary ready"))
    return summary


def _checked(value: object, method: str) -> Any:
    if not callable(getattr(value, method, None)):
        raise TypeError(f"Backend is missing {method}()")
    return value


def _active_model(chosen: object, config: AppConfig) -> str:
    client = getattr(chosen, "client", None)
    model = getattr(client, "model", None)
    if isinstance(model, str) and model:
        return model
    return config.llm.model


def _write(document: MeetingDocument, markdown_path: Path, events: EventSink) -> MeetingResult:
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(markdown_path, render_markdown(document))
    json_path = markdown_path.with_suffix(".json")
    atomic_text(
        json_path, json.dumps(document_to_dict(document), ensure_ascii=False, indent=2) + "\n"
    )
    events.emit(
        stage_event(
            "write",
            "done",
            message=f"Wrote {markdown_path}",
            markdown=str(markdown_path),
            json=str(json_path),
        )
    )
    return MeetingResult(document=document, markdown_path=markdown_path, json_path=json_path)


def _protect_manifest(markdown_path: Path, source: Path | None = None) -> None:
    """Refuse a note that would replace the ``session.json`` of a take.

    A source directory is protected even without one: a note's sidecar under
    that name would make the directory impossible to load.
    """
    outputs = (markdown_path, markdown_path.with_suffix(".json"))
    if not any(path.name.lower() == MANIFEST for path in outputs):
        return
    directory = markdown_path.parent
    is_take = source is not None and source.is_dir() and directory.resolve() == source.resolve()
    if not is_take:
        with suppress(AudioError):  # Any other session.json, such as an earlier note's sidecar.
            is_take = listed_tracks(directory) is not None
    if is_take:
        raise AudioError(
            f"Output would overwrite {directory / MANIFEST} of a recording. "
            "Choose another --output."
        )


def _remove_normalized(files: Sequence[Path]) -> None:
    """Remove the copies this run wrote, and their directory unless it holds anything else."""
    for path in files:
        with suppress(OSError):
            path.unlink()
    if files:
        with suppress(OSError):
            files[0].parent.rmdir()


def _keep_audio(tracks: Sequence[AudioTrack], work_dir: Path, markdown_path: Path) -> None:
    dest = markdown_path.with_name(markdown_path.stem + ".audio")
    resolved_dest, scratch = dest.resolve(), work_dir.resolve()
    if dest.exists():
        raise AudioError(f"Audio output already exists: {dest}. Choose another --output.")
    if resolved_dest.is_relative_to(scratch) or scratch.is_relative_to(resolved_dest):
        raise AudioError("Audio output overlaps the work directory. Choose another --output.")
    dest.mkdir()
    for track in tracks:
        shutil.copy2(track.path, dest)


def _resolve_output(config: AppConfig, output: Path | None, document: MeetingDocument) -> Path:
    if output is not None:
        path = Path(output).expanduser()
        if path.suffix == "":
            return path.with_suffix(".md")
        return path
    stamp = document.started_at.strftime("%Y%m%d-%H%M%S")
    return config.output_dir.expanduser() / f"{stamp}-{_slug(document.title)}.md"


def _title_from_path(path: Path) -> str:
    if path.is_dir():
        return path.name or "會議"
    return path.stem or "會議"


def _slug(title: str) -> str:
    slug = re.sub(r"[^\w\-]+", "-", title, flags=re.UNICODE).strip("-_")
    return slug[:80] or "meeting"


class _Null:
    def emit(self, event: ProgressEvent) -> None:
        del event


# Re-export for callers that catch the base error from a pipeline run.
__all__ = ["MeetingResult", "record_audio", "run_meeting", "summarize_file"]
