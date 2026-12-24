"""Capture, recognize, diarize, polish, summarize, and write a meeting note.

A Qt, GTK, or Electron shell should call these functions and pass its own
``EventSink``. The CLI is one sink that can print JSONL.
"""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import partial
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any, Protocol

from meetscribe import files
from meetscribe.asr.base import AsrBackend
from meetscribe.audio.base import normalize_tracks
from meetscribe.audio.control import RecordingControl
from meetscribe.audio.file_input import FileInput
from meetscribe.audio.take import MANIFEST, ensure_unused, listed_tracks, new_recording_dir
from meetscribe.checkpoint import (
    Checkpoint,
    atomic_text,
    file_fingerprint,
    fingerprint,
    make_private_dir,
)
from meetscribe.config import AppConfig, language_hint
from meetscribe.diarization.base import DiarizationBackend
from meetscribe.diarization.pyannote import DEFAULT_MODEL, PyannoteDiarizer
from meetscribe.document import document_to_dict, is_sidecar, load_document
from meetscribe.errors import AudioError, MeetscribeError
from meetscribe.events import OncePerRun, log_event, stage_event
from meetscribe.fidelity import change_reasons
from meetscribe.hardware import HardwareInfo, detect_hardware, recommended_diarization
from meetscribe.hub import model_version
from meetscribe.llm.factory import build_polisher, build_summarizer
from meetscribe.llm.polisher import IdentityPolisher
from meetscribe.llm.summarizer import ExtractiveSummarizer
from meetscribe.merge import assign_speakers
from meetscribe.net import display_url
from meetscribe.programs import expand_home
from meetscribe.registry import Registry, asr_model_dir, build_registry
from meetscribe.render.markdown import render_markdown
from meetscribe.text import is_model_name, load_json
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

MARKDOWN_SUFFIXES = (".md", ".markdown")
# The meeting's time and the heading of a speaker turn, as in render/templates/meeting.md.j2.
_NOTE_LINE = re.compile(
    r"[-*+] \*\*時間\*\*：\d{4}-\d\d-\d\d \d\d:\d\d|### .*（\d+:\d\d:\d\d–\d+:\d\d:\d\d）"
)
# These load a converted copy from the model directory.
FILE_BACKENDS = ("openvino", "vulkan", "whisper.cpp")
# For these the checkpoint records which model they really loaded.
KNOWN_MODELS = ("faster-whisper", "mlx-whisper", *FILE_BACKENDS)
NAME_BYTES = 255  # The usual limit for one file name.
# Leaves room for the time in front and for endings such as .agent-<digest>.json.
SLUG_BYTES = 180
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

    events = OncePerRun(sink or _Null())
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
    try:
        make_private_dir(output_dir)
    except OSError as exc:
        raise AudioError(f"Cannot create the recording directory {output_dir}: {exc}") from exc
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
    events = OncePerRun(sink or _Null())
    reg = registry or build_registry()
    hw = hardware or detect_hardware()
    scratch = expand_home(work_dir or default_work_dir(config, mic, output), "--work-dir")
    captured = FileInput(mic=mic, system=system).record(scratch / "raw")
    if resume and work_dir is None and output is not None:
        earlier = _earlier_work_dir(output)
        if earlier is not None and not files.is_file(scratch / "checkpoint.json"):
            inputs = _inputs(captured.tracks)
            asr_config = _asr_config(config, asr, reg, hw)
            if _belongs_to(earlier, inputs, asr_config, _diar_key(config, inputs, diarizer)):
                scratch = earlier
    sources = {track.path.resolve() for track in captured.tracks}
    meeting_title = title or _title_from_path(mic)
    destination = _resolve_output(config, output, meeting_title, captured.started_at)
    agent = config.llm.polish_mode == "agent"
    # Before the work directory is touched and before hours of recognition.
    _check_destination(destination, mic, sources, agent=agent)
    checkpoint = Checkpoint(scratch, resume=resume)
    normalized_files: list[Path] = []
    try:
        events.emit(log_event("checkpoint", f"Checkpoints: {scratch}", work_dir=str(scratch)))
        events.emit(
            stage_event(
                "capture",
                "done",
                message=f"Loaded {len(captured.tracks)} track(s)",
                tracks=len(captured.tracks),
            )
        )
        if keep_audio:
            _audio_destination(scratch, destination)
        # A new directory each time: anything already in the work directory may be the user's.
        audio_dir = Path(tempfile.mkdtemp(prefix=".normalized-", dir=scratch))
        normalized_files = [audio_dir / f"{track.track_id}.wav" for track in captured.tracks]
        normalized = normalize_tracks(captured, audio_dir, on_event=events.emit)
        used = {track.track_id for track in normalized.tracks}  # Without empty tracks.
        inputs = _inputs([track for track in captured.tracks if track.track_id in used])
        asr_config = _asr_config(config, asr, reg, hw)
        backend = asr_config["resolved_backend"]
        asr_model, model_note = (None, None) if asr else _asr_model(config, backend)
        used_models: dict[str, str | None] = {}
        segments: list[TranscriptSegment] = []
        for track, source in zip(normalized.tracks, inputs, strict=True):
            name, key = "asr:" + track.track_id, _asr_key(source, asr_config)
            saved_model = checkpoint.model(name, key)
            reused = _reusable_model(saved_model, asr_model, model_note, backend)
            if reused and asr_model and model_note and Path(reused).name == Path(asr_model).name:
                events.emit(model_note)  # The backend does not run for a saved transcript.
            elif saved_model and not asr_model and backend in FILE_BACKENDS and asr is None:
                _warn_of_substitute(config, saved_model, events)
            segments.extend(
                checkpoint.stage(
                    name,
                    key,
                    partial(_transcribe, config, [track], events, reg, hw, asr),
                    model=reused or asr_model,
                )
            )
            if asr is None:
                known = checkpoint.model(name, key) if backend in KNOWN_MODELS else config.asr.model
                used_models[track.track_id] = _model_label(known)
        _emit_used_model(used_models, events)
        diar_key = _diar_key(config, inputs, diarizer)
        turns = checkpoint.stage(
            "diarize",
            diar_key,
            lambda: _diarize(config, normalized.tracks, events, reg, diarizer),
            model=None if diarizer else _diarization_model(config),
            # Before this was recorded, the model could not be chosen.
            unrecorded_model=model_version(DEFAULT_MODEL),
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
        document = MeetingDocument(
            title=meeting_title,
            started_at=captured.started_at,
            summary=MeetingSummary(overview=_pending_overview(config.llm.polish_mode)),
            utterances=tuple(utterances),
            speaker_map=dict(config.speaker_map),
        )
        # Again: another program may have written there since.
        _check_destination(destination, mic, sources, agent=agent)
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
            # If the LLM gave no usable text at all, --resume asks again. Without an LLM
            # nothing is polished either, but then repeating the stage costs nothing.
            keep=lambda items: not items or any(item.polished_text is not None for item in items),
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
        target = _markdown_path(output)
        return target.with_name(target.name + ".work")
    key = fingerprint(str(expand_home(source, "the source").resolve()))[:12]
    stem = _shorten(source.stem, NAME_BYTES - len(key) - 1)
    return expand_home(config.output_dir, "output_dir") / ".meetscribe-work" / f"{stem}-{key}"


def _earlier_work_dir(output: Path) -> Path | None:
    """Earlier versions did not add .md: ``-o weekly.txt`` kept its work in weekly.txt.work."""
    path = expand_home(output, "--output")
    if not path.suffix or path.suffix.lower() in MARKDOWN_SUFFIXES:
        return None  # Those had today's name.
    return path.with_name(path.name + ".work")


def _belongs_to(
    work_dir: Path, inputs: Sequence[tuple[str, str]], asr_config: dict[str, Any], diar_key: str
) -> bool:
    """Whether the checkpoint has results for this audio. Reads it without changing it.

    The audio is known only as a part of the stage keys, together with the settings. A
    checkpoint where both keys differ could not be used for anything anyway.
    """
    try:
        entries = json.loads((work_dir / "checkpoint.json").read_text(encoding="utf-8"))["entries"]
        keys = {name: entry["key"] for name, entry in entries.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    if keys.get("diarize") == diar_key:
        return True
    expected = {f"asr:{source[0]}": _asr_key(source, asr_config) for source in inputs}
    saved = {name: key for name, key in keys.items() if name.startswith("asr:")}
    return bool(saved) and saved.items() <= expected.items()


def _inputs(tracks: Sequence[AudioTrack]) -> list[tuple[str, str]]:
    return [(track.track_id, file_fingerprint(track.path)) for track in tracks]


def _asr_config(
    config: AppConfig, asr: AsrBackend | None, registry: Registry, hardware: HardwareInfo
) -> dict[str, Any]:
    name = getattr(asr, "name", None) or registry.resolve_asr(config.asr.backend, hardware)
    return asdict(config.asr) | {"resolved_backend": name}


def _asr_key(source: tuple[str, str], asr_config: dict[str, Any]) -> str:
    return fingerprint((source, asr_config))


def _diar_key(
    config: AppConfig, inputs: Sequence[tuple[str, str]], diarizer: DiarizationBackend | None
) -> str:
    return fingerprint((inputs, config.diarization.backend, getattr(diarizer, "name", None)))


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
    if output is not None:
        destination = _markdown_path(output)
    else:  # The note this sidecar belongs to, or a new .md.
        notes = [json_path.with_suffix(suffix) for suffix in MARKDOWN_SUFFIXES]
        destination = next((note for note in notes if _is_note(note)), notes[0])
    _protect_manifest(destination)
    document = load_document(json_path)
    _check_destination(destination)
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


def _asr_model(config: AppConfig, backend: str) -> tuple[str | None, ProgressEvent | None]:
    """Which weights the backend would load, or None if that is not known here, and its note.

    The note says that they are a substitute, or that a local file has the name of the model.
    It equals the event of the backend, so that OncePerRun shows only one of them.
    """
    from meetscribe.asr.faster_whisper import full_model_id, resolve_ct2_model
    from meetscribe.asr.models import resolve_ggml_file, resolve_mlx_repo, resolve_openvino_dir

    names = (config.asr.model, config.asr.fallback_model)
    try:
        if backend == "faster-whisper":
            model, note = resolve_ct2_model(*names)
            event = log_event("asr", note, model=model) if note else None
            return model_version(full_model_id(model)), event
        if backend == "mlx-whisper":
            model, note = resolve_mlx_repo(*names)
            event = log_event("asr", note, status="warning", model=model) if note else None
            return model_version(model), event
        if backend in FILE_BACKENDS:
            resolve = resolve_openvino_dir if backend == "openvino" else resolve_ggml_file
            path, note = resolve(*names, asr_model_dir(config))
            event = log_event("asr", note, status="warning", model=str(path)) if note else None
            return str(path.absolute()), event
    except (MeetscribeError, OSError):  # Loading it reports this, if it is needed at all.
        pass
    return None, None


def _reusable_model(
    saved: str | None, current: str | None, note: ProgressEvent | None, backend: str
) -> str | None:
    """The model of a saved transcript, if that need not be made again."""
    from meetscribe.asr.models import SUBSTITUTE_FILES

    if saved is None or current is None or saved == current:
        return saved
    # If the converted copy that was used is gone, its transcript is better than a substitute's.
    substitute = note is not None and Path(current).name in SUBSTITUTE_FILES
    return saved if backend in FILE_BACKENDS and substitute else None


def _warn_of_substitute(config: AppConfig, saved: str, events: EventSink) -> None:
    from meetscribe.asr.models import is_substitute

    if is_substitute(saved, config.asr.model, config.asr.fallback_model):
        name = Path(saved).name
        message = f"The saved transcript was made with {name}, not with the requested model."
        events.emit(log_event("asr", message, status="warning", model=name))


def _model_label(model: str | None) -> str | None:
    """The model's name for people and MCP clients, or None if it may hold anything else."""
    label = (model or "").strip()
    # A path may be one of a server with another system. PureWindowsPath splits at both slashes.
    if re.match(r"~|\.{1,2}([/\\]|$)|[/\\]|[A-Za-z]:[/\\]", label):
        label = PureWindowsPath(label).name
    return label if is_model_name(label) else None


def _emit_used_model(models: Mapping[str, str | None], events: EventSink) -> None:
    """Say which model made the transcript. The MCP server reads the last ``used_model``.

    It is empty if the model is not known, so that no earlier line in the log can replace it.
    """
    names = set(models.values())
    if not any(names):
        text = ""
    elif len(names) == 1:
        text = str(names.pop())
    else:
        text = "; ".join(f"{track}: {name or 'unknown'}" for track, name in models.items())
    events.emit(log_event("asr", text and f"ASR model: {text}", used_model=text))


def _diarization_model(config: AppConfig) -> str | None:
    if config.diarization.backend != "pyannote":
        return None
    return model_version(PyannoteDiarizer().model)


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
    json_path = markdown_path.with_suffix(".json")
    # First the sidecar: a note without one would look like somebody else's file afterwards.
    atomic_text(
        json_path, json.dumps(document_to_dict(document), ensure_ascii=False, indent=2) + "\n"
    )
    atomic_text(markdown_path, render_markdown(document))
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


def check_output(output: Path) -> None:
    """Raise AudioError if a note must not be written to ``output``, such as over other files."""
    _check_destination(_markdown_path(output))


def _check_destination(
    markdown_path: Path,
    source: Path | None = None,
    audio: Collection[Path] = (),
    *,
    agent: bool = False,
) -> None:
    """Refuse to replace anything but an earlier note and its sidecar."""
    json_path = markdown_path.with_suffix(".json")
    outputs = (markdown_path, json_path)
    _check_location(outputs)
    if any(
        track == target.resolve() or (files.exists(target) and track.samefile(target))
        for track in audio
        for target in outputs
    ):
        raise AudioError("Output would overwrite source audio. Choose another --output.")
    _protect_manifest(markdown_path, source)
    try:  # The longest name that is made from the note's name later.
        os.lstat(markdown_path.with_name(f"{markdown_path.stem}.agent-{'0' * 16}.json"))
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG:
            raise AudioError(f"The output name is too long: {markdown_path.name}") from exc
    advice = "Choose another --output, or move that file away."
    # x.agent.md would get the name of the agent handoff of x.md as its sidecar.
    if os.path.lexists(json_path) and (not is_sidecar(json_path) or _is_handoff(json_path)):
        raise AudioError(
            f"Output would overwrite {json_path}, which is not a meetscribe transcript. {advice}"
        )
    if os.path.lexists(markdown_path):
        empty = files.is_file(markdown_path) and markdown_path.stat().st_size == 0
        if not empty and not json_path.exists():
            raise AudioError(
                f"Output would overwrite {markdown_path}, which has no meetscribe transcript "
                f"({json_path.name}) beside it. {advice}"
            )
        # The sidecar may belong to a note with another suffix, such as x.markdown or an old x.txt.
        if not empty and not _is_note(markdown_path):
            raise AudioError(
                f"Output would overwrite {markdown_path}, which does not look like a meetscribe "
                "note: it has neither the line with the meeting's time nor a speaker heading "
                f"with times. {advice}"
            )
    elif json_path.exists():
        for suffix in MARKDOWN_SUFFIXES:
            other = markdown_path.with_suffix(suffix)
            if files.exists(other):
                raise AudioError(f"Output would overwrite {json_path} of {other}. {advice}")
    handoff = json_path.with_suffix(".agent.json")
    if agent and os.path.lexists(handoff) and not _is_handoff(handoff):
        raise AudioError(f"Output would overwrite {handoff}. {advice}")


def _check_location(outputs: Sequence[Path]) -> None:
    """Refuse a place where nothing can be written, which would show only after recognition."""
    # os.path answers False where Path raises: below a directory without search permission.
    for path in outputs:
        if os.path.isdir(path):
            raise AudioError(f"Cannot write {path}: it is a directory. Choose another --output.")
    directory = outputs[0].absolute().parent
    while not os.path.lexists(directory) and directory != directory.parent:
        directory = directory.parent
    if not os.path.isdir(directory):
        problem = f"{directory} is not a directory"
    elif not os.access(directory, os.W_OK | os.X_OK):
        problem = f"no permission to write in {directory}"
    else:
        return
    raise AudioError(f"Cannot write {outputs[0]}: {problem}. Choose another --output.")


def _is_note(path: Path) -> bool:
    """Whether the Markdown has a line that every version writes and few other files contain.

    One is enough, so that a note stays ours after its owner has edited it.
    """
    if not os.path.isfile(path):
        return False
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            return any(map(_NOTE_LINE.match, handle.read(1024 * 1024).splitlines()))
    except OSError:
        return False


def _is_handoff(path: Path) -> bool:
    try:
        data = load_json(path.read_bytes())
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and "source_revision" in data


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


def _audio_destination(work_dir: Path, markdown_path: Path) -> Path:
    """The new directory for --keep-audio. Raises AudioError if it cannot be used."""
    dest = markdown_path.with_name(markdown_path.stem + ".audio")
    if files.exists(dest, follow_symlinks=False):  # A dangling link would stop mkdir too.
        raise AudioError(f"Audio output already exists: {dest}. Choose another --output.")
    resolved_dest, scratch = dest.resolve(), work_dir.resolve()
    if resolved_dest.is_relative_to(scratch) or scratch.is_relative_to(resolved_dest):
        raise AudioError("Audio output overlaps the work directory. Choose another --output.")
    return dest


def _keep_audio(tracks: Sequence[AudioTrack], work_dir: Path, markdown_path: Path) -> None:
    dest = _audio_destination(work_dir, markdown_path)
    dest.mkdir(mode=0o700)
    for track in tracks:
        shutil.copy2(track.path, dest)


def _resolve_output(
    config: AppConfig, output: Path | None, title: str, started_at: datetime
) -> Path:
    if output is not None:
        return _markdown_path(output)
    stamp = started_at.strftime("%Y%m%d-%H%M%S")
    return expand_home(config.output_dir, "output_dir") / f"{stamp}-{_slug(title)}.md"


def _markdown_path(output: Path) -> Path:
    """Add .md to any other name, so that 2026.12.24 and x.json get files of their own."""
    path = expand_home(output, "--output")
    if path.suffix.lower() in MARKDOWN_SUFFIXES:
        return path
    if path.name in ("", ".."):
        raise AudioError(f"--output needs a file name: {output}")
    return path.with_name(path.name + ".md")


def _title_from_path(path: Path) -> str:
    if path.is_dir():
        return path.name or "會議"
    return path.stem or "會議"


def _slug(title: str) -> str:
    slug = re.sub(r"[^\w\-]+", "-", title, flags=re.UNICODE).strip("-_")
    return _shorten(slug[:80], SLUG_BYTES) or "meeting"


def _shorten(name: str, limit: int) -> str:
    """Cut by UTF-8 bytes, which is how most file systems count."""
    raw = os.fsencode(name)
    return name if len(raw) <= limit else raw[:limit].decode("utf-8", "ignore")


class _Null:
    def emit(self, event: ProgressEvent) -> None:
        del event


# Re-export for callers that catch the base error from a pipeline run.
__all__ = ["MeetingResult", "check_output", "record_audio", "run_meeting", "summarize_file"]
