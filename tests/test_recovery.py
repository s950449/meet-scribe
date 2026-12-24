import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from meetscribe.config import AppConfig
from meetscribe.document import load_document
from meetscribe.errors import MeetscribeError
from meetscribe.pipeline import _asr_model, _model_label, run_meeting
from meetscribe.registry import build_registry
from meetscribe.types import MeetingSummary, SpeakerTurn
from test_pipeline import FakeAsr, _write_silence


class CountingAsr(FakeAsr):
    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def transcribe(self, audio, *, track_id, **kwargs):
        self.calls.append(track_id)
        if track_id == self.fail:
            raise MeetscribeError("ASR failed")
        return super().transcribe(audio, track_id=track_id, **kwargs)


class Summary:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def summarize(self, utterances, **kwargs):
        self.calls += 1
        if self.fail:
            raise MeetscribeError("summary failed")
        return MeetingSummary("完成")


def setup(tmp_path):
    mic, system = tmp_path / "mic.wav", tmp_path / "system.wav"
    _write_silence(mic)
    _write_silence(system)
    return dict(
        config=AppConfig(),
        mic=mic,
        system=system,
        output=tmp_path / "note.md",
        work_dir=tmp_path / "work",
        do_polish=False,
    )


def test_resume_preserves_first_track_after_second_track_fails(tmp_path):
    args = setup(tmp_path)
    with pytest.raises(MeetscribeError, match="ASR failed"):
        run_meeting(**args, asr=CountingAsr("system"), do_summary=False)
    asr = CountingAsr()
    result = run_meeting(**args, asr=asr, do_summary=False, resume=True)
    assert asr.calls == ["system"]
    assert len(result.document.utterances) == 2


def test_summary_failure_keeps_readable_transcript_and_resume_skips_asr(tmp_path):
    args = setup(tmp_path)
    with pytest.raises(MeetscribeError, match="summary failed"):
        run_meeting(**args, asr=CountingAsr(), summarizer=Summary(True))
    document = load_document(tmp_path / "note.json")
    assert len(document.utterances) == 2
    assert "尚未摘要" in document.summary.overview
    asr = CountingAsr()
    result = run_meeting(**args, asr=asr, summarizer=Summary(), resume=True)
    assert asr.calls == []
    assert result.document.summary.overview == "完成"


def test_changed_asr_settings_invalidate_checkpoint(tmp_path):
    args = setup(tmp_path)
    run_meeting(**args, asr=CountingAsr(), do_summary=False)
    args["config"] = replace(args["config"], asr=replace(args["config"].asr, language="en"))
    asr = CountingAsr()
    run_meeting(**args, asr=asr, do_summary=False, resume=True)
    assert asr.calls == ["mic", "system"]


def test_resume_rejects_missing_corrupt_and_wrong_version(tmp_path):
    args = setup(tmp_path)
    with pytest.raises(MeetscribeError, match="checkpoint"):
        run_meeting(**args, resume=True)
    work = args["work_dir"]
    work.mkdir(exist_ok=True)
    path = work / "checkpoint.json"
    path.write_text("{")
    with pytest.raises(MeetscribeError, match="checkpoint"):
        run_meeting(**args, resume=True)
    path.write_text(json.dumps({"version": 999, "entries": {}}))
    with pytest.raises(MeetscribeError, match="version"):
        run_meeting(**args, resume=True)


def test_normal_run_does_not_reuse_completed_checkpoint(tmp_path):
    args = setup(tmp_path)
    run_meeting(**args, asr=CountingAsr(), do_summary=False)
    asr = CountingAsr()
    run_meeting(**args, asr=asr, do_summary=False)
    assert asr.calls == ["mic", "system"]


class Polisher:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def polish(self, utterances, **kwargs):
        self.calls += 1
        if self.fail:
            raise MeetscribeError("polish failed")
        return tuple(replace(item, polished_text="修訂文字") for item in utterances)


def test_polish_failure_keeps_raw_transcript_and_resumes(tmp_path):
    args = setup(tmp_path)
    args["do_polish"] = True
    with pytest.raises(MeetscribeError, match="polish failed"):
        run_meeting(**args, asr=CountingAsr(), polisher=Polisher(True), do_summary=False)
    assert load_document(tmp_path / "note.json").utterances[0].polished_text is None
    asr = CountingAsr()
    result = run_meeting(**args, asr=asr, polisher=Polisher(), do_summary=False, resume=True)
    assert not asr.calls
    assert result.document.utterances[0].polished_text == "修訂文字"


def test_title_and_speaker_changes_only_repeat_summary(tmp_path):
    args = setup(tmp_path)
    first = Summary()
    run_meeting(**args, asr=CountingAsr(), summarizer=first)
    args["config"].speaker_map["Me"] = "新名字"
    second, asr = Summary(), CountingAsr()
    result = run_meeting(**args, asr=asr, summarizer=second, title="新標題", resume=True)
    assert second.calls == 1
    assert not asr.calls
    assert result.document.title == "新標題"
    assert result.document.label_for("Me") == "新名字"


def test_changed_input_only_retranscribes_changed_track(tmp_path):
    args = setup(tmp_path)
    run_meeting(**args, asr=CountingAsr(), do_summary=False)
    _write_silence(args["system"], seconds=0.8)
    asr = CountingAsr()
    run_meeting(**args, asr=asr, do_summary=False, resume=True)
    assert asr.calls == ["system"]


@pytest.mark.parametrize("alias", ["same", "hardlink", "symlink"])
def test_work_directory_cannot_overwrite_source(tmp_path, alias):
    args = setup(tmp_path)
    audio_dir = args["work_dir"] / "audio"
    audio_dir.mkdir(parents=True)
    inside = audio_dir / "mic.wav"
    if alias == "same":
        args["mic"] = args["mic"].rename(inside)
    elif alias == "hardlink":
        inside.hardlink_to(args["mic"])
    else:
        inside.symlink_to(args["mic"])
    before = args["mic"].read_bytes()
    run_meeting(**args, asr=CountingAsr(), do_summary=False)
    assert args["mic"].read_bytes() == inside.read_bytes() == before
    assert inside.is_symlink() == (alias == "symlink")


def test_checkpoint_rejects_concurrent_use_and_invalid_stage(tmp_path):
    from meetscribe.checkpoint import Checkpoint

    work = tmp_path / "work"
    checkpoint = Checkpoint(work, resume=False)
    try:
        with pytest.raises(MeetscribeError, match="already in use"):
            Checkpoint(work, resume=False)
    finally:
        checkpoint.close()
    (work / "checkpoint.json").write_text(
        json.dumps({"version": 1, "entries": {"polish": {"key": "abc", "value": 42}}})
    )
    with pytest.raises(MeetscribeError, match="Invalid checkpoint"):
        Checkpoint(work, resume=True)


@pytest.mark.parametrize(
    "record",
    [
        {"_type": "MeetingSummary", "fields": "bad"},
        {"_type": "MeetingSummary", "fields": {"overview": "ok", "key_points": 4}},
        {"_type": "MeetingSummary", "fields": {"overview": 5}},
    ],
)
def test_malformed_checkpoint_records_are_actionable_errors(tmp_path, record):
    from meetscribe.checkpoint import Checkpoint

    path = tmp_path / "checkpoint.json"
    path.write_text(
        json.dumps({"version": 1, "entries": {"summary": {"key": "abc", "value": record}}})
    )
    with pytest.raises(MeetscribeError, match="Invalid checkpoint"):
        Checkpoint(tmp_path, resume=True)


@pytest.mark.parametrize("alias", ["same", "hardlink"])
def test_output_cannot_overwrite_source(tmp_path, alias):
    args = setup(tmp_path)
    before = args["mic"].read_bytes()
    if alias == "same":  # The note goes beside it, as mic.wav.md.
        args["output"] = args["mic"]
        result = run_meeting(**args, asr=CountingAsr(), do_summary=False)
        assert result.markdown_path.name == "mic.wav.md"
        assert args["mic"].read_bytes() == before
        return
    args["output"] = tmp_path / "linked.md"
    args["output"].hardlink_to(args["mic"])
    with pytest.raises(MeetscribeError, match="Output would overwrite source"):
        run_meeting(**args, asr=CountingAsr(), do_summary=False)
    assert args["mic"].read_bytes() == before


def test_failing_initial_event_sink_releases_checkpoint_lock(tmp_path):
    from meetscribe.checkpoint import Checkpoint

    class BadSink:
        def emit(self, event):
            raise RuntimeError("sink failed")

    args = setup(tmp_path)
    with pytest.raises(RuntimeError, match="sink failed"):
        run_meeting(**args, sink=BadSink())
    checkpoint = Checkpoint(args["work_dir"], resume=True)
    checkpoint.close()


def test_keep_audio_preserves_existing_source_session(tmp_path):
    args = setup(tmp_path)
    source = tmp_path / "note.audio"
    source.mkdir()
    args["mic"].rename(source / "mic.wav")
    args["system"].rename(source / "system.wav")
    args["mic"] = source
    args["system"] = None
    marker = source / "session.json"
    manifest = json.dumps({"sample_rate": 16000, "tracks": {"mic": {}, "system": {}}})
    marker.write_text(manifest)
    before = (source / "mic.wav").read_bytes()
    with pytest.raises(MeetscribeError, match="Audio output already exists"):
        run_meeting(**args, asr=CountingAsr(), do_summary=False, keep_audio=True)
    assert marker.read_text() == manifest
    assert (source / "mic.wav").read_bytes() == before


def test_keep_audio_cannot_copy_into_checkpoint_tree(tmp_path):
    args = setup(tmp_path)
    args["output"] = args["work_dir"] / "note.md"
    with pytest.raises(MeetscribeError, match="overlaps the work directory"):
        run_meeting(**args, asr=CountingAsr(), do_summary=False, keep_audio=True)
    assert (args["work_dir"] / "checkpoint.json").is_file()


class Useless(Polisher):
    def polish(self, utterances, **kwargs):
        self.calls += 1
        return tuple(utterances)


@pytest.mark.parametrize("older", [False, True])
def test_resume_polishes_again_when_nothing_was_accepted(tmp_path, older):
    args = setup(tmp_path)
    args["do_polish"] = True
    run_meeting(**args, asr=CountingAsr(), polisher=Polisher(), summarizer=Summary())
    path = args["work_dir"] / "checkpoint.json"
    data = json.loads(path.read_text())
    run_meeting(**args, asr=CountingAsr(), polisher=Useless(), summarizer=Summary())
    entries = json.loads(path.read_text())["entries"]
    assert "polish" not in entries and "summary" in entries
    if older:  # An older version did save such a result.
        saved = data["entries"]["polish"]
        for item in saved["value"]:
            item["fields"]["polished_text"] = None
        entries["polish"] = saved
        path.write_text(json.dumps({"version": 1, "entries": entries}))
    asr, polisher, summary = CountingAsr(), Polisher(), Summary()
    result = run_meeting(**args, asr=asr, polisher=polisher, summarizer=summary, resume=True)
    assert (asr.calls, polisher.calls, summary.calls) == ([], 1, 1)
    assert result.document.utterances[0].polished_text == "修訂文字"
    run_meeting(**args, asr=asr, polisher=polisher, summarizer=summary, resume=True)
    assert (asr.calls, polisher.calls, summary.calls) == ([], 1, 1)


def test_partly_polished_result_is_kept(tmp_path):
    class Half(Polisher):
        def polish(self, utterances, **kwargs):
            first, *rest = super().polish(utterances)
            return (first, *(replace(item, polished_text=None) for item in rest))

    args = setup(tmp_path)
    args["do_polish"] = True
    polisher = Half()
    for resume in (False, True):
        run_meeting(
            **args, asr=CountingAsr(), polisher=polisher, summarizer=Summary(), resume=resume
        )
    assert polisher.calls == 1


def test_only_an_unchecked_empty_transcript_is_recognized_again(tmp_path):
    class Silent(CountingAsr):
        def transcribe(self, audio, *, track_id, **kwargs):
            found = super().transcribe(audio, track_id=track_id, **kwargs)
            return found if track_id == "mic" else []

    args = setup(tmp_path)
    run_meeting(**args, asr=Silent(), do_summary=False)
    asr = Silent()
    run_meeting(**args, asr=asr, do_summary=False, resume=True)
    assert asr.calls == []
    path = args["work_dir"] / "checkpoint.json"
    data = json.loads(path.read_text())
    for entry in data["entries"].values():  # As an older version wrote them.
        del entry["checked"]
    path.write_text(json.dumps(data))
    run_meeting(**args, asr=asr, do_summary=False, resume=True)
    assert asr.calls == ["system"]
    run_meeting(**args, asr=asr, do_summary=False, resume=True)
    assert asr.calls == ["system"]


class Turns:
    """Stands in for the pyannote backend, which the registry would create."""

    def __init__(self):
        self.calls = 0

    def diarize(self, tracks, **kwargs):
        self.calls += 1
        return [SpeakerTurn("SPEAKER_01", 0.0, 1.0, track.track_id) for track in tracks]


def _registry(asr, diarizer):
    registry = build_registry()
    create = registry.create
    fakes = {"asr": asr, "diarization": diarizer}
    registry.create = lambda kind, name, config: fakes.get(kind) or create(kind, name, config)
    return registry


@pytest.mark.parametrize("backend", ["faster-whisper", "mlx-whisper"])
def test_resume_follows_the_model_and_its_revision(tmp_path, monkeypatch, backend):
    from meetscribe import hub

    args = setup(tmp_path)
    config = args["config"]
    config.asr.backend, config.diarization.backend = backend, "pyannote"
    path = args["work_dir"] / "checkpoint.json"
    asr, turns = CountingAsr(), Turns()

    def calls(**options):
        asr.calls, turns.calls = [], 0
        registry = _registry(asr, turns)
        run_meeting(**args, registry=registry, do_summary=False, **options)
        return len(asr.calls), turns.calls

    assert calls() == (2, 1)
    assert calls(resume=True) == (0, 0)

    # Entries of older versions name no model. They used the default one for speakers.
    data = json.loads(path.read_text())
    for entry in data["entries"].values():
        entry.pop("model", None)
    old = json.dumps(data)
    path.write_text(old)
    assert calls(resume=True) == (0, 0)
    monkeypatch.setenv("MEETSCRIBE_DIARIZATION_MODEL", "acme/pipeline")
    assert calls(resume=True) == (0, 1)
    assert calls(resume=True) == (0, 0)
    monkeypatch.setenv("MEETSCRIBE_DIARIZATION_MODEL", "acme/pipeline@v2")
    assert calls(resume=True) == (0, 1)
    monkeypatch.delenv("MEETSCRIBE_DIARIZATION_MODEL")
    assert calls(resume=True) == (0, 1)

    # A later release may pin other commits.
    monkeypatch.setattr(hub, "PINNED_REVISIONS", dict.fromkeys(hub.PINNED_REVISIONS, "new"))
    assert calls(resume=True) == (0, 1)  # Resuming above kept the old, unnamed transcripts.
    assert calls() == (2, 1)
    monkeypatch.setattr(hub, "PINNED_REVISIONS", dict.fromkeys(hub.PINNED_REVISIONS, "newer"))
    assert calls(resume=True) == (2, 1)
    config.asr.model = "Systran/faster-whisper-mlx@v2"
    assert calls(resume=True) == (2, 0)


def test_model_version_names_what_is_loaded(tmp_path, monkeypatch):
    from meetscribe.hub import PINNED_REVISIONS, model_version

    monkeypatch.chdir(tmp_path)
    small = "Systran/faster-whisper-small"
    config = AppConfig()
    for name in ("small", "openai/whisper-small", small, f"{small}@{PINNED_REVISIONS[small]}"):
        config.asr.model = name
        assert _asr_model(config, "faster-whisper")[0] == f"{small}@{PINNED_REVISIONS[small]}"
    config.asr.model = "small@v2"
    assert _asr_model(config, "faster-whisper")[0] == f"{small}@v2"
    config.asr.model = "./missing"
    assert _asr_model(config, "faster-whisper")[0] is None
    assert _asr_model(config, "openai-api")[0] is None
    assert model_version("acme/other") == "acme/other@main"
    assert model_version("./model") == str(tmp_path.resolve() / "model")


OPENVINO = ("breeze-asr-25-ov", "whisper-large-v3-turbo-ov")
GGML = ("ggml-breeze-asr-25.bin", "ggml-large-v3-turbo.bin")


def _install(path):
    if path.suffix == ".bin":
        path.write_bytes(b"ggml")
    else:
        path.mkdir()
        (path / "generation_config.json").write_text("{}")


class Substitutes:
    """Runs with the real lookup of the model, but without its backend."""

    def __init__(self, tmp_path, backend, models):
        self.args = setup(tmp_path)
        self.config = self.args["config"]
        self.config.asr.backend = backend
        self.config.asr.model_dir = str(models)
        models.mkdir()
        self.checkpoint = self.args["work_dir"] / "checkpoint.json"

    def __call__(self, **options):
        """The tracks that were recognized again, and the warnings. Keeps the used model."""
        asr, events = CountingAsr(), []
        sink = SimpleNamespace(emit=events.append)
        registry = _registry(asr, None)
        run_meeting(**self.args, registry=registry, do_summary=False, sink=sink, **options)
        used = [
            dict(event.data)["used_model"] for event in events if "used_model" in dict(event.data)
        ]
        self.used = used[0] if used else None
        return asr.calls, [event.message for event in events if event.status == "warning"]


@pytest.mark.parametrize(
    ("backend", "names"), [("openvino", OPENVINO), ("vulkan", GGML), ("whisper.cpp", GGML)]
)
def test_resume_uses_the_requested_model_once_it_is_there(tmp_path, backend, names):
    models = tmp_path / "models"
    run = Substitutes(tmp_path, backend, models)
    breeze, turbo = (models / name for name in names)
    _install(turbo)
    assert run() == (["mic", "system"], [])  # The fake backend does not warn.
    calls, (warning,) = run(resume=True)  # Once, not for each track.
    assert calls == [] and "Breeze" in warning and turbo.name in warning
    assert run.used == turbo.name

    # The warning stays when the lookup fails.
    turbo.rename(tmp_path / "away")
    calls, (warning,) = run(resume=True)
    assert calls == [] and turbo.name in warning and str(tmp_path) not in warning
    assert run.used == turbo.name
    (tmp_path / "away").rename(turbo)

    _install(breeze)
    assert run(resume=True) == (["mic", "system"], [])
    assert run(resume=True) == ([], [])
    assert run.used == breeze.name

    # Nothing is made worse, and nothing stops, when models go away.
    breeze.rename(tmp_path / "away")
    assert run(resume=True) == ([], [])
    turbo.rename(tmp_path / "away too")
    assert run(resume=True) == ([], [])


@pytest.mark.parametrize("backend", ["openvino", "vulkan"])
def test_older_checkpoint_without_a_model_is_reused(tmp_path, backend):
    models = tmp_path / "models"
    run = Substitutes(tmp_path, backend, models)
    for name in (*OPENVINO, *GGML):
        _install(models / name)
    run()
    data = json.loads(run.checkpoint.read_text())
    assert all(data["entries"][f"asr:{track}"].pop("model") for track in ("mic", "system"))
    run.checkpoint.write_text(json.dumps(data))
    assert run(resume=True) == ([], [])


def test_model_directory_is_the_one_of_the_backend(tmp_path, monkeypatch):
    config = AppConfig()
    monkeypatch.setenv("MEETSCRIBE_MODEL_DIR", str(tmp_path))
    _install(tmp_path / OPENVINO[0])
    assert _asr_model(config, "openvino") == (str(tmp_path / OPENVINO[0]), None)
    asr = build_registry().create("asr", "openvino", config)
    assert asr.model_dir == tmp_path
    config.asr.model_dir = "~no-such-user-here/x"
    assert _asr_model(config, "openvino") == (None, None)


def test_reused_substitute_of_faster_whisper_is_named_without_a_warning(tmp_path):
    args, events = setup(tmp_path), []
    args["config"].asr.backend = "faster-whisper"
    sink = SimpleNamespace(emit=events.append)
    for resume in (False, True):
        events.clear()
        registry = _registry(CountingAsr(), None)
        run_meeting(**args, registry=registry, do_summary=False, sink=sink, resume=resume)
    (note,) = [event for event in events if "faster-whisper will load" in (event.message or "")]
    assert note.status is None


def test_no_substitute_warning_when_turbo_was_requested(tmp_path):
    models = tmp_path / "models"
    run = Substitutes(tmp_path, "openvino", models)
    run.config.asr.model = "large-v3-turbo"
    _install(models / OPENVINO[1])
    run()
    (models / OPENVINO[1]).rename(tmp_path / "away")
    assert run(resume=True) == ([], [])
    run.config.asr.model = str(tmp_path / OPENVINO[1])  # An explicit path.
    (tmp_path / "away").rename(tmp_path / OPENVINO[1])
    run()
    (tmp_path / OPENVINO[1]).rename(tmp_path / "away")
    assert run(resume=True) == ([], [])


def test_used_model_of_each_track(tmp_path):
    models = tmp_path / "models"
    run = Substitutes(tmp_path, "openvino", models)
    breeze, turbo = OPENVINO
    _install(models / turbo)
    run()
    _install(models / breeze)
    data = json.loads(run.checkpoint.read_text())
    data["entries"]["asr:mic"]["model"] = str(models / breeze)
    run.checkpoint.write_text(json.dumps(data))
    (models / breeze).rename(tmp_path / "away")  # Keeps the better transcript.
    assert run(resume=True)[0] == []
    assert run.used == f"mic: {breeze}; system: {turbo}"
    data["entries"]["asr:mic"].pop("model")  # As in an older checkpoint.
    run.checkpoint.write_text(json.dumps(data))
    run(resume=True)
    assert run.used == f"mic: unknown; system: {turbo}"
    data["entries"]["asr:system"].pop("model")
    run.checkpoint.write_text(json.dumps(data))
    run(resume=True)
    assert run.used == ""


@pytest.mark.parametrize(
    ("model", "label"),
    [
        ("whisper-1", "whisper-1"),
        ("/srv/models/a.bin", "a.bin"),
        ("https://user:key@host/v1", ""),
        ("", ""),
        ("u:pw@h.example/v1", ""),
        ("file:/home/alice/m.bin", ""),
        ("home/alice/m.bin", ""),
        (" /home/alice/m.bin", "m.bin"),
        (" acme/other@v2 ", "acme/other@v2"),
        ("/home/alice/u:pw@h", ""),
    ],
)
def test_used_model_of_a_server(tmp_path, model, label):
    run = Substitutes(tmp_path, "openai-api", tmp_path / "models")
    run.config.asr.model = model
    run.config.asr.server_url = "http://127.0.0.1:9/fake-secret"
    for resume in (False, True):
        run(resume=resume)
        assert run.used == label


def test_model_label_has_no_folders():
    paths = (r"C:\Users\me\m.bin", "C:/Users/me/m.bin", "~/m.bin", "./m.bin", r"..\m.bin")
    assert {_model_label(path) for path in paths} == {"m.bin"}
    assert _model_label("acme/other@v2") == "acme/other@v2"
