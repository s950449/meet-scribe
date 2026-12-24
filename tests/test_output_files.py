"""Notes and recordings: who can read them, and what they never replace."""

import json
import os
import shutil
import stat
from datetime import datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

import meetscribe.cli as cli
from meetscribe.agent import agent_payload, save_revision
from meetscribe.audio.sync import SyncedWavSession
from meetscribe.checkpoint import atomic_text, make_private_dir
from meetscribe.config import AppConfig, AsrSettings, LlmSettings
from meetscribe.document import dump_document
from meetscribe.errors import AudioError, MeetscribeError
from meetscribe.pipeline import default_work_dir, run_meeting, summarize_file
from test_pipeline import FakeAsr, FakeSummarizer, _write_silence
from test_takes import Opener, contents, take

posix = pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")


class NoAsr(FakeAsr):
    def transcribe(self, audio, **kwargs):
        pytest.fail("speech recognition ran before the output was checked")


def meeting(tmp_path: Path, output, *, asr=None, mode="llm", **kwargs):
    mic = tmp_path / "mic.wav"
    if not mic.exists():
        _write_silence(mic)
    config = AppConfig(llm=LlmSettings(polish_mode=mode), output_dir=tmp_path / "notes")
    options = {"do_polish": False, "do_summary": False, **kwargs}
    return run_meeting(config, mic=mic, output=output, asr=asr or FakeAsr(), **options)


def mode_of(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@posix
def test_everything_new_is_private(tmp_path: Path) -> None:
    previous = os.umask(0o022)
    try:
        shared = tmp_path / "shared"
        shared.mkdir()
        take(shared / "takes" / "one", Opener())
        result = meeting(tmp_path, shared / "a" / "b" / "note.md", keep_audio=True)
        dump_document(result.document, shared / "c" / "copy.json")
        assert os.umask(0o022) == 0o022
    finally:
        os.umask(previous)
    assert mode_of(shared) == 0o755
    created = list(shared.rglob("*"))
    names = {path.name for path in created}
    assert {"mic.wav", "session.json", ".recording.lock", "note.audio", "note.md.work"} <= names
    assert {".lock", "checkpoint.json", "note.json", "copy.json"} <= names
    for path in created:
        assert mode_of(path) == (0o700 if path.is_dir() else 0o600), path


@posix
def test_existing_directories_keep_their_permissions(tmp_path: Path) -> None:
    room = tmp_path / "room"
    room.mkdir()
    room.chmod(0o755)
    make_private_dir(room)
    session = SyncedWavSession(output_dir=room, sample_rate=16000)
    session.finish(datetime.now().astimezone())
    atomic_text(room / "x" / "y.txt", "text")
    assert mode_of(room) == 0o755 and mode_of(room / "x") == 0o700
    (tmp_path / "file").write_text("")
    with pytest.raises(OSError):
        make_private_dir(tmp_path / "file" / "sub")


@pytest.mark.parametrize(
    ("output", "existing"),
    [
        ("package.md", "package.json"),
        ("package", "package.json"),
        ("README.md", "README.md"),
        ("README.markdown", "README.markdown"),
    ],
)
def test_unrelated_file_is_refused_before_recognition(tmp_path, output, existing) -> None:
    room = tmp_path / "room"
    room.mkdir()
    (room / existing).write_text('{"name": "my-app"}', encoding="utf-8")
    before = contents(room)
    with pytest.raises(AudioError, match=f"overwrite .*{existing}"):
        meeting(tmp_path, room / output, asr=NoAsr())
    assert contents(room) == before
    note = meeting(tmp_path, tmp_path / "other.md").json_path
    with pytest.raises(AudioError, match=f"overwrite .*{existing}"):
        summarize_file(AppConfig(), note, output=room / output, summarizer=FakeSummarizer())
    assert contents(room) == before


def test_refused_output_keeps_the_earlier_checkpoint(tmp_path: Path) -> None:
    work = tmp_path / "work"
    meeting(tmp_path, tmp_path / "a.md", work_dir=work)
    before = contents(work)
    (tmp_path / "package.json").write_text("{}")
    with pytest.raises(AudioError, match="overwrite"):
        meeting(tmp_path, tmp_path / "package.md", work_dir=work, asr=NoAsr())
    assert contents(work) == before


def test_two_notes_cannot_share_a_sidecar(tmp_path: Path) -> None:
    meeting(tmp_path, tmp_path / "a.md")
    with pytest.raises(AudioError, match=r"a\.json of .*a\.md"):
        meeting(tmp_path, tmp_path / "a.markdown", asr=NoAsr())


def test_agent_handoff_does_not_replace_another_file(tmp_path: Path) -> None:
    other = tmp_path / "note.agent.json"
    other.write_text("{}")
    with pytest.raises(AudioError, match=r"overwrite .*note\.agent\.json"):
        meeting(tmp_path, tmp_path / "note.md", asr=NoAsr(), mode="agent")
    other.unlink()
    for _ in range(2):
        meeting(tmp_path, tmp_path / "note.md", mode="agent")


@pytest.mark.parametrize(
    ("output", "note", "sidecar"),
    [
        ("weekly", "weekly.md", "weekly.json"),
        ("x.json", "x.json.md", "x.json.json"),
        ("other.wav", "other.wav.md", "other.wav.json"),
        ("2026.12.24", "2026.12.24.md", "2026.12.24.json"),
        ("2026.12.25", "2026.12.25.md", "2026.12.25.json"),
        ("a.MD", "a.MD", "a.json"),
        ("a.markdown", "a.markdown", "a.json"),
    ],
)
def test_note_names(tmp_path: Path, output: str, note: str, sidecar: str) -> None:
    (tmp_path / "other.wav").write_bytes(b"recording")
    result = meeting(tmp_path, tmp_path / output)
    assert (result.markdown_path.name, result.json_path.name) == (note, sidecar)
    assert default_work_dir(AppConfig(), tmp_path, tmp_path / output).name == note + ".work"
    assert (tmp_path / "other.wav").read_bytes() == b"recording"
    # Running again, resuming, and summarizing may replace the note they belong to.
    meeting(tmp_path, tmp_path / output)
    meeting(tmp_path, tmp_path / output, asr=NoAsr(), resume=True)
    again = summarize_file(AppConfig(), result.json_path, summarizer=FakeSummarizer())
    assert again.json_path == result.json_path


def test_interrupted_or_deleted_note_can_be_written_again(tmp_path: Path, monkeypatch) -> None:
    import meetscribe.pipeline as pipeline

    def fail(document):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "render_markdown", fail)
        with pytest.raises(KeyboardInterrupt):
            meeting(tmp_path, tmp_path / "a.md")
    result = meeting(tmp_path, tmp_path / "a.md", resume=True, asr=NoAsr())
    result.markdown_path.write_text("")  # An empty file has nothing to lose.
    result.json_path.unlink()
    assert "我們改 API" in meeting(tmp_path, tmp_path / "a.md").markdown_path.read_text("utf-8")


def test_long_title_and_source_name_fit_the_file_system(tmp_path: Path) -> None:
    title = "會" * 300
    result = meeting(tmp_path, None, title=title, mode="agent", keep_audio=True)
    assert result.document.title == title
    longest = max(len(os.fsencode(path.name)) for path in tmp_path.rglob("*"))
    assert longest <= 255
    assert "會" * 50 in result.markdown_path.name
    source = Path("會" * 83 + ".wav")  # 253 bytes
    assert len(os.fsencode(default_work_dir(AppConfig(), source, None).name)) <= 255
    short = default_work_dir(AppConfig(), Path("會議.wav"), None).name
    assert short.startswith("會議-") and len(short) == 15


@pytest.mark.skipif(os.name == "nt", reason="another error code")
def test_output_name_that_is_too_long_is_refused_early(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="too long"):
        meeting(tmp_path, tmp_path / ("會" * 80 + ".md"), asr=NoAsr())


def test_run_checks_the_output_before_it_records(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(cli, "record_audio", lambda *a, **k: pytest.fail("recorded"))
    (tmp_path / "package.json").write_text(json.dumps({"name": "x"}))
    result = CliRunner().invoke(cli.app, ["run", "-o", str(tmp_path / "package.md")])
    assert result.exit_code == 1
    assert "Output would overwrite" in result.output


def test_existing_audio_copy_is_reported_before_recognition(tmp_path: Path) -> None:
    (tmp_path / "a.audio").mkdir()
    with pytest.raises(AudioError, match="Audio output already exists"):
        meeting(tmp_path, tmp_path / "a.md", asr=NoAsr(), keep_audio=True)


OWN = "# 我的筆記\n\n## 摘要\n\n- 時間：明天\n"


@pytest.mark.parametrize("kept", ["w.markdown", "w.txt"])
def test_own_markdown_beside_another_note_is_kept(tmp_path: Path, kept: str) -> None:
    """w.json belongs to w.markdown, or to the w.txt that earlier versions wrote."""
    room = tmp_path / "room"
    result = meeting(tmp_path, room / "w.markdown", work_dir=tmp_path / "work")
    result.markdown_path.rename(room / kept)
    (room / "w.md").write_text(OWN, encoding="utf-8")
    before = contents(room)
    with pytest.raises(AudioError, match=r"w\.md, which does not look like a meetscribe note"):
        meeting(tmp_path, room / "w.md", asr=NoAsr())
    assert contents(room) == before
    if kept == "w.txt":
        with pytest.raises(AudioError, match=r"w\.md, which does not look"):
            summarize_file(AppConfig(), result.json_path, summarizer=FakeSummarizer())
        assert contents(room) == before
    else:
        again = summarize_file(AppConfig(), result.json_path, summarizer=FakeSummarizer())
        assert again.markdown_path == room / "w.markdown"
        assert (room / "w.md").read_text(encoding="utf-8") == OWN


def test_edited_and_earlier_notes_can_be_replaced(tmp_path: Path) -> None:
    note = meeting(tmp_path, tmp_path / "a.md").markdown_path
    lines = note.read_text(encoding="utf-8").splitlines()
    time = next(line for line in lines if "時間" in line)
    turn = next(line for line in lines if line.startswith("### ") and "（00:" in line)
    for text in (f"# 新標題\r\n\r\n{time}\r\n我的補充\r\n", f"我的補充\n\n{turn}\n改過的字\n"):
        for again in ("run", "resume", "summarize"):
            note.write_text(text, encoding="utf-8", newline="")
            if again == "summarize":
                path = note.with_suffix(".json")
                summarize_file(AppConfig(), path, summarizer=FakeSummarizer())
            else:
                meeting(tmp_path, note, resume=again == "resume")
            assert "我的補充" not in note.read_text(encoding="utf-8")


def test_agent_revision_note_can_be_summarized(tmp_path: Path) -> None:
    source = meeting(tmp_path, tmp_path / "a.md").json_path
    saved = save_revision(source, agent_payload(source)["source_revision"], {})
    (revision,) = [Path(path) for path in saved.values() if path.endswith(".json")]
    result = summarize_file(AppConfig(), revision, summarizer=FakeSummarizer())
    assert result.json_path == revision


def test_note_does_not_replace_the_agent_handoff_of_another(tmp_path: Path) -> None:
    room = tmp_path / "room"
    meeting(tmp_path, room / "ha.md", mode="agent", work_dir=tmp_path / "work")
    before = contents(room)
    with pytest.raises(AudioError, match=r"overwrite .*ha\.agent\.json"):
        meeting(tmp_path, room / "ha.agent.md", asr=NoAsr())
    assert contents(room) == before


class WritingAsr(FakeAsr):
    """Another program writes the file while recognition runs."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def transcribe(self, audio, **kwargs):
        self.path.write_text(OWN, encoding="utf-8")
        return super().transcribe(audio, **kwargs)


@pytest.mark.parametrize("name", ["a.md", "a.json"])
def test_file_that_appears_during_recognition_is_kept(tmp_path: Path, name: str) -> None:
    with pytest.raises(AudioError, match=f"overwrite .*{name}"):
        meeting(tmp_path, tmp_path / "a.md", asr=WritingAsr(tmp_path / name))
    assert (tmp_path / name).read_text(encoding="utf-8") == OWN
    assert not (tmp_path / ("a.json" if name == "a.md" else "a.md")).exists()


def test_sidecar_is_written_before_the_note(tmp_path: Path, monkeypatch) -> None:
    """In the other order, a failure leaves a note that no later run may replace."""
    import meetscribe.pipeline as pipeline

    def fail_on_second(path, text):
        if written:
            raise KeyboardInterrupt
        written.append(path.name)
        atomic_text(path, text)

    written: list[str] = []
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "atomic_text", fail_on_second)
        with pytest.raises(KeyboardInterrupt):
            meeting(tmp_path, tmp_path / "a.md")
    assert written == ["a.json"]
    assert meeting(tmp_path, tmp_path / "a.md", resume=True, asr=NoAsr()).markdown_path.exists()


@pytest.mark.parametrize("name", ["weekly.txt", "2026.12.24"])
def test_resume_finds_the_work_directory_of_earlier_versions(tmp_path: Path, name: str) -> None:
    earlier = tmp_path / f"{name}.work"
    meeting(tmp_path, tmp_path / name, work_dir=earlier)
    meeting(tmp_path, tmp_path / name, resume=True, asr=NoAsr())
    assert not (tmp_path / f"{name}.md.work").exists()
    shutil.rmtree(earlier)
    with pytest.raises(MeetscribeError, match=rf"No checkpoint found: .*{name}\.md\.work"):
        meeting(tmp_path, tmp_path / name, resume=True, asr=NoAsr())


@pytest.mark.parametrize("name", ["plan", "plan.txt"])
def test_resume_never_uses_the_checkpoint_of_another_recording(tmp_path: Path, name: str) -> None:
    other = tmp_path / "other"
    other.mkdir()
    _write_silence(other / "mic.wav", seconds=2.0)
    meeting(other, other / "note.md", work_dir=tmp_path / f"{name}.work")
    before = contents(tmp_path / f"{name}.work")
    with pytest.raises(MeetscribeError, match=rf"No checkpoint found: .*{name}\.md\.work"):
        meeting(tmp_path, tmp_path / name, resume=True, asr=NoAsr())
    assert contents(tmp_path / f"{name}.work") == before


def test_resume_finds_earlier_work_after_a_change_of_model(tmp_path: Path) -> None:
    """The transcript must be made again, but the speaker turns of the same audio stay."""
    mic = tmp_path / "mic.wav"
    _write_silence(mic)
    output = tmp_path / "weekly.txt"
    earlier = tmp_path / "weekly.txt.work"
    meeting(tmp_path, output, work_dir=earlier)
    config = AppConfig(asr=AsrSettings(model="another"))
    options = {"do_polish": False, "do_summary": False, "asr": FakeAsr(), "resume": True}
    run_meeting(config, mic=mic, output=output, **options)
    assert not (tmp_path / "weekly.txt.md.work").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
@pytest.mark.parametrize("case", ["output", "resume", "source", "system", "summarize"])
def test_directory_without_search_permission_is_a_normal_error(tmp_path: Path, case: str) -> None:
    if os.geteuid() == 0:
        pytest.skip("permissions do not stop this user")
    locked = tmp_path / "locked"
    locked.mkdir()
    mic = tmp_path / "mic.wav"
    _write_silence(mic)
    transcribe = ["transcribe", "--no-polish", "-o"]
    arguments = {
        "output": [*transcribe, str(locked / "a.md"), str(mic)],
        "resume": [*transcribe, str(locked / "a.txt"), str(mic), "--resume"],
        "source": [*transcribe, str(tmp_path / "a.md"), str(locked / "mic.wav")],
        "system": [
            *transcribe,
            str(tmp_path / "a.md"),
            str(mic),
            "--system",
            str(locked / "s.wav"),
        ],
        "summarize": ["summarize", str(locked / "a.json")],
    }[case]
    locked.chmod(0o600)
    try:
        result = CliRunner().invoke(cli.app, arguments)
    finally:
        locked.chmod(0o700)
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "permission" in result.output.lower() and "locked" in result.output


@pytest.mark.parametrize("case", ["file", "directory", "sidecar", "read-only", "work"])
def test_unusable_location_is_refused_before_recognition(tmp_path: Path, case: str) -> None:
    room = tmp_path / "room"
    room.mkdir()
    (room / "file").write_text("text")
    for name in ("d.md", "s.json"):
        (room / name).mkdir()
    output, reason = {
        "file": (room / "file" / "sub" / "a.md", "file is not a directory"),
        "directory": (room / "d.md", "it is a directory"),
        "sidecar": (room / "s.md", "it is a directory"),
        "read-only": (room / "new" / "a.md", "no permission to write in"),
        "work": (tmp_path / "a.md", "Cannot use the work directory"),
    }[case]
    arguments = ["transcribe", str(tmp_path / "mic.wav"), "--no-polish", "-o", str(output)]
    if case == "work":
        arguments += ["--work-dir", str(room / "file" / "work")]
    _write_silence(tmp_path / "mic.wav")
    if case == "read-only":
        if os.name == "nt" or os.geteuid() == 0:
            pytest.skip("permissions do not stop this user")
        room.chmod(0o500)
    try:
        result = CliRunner().invoke(cli.app, arguments)
    finally:
        room.chmod(0o700)
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert reason in result.output
    assert not list(tmp_path.rglob("*.work"))
