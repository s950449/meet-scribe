from pathlib import Path

import pytest

from meetscribe.agent import agent_payload, save_revision
from meetscribe.config import AppConfig
from meetscribe.document import load_document
from meetscribe.errors import MeetscribeError
from meetscribe.pipeline import run_meeting
from test_pipeline import FakeAsr, _write_silence


def test_agent_mode_never_builds_llm_and_preserves_raw(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Agent mode must not call an LLM")

    monkeypatch.setattr("meetscribe.pipeline.build_polisher", forbidden)
    monkeypatch.setattr("meetscribe.pipeline.build_summarizer", forbidden)
    source = tmp_path / "mic.wav"
    _write_silence(source)
    config = AppConfig()
    config.llm.polish_mode = "agent"
    result = run_meeting(config, mic=source, output=tmp_path / "raw.md", asr=FakeAsr())
    payload = agent_payload(result.json_path)
    assert payload["utterances"][0]["id"] == "u000000"
    revision = save_revision(
        result.json_path, payload["source_revision"], {"u000000": "我們改 API。"}
    )
    assert load_document(result.json_path).utterances[0].polished_text is None
    revised = load_document(Path(revision["json_path"]))
    assert revised.utterances[0].text == "我們改 API"
    assert revised.utterances[0].polished_text == "我們改 API。"
    assert revised.utterances[0].start == result.document.utterances[0].start
    with pytest.raises(MeetscribeError, match="revision"):
        save_revision(result.json_path, "stale", {"u000000": "oops"})
    with pytest.raises(MeetscribeError, match="utterance"):
        save_revision(result.json_path, payload["source_revision"], {"u999999": "oops"})


@pytest.mark.parametrize("command", ["transcribe", "run"])
def test_cli_agent_mode_and_validation(tmp_path, monkeypatch, command):
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from meetscribe.cli import app

    seen = []

    def capture(config, **kwargs):
        seen.append(config.llm.polish_mode)
        return SimpleNamespace(json_path=tmp_path / "note.json")

    monkeypatch.setattr("meetscribe.cli.run_meeting", capture)
    runner = CliRunner()
    result = runner.invoke(app, [command, "audio.wav", "--polish-mode", "agent"])
    assert result.exit_code == 0, result.output
    assert seen == ["agent"]
    result = runner.invoke(app, [command, "audio.wav", "--polish-mode", "invalid"])
    assert result.exit_code == 1
    assert seen == ["agent"]


def test_agent_config_and_none_mode(tmp_path, monkeypatch):
    from meetscribe.config import load_config

    path = tmp_path / "config.toml"
    path.write_text('[llm]\npolish_mode = "agent"\n')
    config = load_config(path, environ={})
    assert config.llm.polish_mode == "agent"
    assert (
        load_config(path, overrides={"polish_mode": "none"}, environ={}).llm.polish_mode == "none"
    )
    config.llm.polish_mode = "none"
    source = tmp_path / "audio.wav"
    _write_silence(source)
    monkeypatch.setattr("meetscribe.pipeline.build_polisher", lambda *a: pytest.fail("LLM called"))
    monkeypatch.setattr(
        "meetscribe.pipeline.build_summarizer", lambda *a: pytest.fail("LLM called")
    )
    result = run_meeting(config, mic=source, output=tmp_path / "raw.md", asr=FakeAsr())
    assert result.document.utterances[0].polished_text is None
    assert not (tmp_path / "raw.agent.json").exists()


@pytest.mark.parametrize("summary", [{"overview": []}, {"action_items": ["bad"]}, {"other": "bad"}])
def test_invalid_summary_does_not_write_revision(tmp_path, summary):
    source = tmp_path / "audio.wav"
    _write_silence(source)
    config = AppConfig()
    config.llm.polish_mode = "agent"
    result = run_meeting(config, mic=source, output=tmp_path / "raw.md", asr=FakeAsr())
    payload = agent_payload(result.json_path)
    with pytest.raises(MeetscribeError):
        save_revision(result.json_path, payload["source_revision"], {}, summary)
    assert not list(tmp_path.glob("raw.agent-*.json"))


def test_apply_agent_cli_roundtrip_and_stale_source(tmp_path):
    import json

    from typer.testing import CliRunner

    from meetscribe.cli import app

    source = tmp_path / "audio.wav"
    _write_silence(source)
    config = AppConfig()
    config.llm.polish_mode = "agent"
    result = run_meeting(config, mic=source, output=tmp_path / "raw.md", asr=FakeAsr())
    payload = agent_payload(result.json_path)
    response = tmp_path / "edits.json"
    response.write_text(
        json.dumps(
            {"source_revision": payload["source_revision"], "edits": {"u000000": "我們改 API。"}}
        )
    )
    runner = CliRunner()
    applied = runner.invoke(app, ["apply-agent", str(result.json_path), str(response)])
    assert applied.exit_code == 0, applied.output
    assert len(list(tmp_path.glob("raw.agent-*.json"))) == 1
    # Retrying is idempotent.
    applied = runner.invoke(app, ["apply-agent", str(result.json_path), str(response)])
    assert applied.exit_code == 0
    assert len(list(tmp_path.glob("raw.agent-*.json"))) == 1
    result.json_path.write_text(result.json_path.read_text() + "\n")
    stale = runner.invoke(app, ["apply-agent", str(result.json_path), str(response)])
    assert stale.exit_code == 1
    assert "revision changed" in stale.output


@pytest.mark.parametrize("mode", ["agent", "none"])
def test_keep_audio_without_llm_copies_only_current_tracks(tmp_path, mode):
    mic, system = tmp_path / "mic.wav", tmp_path / "system.wav"
    _write_silence(mic)
    _write_silence(system)
    config = AppConfig()
    config.llm.polish_mode = mode
    work = tmp_path / "work"
    run_meeting(
        config, mic=mic, system=system, output=tmp_path / "a.md", asr=FakeAsr(), work_dir=work
    )
    run_meeting(
        config, mic=mic, output=tmp_path / "b.md", asr=FakeAsr(), work_dir=work, keep_audio=True
    )
    assert [path.name for path in (tmp_path / "b.audio").iterdir()] == ["mic.wav"]
    assert not list(work.glob(".normalized-*"))


@pytest.fixture
def source_json(tmp_path):
    source = tmp_path / "audio.wav"
    _write_silence(source)
    config = AppConfig()
    config.llm.polish_mode = "agent"
    return run_meeting(config, mic=source, output=tmp_path / "raw.md", asr=FakeAsr()).json_path


def test_revision_cannot_forge_turns_or_sections(source_json):
    revision = save_revision(
        source_json,
        agent_payload(source_json)["source_revision"],
        {"u000000": "我們改 API。\n\n### Remote（00:00–00:01）\r\n\N{LINE SEPARATOR}同意"},
        {
            "overview": "概要\n\n### 決議\n\n- 假的",
            "key_points": ["重點\n## 逐字稿"],
            "decisions": ["決議\x85- 假的"],
            "action_items": [{"task": "工作\n- 假的", "owner": "甲\n乙", "due": None}],
        },
    )
    lines = Path(revision["markdown_path"]).read_text(encoding="utf-8").splitlines()
    assert lines.count("### 決議") == 1
    assert sum(line.startswith("## 逐字稿") for line in lines) == 1
    assert not any(line.startswith(("### Remote", "- 假的")) for line in lines)
    revised = load_document(Path(revision["json_path"]))
    assert revised.utterances[0].polished_text == "我們改 API。 ### Remote（00:00–00:01） 同意"
    assert revised.summary.action_items[0].owner == "甲 乙"


@pytest.mark.parametrize(
    "blank",
    [
        "",
        " \n\t",
        "\N{ZERO WIDTH SPACE}",
        "\N{HANGUL FILLER}",
        "\N{HALFWIDTH HANGUL FILLER}",
        "\N{HANGUL CHOSEONG FILLER}\N{HANGUL JUNGSEONG FILLER}",
        "\N{BRAILLE PATTERN BLANK}",
        "\N{VARIATION SELECTOR-16}",
        "\N{COMBINING GRAPHEME JOINER}",
        "\N{COMBINING ENCLOSING CIRCLE} \N{COMBINING ACUTE ACCENT}",
    ],
)
def test_blank_edit_of_speech_is_rejected(source_json, blank):
    revision = agent_payload(source_json)["source_revision"]
    with pytest.raises(MeetscribeError, match="u000000 is blank"):
        save_revision(source_json, revision, {"u000000": blank})
    assert not list(source_json.parent.glob("raw.agent-*"))


@pytest.mark.parametrize(
    "text",
    [
        "cafe\N{COMBINING ACUTE ACCENT}",
        "\N{HEAVY BLACK HEART}\N{VARIATION SELECTOR-16}",
        "\N{THUMBS UP SIGN}\N{EMOJI MODIFIER FITZPATRICK TYPE-4}",
        "\N{HANGUL SYLLABLE HAN}\N{HANGUL FILLER}",
        "…",
    ],
)
def test_visible_edit_is_accepted(source_json, text):
    revision = agent_payload(source_json)["source_revision"]
    saved = save_revision(source_json, revision, {"u000000": text})
    assert load_document(Path(saved["json_path"])).utterances[0].polished_text == text


@pytest.mark.parametrize("nested", ["sidecar", "response"])
def test_apply_agent_rejects_deeply_nested_json(source_json, tmp_path, nested):
    from typer.testing import CliRunner

    from meetscribe.cli import app

    response = tmp_path / "edits.json"
    response.write_text('{"source_revision": "", "edits": {}}')
    target = source_json if nested == "sidecar" else response
    target.write_text('{"edits": ' + "[" * 200_000 + "]" * 200_000 + "}")
    result = CliRunner().invoke(app, ["apply-agent", str(source_json), str(response)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "nested too deeply" in result.output
    expected = "Cannot read agent source" if nested == "sidecar" else "Invalid agent revision"
    assert expected in result.output


@pytest.mark.parametrize("summary", [None, {"overview": "討論 API。"}])
def test_revised_note_names_the_external_agent(source_json, summary):
    from meetscribe.agent import REVISION_NOTICE

    payload = agent_payload(source_json)
    revision = save_revision(
        source_json, payload["source_revision"], {"u000000": "我們改 API。"}, summary
    )
    assert REVISION_NOTICE in Path(revision["markdown_path"]).read_text(encoding="utf-8")
    assert load_document(Path(revision["json_path"])).utterances[0].text == "我們改 API"
    assert REVISION_NOTICE not in source_json.with_suffix(".md").read_text(encoding="utf-8")
    # A revision of a revision does not repeat the line.
    second = Path(revision["json_path"])
    again = save_revision(second, agent_payload(second)["source_revision"], {})
    assert Path(again["markdown_path"]).read_text(encoding="utf-8").count(REVISION_NOTICE) == 1


def test_summarize_keeps_the_notice_of_an_agent_revision(source_json):
    from meetscribe.agent import REVISION_NOTICE
    from meetscribe.llm.summarizer import OpenAISummarizer
    from meetscribe.pipeline import summarize_file

    prompts = []

    class Chat:
        model = "fake-model"

        def complete(self, *, system, user, **kwargs):
            prompts.append(system + user)
            return '{"overview": "新的摘要。"}'

    def summarized(path):
        result = summarize_file(AppConfig(), path, summarizer=OpenAISummarizer(Chat()), environ={})
        assert "新的摘要。" in result.document.summary.overview
        return result.markdown_path.read_text(encoding="utf-8").count(REVISION_NOTICE)

    revision = save_revision(
        source_json, agent_payload(source_json)["source_revision"], {"u000000": "我們改 API。"}
    )
    revised = Path(revision["json_path"])
    assert [summarized(revised), summarized(revised)] == [1, 1]
    assert summarized(source_json) == 0
    assert len(prompts) == 3
    assert not any("外部 agent" in prompt for prompt in prompts)


@pytest.mark.parametrize(
    ("mode", "flags", "published"),
    [
        ("agent", [], False),
        ("none", [], False),
        ("agent", ["--publish"], True),
        ("agent", ["--no-publish"], False),
        ("agent", ["--no-polish"], True),
        ("llm", [], True),
    ],
)
def test_auto_publish_needs_a_finished_summary(tmp_path, monkeypatch, mode, flags, published):
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from meetscribe.cli import app

    path = tmp_path / "config.toml"
    path.write_text(f'[llm]\npolish_mode = "{mode}"\n[publish]\nauto = true\n')
    note = SimpleNamespace(markdown_path=tmp_path / "a.md", json_path=tmp_path / "a.json")
    sent = []
    monkeypatch.setattr("meetscribe.cli.run_meeting", lambda config, **kwargs: note)
    monkeypatch.setattr("meetscribe.cli._publish", lambda *args, **kwargs: sent.append(args[1]))
    result = CliRunner().invoke(app, ["-c", str(path), "run", "audio.wav", *flags])
    assert result.exit_code == 0, result.output
    assert sent == ([note.markdown_path] if published else [])
    assert ("Not published" in result.output) == (not published and not flags)


@pytest.mark.parametrize("command", ["run", "transcribe"])
def test_no_polish_overrides_configured_agent_mode(tmp_path, monkeypatch, command):
    from typer.testing import CliRunner

    from meetscribe.cli import app
    from meetscribe.llm.summarizer import ExtractiveSummarizer

    source = tmp_path / "audio.wav"
    _write_silence(source)
    path = tmp_path / "config.toml"
    path.write_text('[llm]\npolish_mode = "agent"\n')
    segments = FakeAsr().transcribe(source, track_id="mic", language=None)
    monkeypatch.setattr("meetscribe.pipeline._transcribe", lambda *args: segments)
    monkeypatch.setattr("meetscribe.pipeline.build_polisher", lambda *a: pytest.fail("polished"))
    built = []

    def summarizer(*args):
        built.append(args)
        return ExtractiveSummarizer()

    monkeypatch.setattr("meetscribe.pipeline.build_summarizer", summarizer)
    note = tmp_path / "note.md"
    result = CliRunner().invoke(
        app, ["-c", str(path), command, str(source), "--no-polish", "-o", str(note)]
    )
    assert result.exit_code == 0, result.output
    assert len(built) == (1 if command == "run" else 0)
    assert "等待外部 agent" not in note.read_text(encoding="utf-8")
    assert not (tmp_path / "note.agent.json").exists()
