import json

import pytest

from meetscribe.config import AppConfig
from meetscribe.document import (
    document_from_dict,
    document_to_dict,
    dump_document,
    load_document,
)
from meetscribe.errors import MeetscribeError
from meetscribe.llm.summarizer import ExtractiveSummarizer
from meetscribe.pipeline import summarize_file
from meetscribe.timestamps import format_timestamp

STARTED = "2026-04-14T15:00:00+08:00"


def _utterance(**fields: object) -> dict[str, object]:
    return {"speaker_id": "Me", "text": "好", "start": 0, "end": 1, **fields}


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999", "1e300", '"soon"'])
@pytest.mark.parametrize("field", ["start", "end"])
def test_bad_times_are_clear_errors(tmp_path, value, field) -> None:
    path = tmp_path / "note.json"
    path.write_text(
        f'{{"started_at": "{STARTED}", "utterances": [{{"text": "", "{field}": {value}}}]}}'
    )
    with pytest.raises(MeetscribeError, match=r"Invalid time.*note\.json"):
        load_document(path)


def test_huge_integer_time_is_a_clear_error() -> None:
    with pytest.raises(MeetscribeError, match="Invalid time"):
        document_from_dict({"started_at": STARTED, "utterances": [_utterance(end=10**400)]})


@pytest.mark.parametrize(
    "raw",
    [
        b'{"started_at": "yesterday"}',
        b'{"started_at": 5}',
        b'{"title": "\xff\xfe"}',
        b'{"a":' * 100_000,
        b"[" * 100_000 + b"]" * 100_000,
        b"{",
        b"[]",
    ],
    ids=["date", "number", "utf8", "deep-object", "deep-list", "cut", "list"],
)
def test_malformed_sidecar_is_a_clear_error(tmp_path, raw) -> None:
    path = tmp_path / "note.json"
    path.write_bytes(raw)
    with pytest.raises(MeetscribeError):
        load_document(path)


def test_lone_surrogates_are_replaced_so_the_note_can_be_written(tmp_path) -> None:
    data = {
        "title": "週會\ud800",
        "started_at": STARTED,
        "utterances": [_utterance(text="好\udfff")],
        "speaker_map": {"Me": "安\ud83d"},
    }
    path = tmp_path / "note.json"
    path.write_text(json.dumps(data))
    document = load_document(path)
    assert (document.title, document.utterances[0].text) == ("週會\ufffd", "好\ufffd")
    document.title = "\ud800"
    dump_document(document, path)
    assert load_document(path).title == "\ufffd"
    # A valid pair is one ordinary character.
    data["title"] = "\N{GRINNING FACE}"
    path.write_text(json.dumps(data))
    assert load_document(path).title == "\N{GRINNING FACE}"


def test_older_sidecar_still_loads() -> None:
    data = {
        "started_at": STARTED,
        "utterances": [_utterance(polished_text="好。\n第二行"), {"text": "沒有時間"}],
    }
    document = document_from_dict(data)
    assert document.utterances[0].polished_text == "好。\n第二行"
    assert document.utterances[1].start == 0.0
    assert document_from_dict(document_to_dict(document)) == document


@pytest.mark.parametrize(
    "utterances",
    ["missing", None, {}, "文字", 0, [None], ["文字"], [{}], [{"text": None}], [{"text": 5}]],
)
def test_unreadable_utterances_fail_before_the_file_is_overwritten(tmp_path, utterances) -> None:
    data = {"started_at": STARTED, "utterances": utterances}
    if utterances == "missing":
        del data["utterances"]
    path = tmp_path / "note.json"
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    with pytest.raises(MeetscribeError, match="list of objects with text"):
        summarize_file(AppConfig(), path, summarizer=ExtractiveSummarizer())
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("key", ["key_points", "decisions", "action_items"])
@pytest.mark.parametrize("value", ["降價", {"a": "降價"}, 5, False, ""])
def test_summary_field_that_is_not_a_list_is_a_clear_error(key, value) -> None:
    data = {"started_at": STARTED, "utterances": [], "summary": {"overview": "好", key: value}}
    with pytest.raises(MeetscribeError, match=f"{key} must be a list"):
        document_from_dict(data)
    del data["summary"][key]
    assert document_from_dict(data).summary.overview == "好"


@pytest.mark.parametrize(
    ("key", "entry"),
    [
        *(
            (key, entry)
            for key in ("key_points", "decisions")
            for entry in (None, 5, {"a": "降價"})
        ),
        *(("action_items", entry) for entry in (None, "測試", ["測試"], {"item": "測試"})),
        ("action_items", {"task": None, "owner": "王"}),
    ],
)
def test_bad_summary_entry_fails_before_the_file_is_overwritten(tmp_path, key, entry) -> None:
    good = {"task": "測試", "owner": None, "due": None} if key == "action_items" else "好"
    data = {"started_at": STARTED, "utterances": [], "summary": {key: [good, entry]}}
    path = tmp_path / "note.json"
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    with pytest.raises(MeetscribeError, match=f"{key} must be"):
        summarize_file(AppConfig(), path, summarizer=ExtractiveSummarizer())
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
    data["summary"][key] = [good]
    assert document_to_dict(document_from_dict(data))["summary"][key] == [good]


def test_empty_meeting_still_loads() -> None:
    assert document_from_dict({"started_at": STARTED, "utterances": []}).utterances == ()


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), 1e300])
def test_format_timestamp_rejects_nonsense(seconds) -> None:
    with pytest.raises(MeetscribeError):
        format_timestamp(seconds)
    assert format_timestamp(-1) == "00:00:00"
    assert format_timestamp(3661.9) == "01:01:01"
