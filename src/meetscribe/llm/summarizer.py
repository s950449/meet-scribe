"""OpenAI-compatible meeting summaries and an injectable extractive summarizer."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

from meetscribe.errors import LlmError
from meetscribe.events import log_event
from meetscribe.llm.budget import chunk_items
from meetscribe.llm.client import ChatClient, extract_json_object
from meetscribe.llm.prompts import SUMMARY_MERGE_SYSTEM, SUMMARY_SYSTEM
from meetscribe.text import one_line
from meetscribe.timestamps import format_timestamp
from meetscribe.types import ActionItem, AttributedUtterance, MeetingSummary, ProgressEvent


class OpenAISummarizer:
    name = "openai"

    def __init__(self, client: ChatClient, *, token_budget: int = 6000) -> None:
        self.client = client
        self.token_budget = token_budget

    def summarize(
        self,
        utterances: Sequence[AttributedUtterance],
        *,
        title: str,
        speaker_map: dict[str, str] | None = None,
        on_event: Callable[[ProgressEvent], None] | None = None,
    ) -> MeetingSummary:
        emit = on_event or (lambda event: None)
        labels = speaker_map or {}
        title = one_line(title)
        lines = [
            (
                f"[{format_timestamp(utterance.start)}] "
                f"{one_line(labels.get(utterance.speaker_id, utterance.speaker_id))}: "
                f"{one_line(utterance.display_text)}"
            )
            for utterance in utterances
        ]
        chunks = chunk_items(lines, lambda line: line, self.token_budget) or [[]]
        partials = [
            extract_json_object(
                self.client.complete(
                    system=SUMMARY_SYSTEM,
                    user=json.dumps(
                        {"title": title, "transcript": "\n".join(chunk)},
                        ensure_ascii=False,
                    ),
                )
            )
            for chunk in chunks
        ]
        # Checked before merging: an empty part would drop its share of the meeting unnoticed.
        summaries = [_summary_from_json(partial, emit) for partial in partials]
        if len(summaries) == 1:
            return summaries[0]
        merged = extract_json_object(
            self.client.complete(
                system=SUMMARY_MERGE_SYSTEM,
                user=json.dumps({"title": title, "partials": partials}, ensure_ascii=False),
            )
        )
        return _summary_from_json(merged, emit)


class ExtractiveSummarizer:
    """Offline summary available for explicit injection into the pipeline.

    The default factory always uses the OpenAI-compatible endpoint.
    The overview is marked so a reader can see that no LLM was called.
    """

    name = "extractive"

    def summarize(
        self,
        utterances: Sequence[AttributedUtterance],
        *,
        title: str,
        speaker_map: dict[str, str] | None = None,
        on_event: Callable[[ProgressEvent], None] | None = None,
    ) -> MeetingSummary:
        del title, speaker_map, on_event
        texts = [
            utterance.display_text.strip()
            for utterance in utterances
            if utterance.display_text.strip()
        ]
        if not texts:
            overview = "（未呼叫 LLM，逐字稿是空的。）"
            points: tuple[str, ...] = ()
        else:
            overview = "（未呼叫 LLM，以下為抽取式摘要。）" + texts[0][:400]
            points = tuple(texts[:5])
        return MeetingSummary(overview=overview, key_points=points, decisions=(), action_items=())


def _summary_from_json(
    data: dict[str, object], emit: Callable[[ProgressEvent], None]
) -> MeetingSummary:
    unknown = sorted(data.keys() - {"overview", "key_points", "decisions", "action_items"})
    if unknown:
        names = one_line(", ".join(unknown))[:200]
        emit(log_event("summarize", f"Ignored unknown fields in the LLM summary: {names}"))
    overview = _optional_str(data.get("overview"))
    if overview is None:
        raise LlmError("LLM summary is missing overview")
    return MeetingSummary(
        overview=overview,
        key_points=_str_tuple(data.get("key_points"), "key_points"),
        decisions=_str_tuple(data.get("decisions"), "decisions"),
        action_items=_action_items(data.get("action_items")),
    )


def _rows(value: object) -> list[object]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _str_tuple(value: object, name: str) -> tuple[str, ...]:
    """Read a list of texts. Models also send one plain text, or objects around each text."""

    texts: list[str] = []
    for row in _rows(value):
        if isinstance(row, dict):
            row = _only_text(row, name)
        text = _text_field(row, name)
        if text is not None:
            texts.append(text)
    return tuple(texts)


def _action_items(value: object) -> tuple[ActionItem, ...]:
    name = "action_items"
    items: list[ActionItem] = []
    for row in _rows(value):
        fields = dict(row) if isinstance(row, dict) else {"task": row}
        owner = _text_field(fields.pop("owner", None), name)
        due = _text_field(fields.pop("due", None), name)
        task = _text_field(fields.pop("task", None), name)
        if task is None:
            task = _only_text(fields, name)
            fields = {}
        if task is None:
            if owner or due:
                raise LlmError(f"LLM summary has an entry in {name} without a task")
            continue
        for key, extra in fields.items():
            text = _text_field(extra, name)
            if text is not None:
                task += f"（{key}：{text}）"
        items.append(ActionItem(task=task, owner=owner, due=due))
    return tuple(items)


def _only_text(row: dict[str, object], name: str) -> str | None:
    """The one text in an object whose key is not known, or an error if it has anything else."""

    values = [value for value in row.values() if value not in (None, "", [], {})]
    if not values:
        return None
    if len(values) > 1 or not isinstance(values[0], str):
        raise LlmError(f"LLM summary has an entry in {name} that is not a single text")
    return _optional_str(values[0])


def _text_field(value: object, name: str) -> str | None:
    if value == {}:
        return None
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        value = "、".join(value)
    if value is not None and (isinstance(value, bool) or not isinstance(value, str | int | float)):
        raise LlmError(f"LLM summary has an entry in {name} that is not text")
    return _optional_str(value)


def _optional_str(value: object) -> str | None:
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"null", "none"}:
        return None
    return text
