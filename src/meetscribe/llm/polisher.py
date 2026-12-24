"""Rewrite ASR text into Traditional Chinese without changing the facts."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace

from meetscribe.llm.alignment import misplaced_rows
from meetscribe.llm.budget import chunk_items
from meetscribe.llm.client import ChatClient, LlmTruncated, extract_json_object
from meetscribe.llm.prompts import POLISH_SYSTEM
from meetscribe.text import one_line
from meetscribe.types import AttributedUtterance, ProgressEvent

# A batch whose numbering is wrong is sent once more, then kept as raw text.
ATTEMPTS = 2
# A reply that hits the token limit is split in half this many times, into at most 8 parts.
MAX_SPLITS = 3


class OpenAIPolisher:
    name = "openai"

    def __init__(self, client: ChatClient, *, token_budget: int = 6000) -> None:
        self.client = client
        self.token_budget = token_budget

    def polish(
        self,
        utterances: Sequence[AttributedUtterance],
        *,
        on_event: Callable[[ProgressEvent], None] | None = None,
    ) -> tuple[AttributedUtterance, ...]:
        """Return the utterances. ``polished_text`` stays None where the reply was unusable."""

        del on_event
        polished: list[AttributedUtterance] = []
        for chunk in chunk_items(list(utterances), _render_utterance, self.token_budget):
            texts = self._polish_chunk(chunk, MAX_SPLITS)
            polished += [
                replace(item, polished_text=text) for item, text in zip(chunk, texts, strict=True)
            ]
        return tuple(polished)

    def _polish_chunk(
        self, chunk: Sequence[AttributedUtterance], splits: int
    ) -> Sequence[str | None]:
        for _ in range(ATTEMPTS):
            try:
                reply = self.client.complete(system=POLISH_SYSTEM, user=_payload(chunk))
            except LlmTruncated:
                if len(chunk) == 1 or splits == 0:
                    break
                half = len(chunk) // 2
                return [
                    *self._polish_chunk(chunk[:half], splits - 1),
                    *self._polish_chunk(chunk[half:], splits - 1),
                ]
            texts = _accepted_texts(extract_json_object(reply), chunk)
            if texts is not None:
                return texts
        return [None] * len(chunk)


def _accepted_texts(
    data: dict[str, object], chunk: Sequence[AttributedUtterance]
) -> list[str | None] | None:
    """Match the reply to the batch, or return None when its numbering is not reliable.

    One index that is out of range, repeated, or not an integer means that the
    model did not follow the numbering, so its other lines may belong to someone
    else too. The whole batch is then refused, as it is when most of its texts seem
    to belong to other lines. A row that is only missing, has no text, or looks
    misplaced affects just its own utterance.
    """

    rows = data.get("utterances")
    if not isinstance(rows, list):
        return None
    texts: list[str | None] = [None] * len(chunk)
    seen: set[int] = set()
    for row in rows:
        index = row.get("index") if isinstance(row, dict) else None
        if type(index) is not int or not 0 <= index < len(chunk) or index in seen:
            return None
        seen.add(index)
        text = row.get("text")
        if isinstance(text, str):
            line = one_line(text)
            if any(char.isprintable() and not char.isspace() for char in line):
                texts[index] = line
    misplaced = misplaced_rows([item.text for item in chunk], texts, first_missing=0 not in seen)
    if 2 * len(misplaced) > sum(text is not None for text in texts):
        return None
    return [None if index in misplaced else text for index, text in enumerate(texts)]


class IdentityPolisher:
    """Leave the ASR text alone when polishing is turned off."""

    name = "identity"

    def __init__(self, *, reason: str) -> None:
        self.reason = reason

    def polish(
        self,
        utterances: Sequence[AttributedUtterance],
        *,
        on_event: Callable[[ProgressEvent], None] | None = None,
    ) -> tuple[AttributedUtterance, ...]:
        del on_event
        return tuple(utterances)


def _render_utterance(utterance: AttributedUtterance) -> str:
    """Estimate one JSON row, which is what the request actually sends."""

    return json.dumps(
        {
            "index": 0,
            "speaker": utterance.speaker_id,
            "start": round(utterance.start, 2),
            "text": utterance.text,
        },
        ensure_ascii=False,
    )


def _payload(utterances: Sequence[AttributedUtterance]) -> str:
    rows = [
        {
            "index": index,
            "speaker": utterance.speaker_id,
            "start": round(utterance.start, 2),
            "text": utterance.text,
        }
        for index, utterance in enumerate(utterances)
    ]
    return json.dumps({"utterances": rows}, ensure_ascii=False)
