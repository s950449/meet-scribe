"""OpenAI-compatible chat client and a small JSON extractor."""

from __future__ import annotations

import json
import re
from typing import Protocol

from meetscribe.errors import LlmError
from meetscribe.net import (
    display_url,
    failure_reason,
    is_redirect,
    mask_url,
    openai_http_options,
    redirect_message,
)


class ChatClient(Protocol):
    def complete(self, *, system: str, user: str) -> str:
        """Return the assistant message text."""


class OpenAIChatClient:
    """Chat completions against any server that speaks the OpenAI protocol.

    ``base_url`` is the server root that already includes ``/v1``. Apple
    Silicon defaults to oMLX at ``http://127.0.0.1:8000/v1``. Other machines
    default to llama.cpp's llama-server at ``http://127.0.0.1:8080/v1``.
    llama-server does not check a key. oMLX on a loopback bind can run
    without one; if you set an oMLX API key, put it in the environment
    variable. The client always sends a bearer, using the dummy value
    ``llama-server`` when that variable is unset. The key stays in memory.
    Thinking is turned off with ``chat_template_kwargs.enable_thinking``,
    and any leftover reasoning text is stripped.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 120.0,
        temperature: float | None = 1.0,
        top_p: float | None = 0.95,
        top_k: int | None = 64,
        min_p: float | None = 0.0,
        presence_penalty: float | None = None,
        local_extras: bool = True,
        max_retries: int = 0,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        # top_k, min_p, and chat_template_kwargs are llama.cpp/oMLX extensions.
        # Hosted APIs often reject unknown fields, so they are sent only locally.
        self.local_extras = local_extras
        self.max_retries = max_retries

    def complete(self, *, system: str, user: str) -> str:
        try:
            from openai import DefaultHttpxClient, OpenAI, OpenAIError
        except ImportError as exc:
            raise LlmError("The openai package is not installed. Reinstall meetscribe.") from exc
        request: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.temperature is not None:
            request["temperature"] = self.temperature
        if self.top_p is not None:
            request["top_p"] = self.top_p
        if self.presence_penalty is not None:
            request["presence_penalty"] = self.presence_penalty
        if self.local_extras:
            extra: dict[str, object] = {
                # oMLX and llama-server both honor this nested flag.
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if self.top_k is not None:
                extra["top_k"] = self.top_k
            if self.min_p is not None:
                extra["min_p"] = self.min_p
            request["extra_body"] = extra
        try:
            # DefaultHttpxClient keeps the SDK's own timeouts and connection limits.
            with DefaultHttpxClient(**openai_http_options(self.base_url)) as http_client:
                client = OpenAI(
                    base_url=self.base_url,
                    api_key=self.api_key,
                    timeout=self.timeout,
                    max_retries=self.max_retries,
                    http_client=http_client,
                )
                response = client.chat.completions.create(**request)  # type: ignore[call-overload]
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if isinstance(status, int) and is_redirect(status):
                raise LlmError(f"LLM server {redirect_message(status, '[llm].base_url')}.") from exc
            reason = str(exc) if isinstance(exc, OpenAIError) else failure_reason(exc)
            reason = mask_url(reason, self.base_url)
            raise LlmError(f"LLM request to {display_url(self.base_url)} failed: {reason}") from exc
        if not response.choices:
            raise LlmError("LLM returned no choices")
        return visible_completion(response.choices[0].message)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_GEMMA_THOUGHT = re.compile(r"<\|channel>thought\s*.*?<channel\|>\s*", re.DOTALL)
_THINK_TOKEN = re.compile(r"<\|think\|>\s*")


def strip_thinking(text: str) -> str:
    """Drop reasoning channels so JSON parsing sees only the answer.

    llama-server may leave Qwen ``<think>`` blocks or Gemma 4
    ``<|channel>thought`` blocks in ``message.content`` when reasoning is
    enabled. ``reasoning_content`` is ignored by the caller.
    """

    cleaned = _THINK_BLOCK.sub("", text)
    cleaned = _GEMMA_THOUGHT.sub("", cleaned)
    cleaned = _THINK_TOKEN.sub("", cleaned)
    cleaned = _strip_unclosed_think(cleaned)
    return cleaned.strip()


def _strip_unclosed_think(text: str) -> str:
    """Keep a JSON object when ``<think>`` is never closed.

    Braces inside the reasoning are skipped unless they decode as an object.
    The last object wins, which is the answer after the reasoning.
    """

    match = re.search(r"<think>", text, flags=re.IGNORECASE)
    if match is None:
        return text
    prefix = text[: match.start()]
    rest = text[match.end() :]
    decoder = json.JSONDecoder()
    found: str | None = None
    for index, char in enumerate(rest):
        if char != "{":
            continue
        try:
            value, end = decoder.raw_decode(rest[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            found = rest[index : index + end]
    if found is not None:
        return prefix + found
    return prefix


def visible_completion(message: object) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        content = "".join(parts)
    cleaned = strip_thinking(str(content or ""))
    if not cleaned:
        raise LlmError(
            "LLM returned no answer after stripping thinking output. "
            "The request already sends chat_template_kwargs.enable_thinking=false. "
            "On llama-server also pass --jinja --reasoning off. "
            "On oMLX, leave the model's Enable Thinking force lock off."
        )
    return cleaned


def extract_json_object(text: str) -> dict[str, object]:
    """Parse a JSON object, including fenced blocks and leading prose."""

    cleaned = text.strip()
    cleaned = _FENCE.sub("", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise LlmError("LLM response did not contain a JSON object") from None
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LlmError(f"LLM response was not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LlmError("LLM JSON response must be an object")
    return parsed
