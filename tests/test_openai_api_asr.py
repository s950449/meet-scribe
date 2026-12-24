from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from meetscribe.asr.openai_api import OpenAIApiWhisperAsr, parse_verbose_json
from meetscribe.config import AppConfig, apply_overrides
from meetscribe.errors import MeetscribeError
from meetscribe.registry import build_registry

LOCALAI_PAYLOAD = {
    "segments": [
        {"id": 0, "start": 0, "end": 6.98, "text": " 歡迎參加專案會議。", "tokens": [1]},
        {"id": 1, "start": 6.98, "end": 9.5, "text": "API 已經可以測試。"},
        {"id": 2, "start": 9.5, "end": 9.5, "text": "  "},
    ],
    "text": "歡迎參加專案會議。API 已經可以測試。",
    "language": "zh",
    "duration": 9.5,
}


def test_parse_verbose_json_keeps_segments_in_seconds() -> None:
    segments = parse_verbose_json(LOCALAI_PAYLOAD, "mic", "zh")
    assert [(s.text, s.start, s.end) for s in segments] == [
        ("歡迎參加專案會議。", 0.0, 6.98),
        ("API 已經可以測試。", 6.98, 9.5),
    ]
    assert all(s.track_id == "mic" and s.language == "zh" for s in segments)


def test_parse_verbose_json_falls_back_to_text() -> None:
    segments = parse_verbose_json({"text": "只有全文", "duration": 3.2}, "system")
    assert [(s.text, s.start, s.end) for s in segments] == [("只有全文", 0.0, 3.2)]
    for silence in ({"text": ""}, {"segments": []}, {"segments": [], "text": " "}):
        assert parse_verbose_json(silence, "system") == []


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "neither segments nor text"),
        ({"segments": None, "text": None}, "neither segments nor text"),
        ({"error": {"message": "model not loaded"}}, "model not loaded"),
        ({"segments": ["x"]}, "without text"),
        ({"segments": [{"start": 0, "end": 1}]}, "without text"),
        ({"segments": [{"text": "好", "start": float("nan"), "end": 1}]}, "Invalid time"),
        ({"segments": [{"text": "好", "start": 0, "end": float("inf")}]}, "Invalid time"),
        ({"segments": [{"text": "好", "start": 0, "end": 10**400}]}, "Invalid time"),
        ({"segments": [{"text": "好", "start": 0, "end": "soon"}]}, "Invalid time"),
        ({"text": "好", "duration": 1e300}, "Invalid time"),
    ],
)
def test_unusable_reply_is_an_error_not_an_empty_transcript(payload, message) -> None:
    with pytest.raises(MeetscribeError, match=message):
        parse_verbose_json(payload, "mic")


def test_server_error_text_does_not_repeat_url_credentials(tmp_path: Path) -> None:
    url = "http://user:FAKEPASS@127.0.0.1:9/v1"
    asr = OpenAIApiWhisperAsr(
        model="m", server_url=url, poster=lambda *args: {"error": f"no model at {url}"}
    )
    with pytest.raises(MeetscribeError, match="no model") as caught:
        asr.transcribe(tmp_path / "mic.wav", track_id="mic")
    assert "FAKEPASS" not in str(caught.value)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b'{"text": "\xff"}', None),
        (b'{"a":' * 100_000, None),
        (b'{"text": "a\\ud800"}', "a\N{REPLACEMENT CHARACTER}"),
    ],
    ids=["bad-utf8", "deep", "surrogate"],
)
def test_malformed_http_reply(tmp_path: Path, body: bytes, expected: str | None) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    audio = tmp_path / "mic.wav"
    audio.write_bytes(b"RIFF")
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        asr = OpenAIApiWhisperAsr(model="m", server_url=f"http://127.0.0.1:{server.server_port}/v1")
        if expected is None:
            with pytest.raises(MeetscribeError, match="non-JSON"):
                asr.transcribe(audio, track_id="mic")
        else:
            assert asr.transcribe(audio, track_id="mic")[0].text == expected
    finally:
        server.shutdown()
        server.server_close()


def test_transcribe_posts_model_language_and_prompt(tmp_path: Path) -> None:
    audio = tmp_path / "mic.wav"
    audio.write_bytes(b"RIFF")
    calls: list[tuple[str, dict[str, str], Path]] = []

    def poster(url: str, fields: dict[str, str], path: Path, timeout: float) -> dict[str, Any]:
        calls.append((url, fields, path))
        return LOCALAI_PAYLOAD

    asr = OpenAIApiWhisperAsr(
        model="breeze-asr-25",
        language="zh",
        server_url="http://127.0.0.1:8080/v1/",
        poster=poster,
    )
    segments = asr.transcribe(audio, track_id="mic")
    assert len(segments) == 2
    url, fields, path = calls[0]
    assert url == "http://127.0.0.1:8080/v1/audio/transcriptions"
    assert fields["model"] == "breeze-asr-25"
    assert fields["language"] == "zh"
    assert fields["response_format"] == "verbose_json"
    assert path == audio

    asr.transcribe(audio, track_id="mic", language=None)
    asr_auto = OpenAIApiWhisperAsr(model="m", language="auto", poster=poster)
    asr_auto.transcribe(audio, track_id="mic")
    assert "language" not in calls[-1][1]


def test_registry_builds_openai_api_from_config() -> None:
    config = apply_overrides(
        AppConfig(),
        {
            "asr_backend": "openai-api",
            "asr_model": "breeze-asr-25",
            "asr_server_url": "http://127.0.0.1:9000/v1",
        },
    )
    asr = build_registry().create("asr", "openai-api", config)
    assert isinstance(asr, OpenAIApiWhisperAsr)
    assert asr.model == "breeze-asr-25"
    assert asr.server_url == "http://127.0.0.1:9000/v1"
