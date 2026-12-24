"""Redirect and proxy rules for every network caller, against loopback servers."""

from __future__ import annotations

import json
import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from meetscribe import slack
from meetscribe.asr.openai_api import OpenAIApiWhisperAsr
from meetscribe.cli import app
from meetscribe.config import AppConfig, PublishSettings
from meetscribe.errors import LlmError, MeetscribeError
from meetscribe.llm.client import OpenAIChatClient
from meetscribe.llm.profiles import fetch_model_ids
from meetscribe.net import display_url, is_loopback, mask_url, open_url, openai_http_options
from meetscribe.publish import pending, publish_note
from test_publish import _note

REPLY = {
    "text": "代理或轉址的回覆",
    "duration": 1.0,
    "data": [{"id": "served-model"}],
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "答案"}}
    ],
}


class Server:
    """Answers every request with REPLY, or with a redirect when location is set."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str], bytes]] = []
        self.status = 200
        self.location = ""
        self.raw = b""  # Sent instead of a proper reply.
        self.url = ""


@pytest.fixture
def serve() -> Iterator[Callable[[], Server]]:
    running: list[HTTPServer] = []

    def start() -> Server:
        state = Server()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                state.requests.append((self.path, dict(self.headers), body))
                if state.raw:
                    self.wfile.write(state.raw)
                    self.close_connection = True
                    return
                reply = json.dumps({**REPLY, "moved_to": state.location}).encode()
                self.send_response(state.status)
                if state.location:
                    self.send_header("Location", state.location)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            do_GET = do_POST

            def log_message(self, *args: object) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        running.append(server)
        state.url = f"http://127.0.0.1:{server.server_port}"
        return state

    yield start
    for server in running:
        server.shutdown()
        server.server_close()


@pytest.fixture(autouse=True)
def no_proxy_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)


def _webhook(base: str, tmp_path: Path) -> str:
    config = AppConfig(publish=PublishSettings(url=f"{base}/webhook/path-secret", timeout=5.0))
    outcome = publish_note(config, _note(tmp_path), outbox=tmp_path / "outbox")
    if not outcome.sent:
        raise MeetscribeError(outcome.error or "")
    return "sent"


def _asr(base: str, tmp_path: Path) -> str:
    audio = tmp_path / "mic.wav"
    audio.write_bytes(b"RIFF-audio")
    asr = OpenAIApiWhisperAsr(model="m", server_url=f"{base}/v1", timeout=5.0)
    return asr.transcribe(audio, track_id="mic")[0].text


def _models(base: str, tmp_path: Path) -> str:
    return (fetch_model_ids(f"{base}/v1", "sk-fake", timeout=5.0) or ["down"])[0]


def _chat(base: str, tmp_path: Path) -> str:
    client = OpenAIChatClient(base_url=f"{base}/v1", api_key="sk-fake", model="m", timeout=5.0)
    return client.complete(system="s", user="逐字稿")


CALLERS = pytest.mark.parametrize(
    ("call", "setting"),
    [
        (_webhook, "[publish].url"),
        (_asr, "[asr].server_url"),
        (_models, "[llm].base_url"),
        (_chat, "[llm].base_url"),
    ],
)


@CALLERS
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirect_is_an_error_and_never_followed(
    call, setting: str, status: int, serve, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("MEETSCRIBE_PUBLISH_TOKEN", "s3cret")
    target, origin = serve(), serve()
    origin.status = status
    origin.location = f"{target.url}/moved?token=location-secret"
    with pytest.raises(MeetscribeError) as caught:
        call(origin.url, tmp_path)
    message = str(caught.value)
    assert setting in message and str(status) in message and "final URL" in message
    assert "secret" not in message and "/moved" not in message
    assert len(origin.requests) == 1
    assert target.requests == []


def test_redirected_webhook_note_is_queued(serve, tmp_path: Path) -> None:
    origin = serve()
    origin.status, origin.location = 302, "http://127.0.0.1:9/"
    with pytest.raises(MeetscribeError):
        _webhook(origin.url, tmp_path)
    assert len(pending(tmp_path / "outbox")) == 1


def test_redirected_slack_call_does_not_forward_the_token(
    serve, tmp_path: Path, monkeypatch
) -> None:
    target, origin = serve(), serve()
    origin.status, origin.location = 302, f"{target.url}/moved-secret"
    monkeypatch.setattr(slack, "SLACK_API", f"{origin.url}/api")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    config = AppConfig(publish=PublishSettings(kind="slack", slack_targets=("C0123ABC",)))
    outcome = publish_note(config, _note(tmp_path), outbox=tmp_path / "outbox")
    assert not outcome.sent and outcome.queued is not None
    assert "redirect" in (outcome.error or "") and "secret" not in (outcome.error or "")
    assert target.requests == []


def test_backends_reports_a_redirecting_llm_server(serve, monkeypatch) -> None:
    origin = serve()
    origin.status, origin.location = 302, "http://127.0.0.1:9/"
    monkeypatch.setenv("OPENAI_BASE_URL", f"{origin.url}/v1")
    result = CliRunner().invoke(app, ["backends", "--llm-provider", "llama-server"])
    assert result.exit_code == 0, result.output
    assert "redirect" in result.output


@CALLERS
def test_only_non_loopback_requests_use_the_proxy(
    call, setting: str, serve, tmp_path: Path, monkeypatch
) -> None:
    proxy, server = serve(), serve()
    monkeypatch.setenv("HTTP_PROXY", proxy.url)
    monkeypatch.setenv("http_proxy", proxy.url)

    call(server.url, tmp_path)
    call(server.url.replace("127.0.0.1", "localhost"), tmp_path)
    assert proxy.requests == []
    assert len(server.requests) == 2

    call("http://service.example.test", tmp_path)
    assert [path.split("/")[2] for path, _, _ in proxy.requests] == ["service.example.test"]
    assert len(server.requests) == 2


def test_loopback_llm_ignores_an_unsupported_proxy(serve, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:9")
    assert _chat(serve().url, tmp_path) == "答案"


def test_no_proxy_still_applies_to_other_hosts(serve, tmp_path: Path, monkeypatch) -> None:
    proxy = serve()
    monkeypatch.setenv("http_proxy", proxy.url)
    monkeypatch.setenv("no_proxy", "service.invalid")
    real = socket.getaddrinfo

    def lookup(host, *args, **kwargs):
        if host in ("service.invalid", b"service.invalid"):
            raise socket.gaierror("no DNS query from a test")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    assert _models("http://service.invalid", tmp_path) == "down"
    with pytest.raises(LlmError):
        _chat("http://service.invalid", tmp_path)
    assert proxy.requests == []


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:8080/v1", True),
        ("http://LOCALHOST./", True),
        ("http://127.0.0.1", True),
        ("http://127.9.8.7:1/x", True),
        ("https://[::1]:8443/v1", True),
        ("http://user:pw@127.0.0.1/", True),
        ("http://127.0.0.1.", True),
        ("http://127.1:8080/v1", True),
        ("http://127.0.1", True),
        ("http://2130706433/", True),
        ("http://0x7f000001/", True),
        ("http://0X7F.0.0.1/", True),
        ("http://0177.0.0.1/", True),
        ("http://0.0.0.0:8080/v1", True),
        ("http://0/", True),
        ("http://[::]:8080/v1", True),
        ("http://[::ffff:127.0.0.1]/", True),
        ("http://[::ffff:0.0.0.0]/", True),
        ("http://[::ffff:1.2.3.4]/", False),
        ("http://1.2.3.4/", False),
        ("http://16909060/", False),
        ("http://127.0.0.1 evil.example/", False),
        ("http://127.1 .evil.example/", False),
        ("http://127.0.0.1\x0bevil/", False),
        ("http://127.0.0.1.evil.example/", False),
        ("http://127.0.0.1@evil.example/", False),
        ("http://7f000001.example/", False),
        ("http://127.example/", False),
        ("http://localhost.example.test/", False),
        ("http://127.0.0.1.example.test/", False),
        ("http://127.0.0.1@example.test/", False),
        ("http://192.168.1.10/", False),
        ("http://[::1", False),
        ("", False),
    ],
)
def test_is_loopback(url: str, expected: bool) -> None:
    assert is_loopback(url) is expected


def test_openai_client_keeps_sdk_timeout_and_limits() -> None:
    from openai import DefaultHttpxClient

    for url in ("http://127.0.0.1:8080/v1", "https://llm.example.test/v1"):
        with (
            DefaultHttpxClient() as default,
            DefaultHttpxClient(**openai_http_options(url)) as client,
        ):
            assert client.timeout == default.timeout
            assert client.follow_redirects is False
            pools = [item._transport._pool for item in (client, default)]
            assert pools[0]._max_connections == pools[1]._max_connections
            assert pools[0]._max_keepalive_connections == pools[1]._max_keepalive_connections
            assert client.trust_env is (not is_loopback(url))


def test_loopback_openai_client_uses_custom_ca_in_sdk_order(monkeypatch) -> None:
    url = "https://127.0.0.1/v1"
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setattr("meetscribe.net.ssl.create_default_context", lambda **kwargs: kwargs)
    assert "verify" not in openai_http_options(url)
    monkeypatch.setenv("SSL_CERT_DIR", "/ca-dir")
    assert openai_http_options(url)["verify"] == {"capath": "/ca-dir"}
    monkeypatch.setenv("SSL_CERT_FILE", "/ca.pem")
    assert openai_http_options(url)["verify"] == {"cafile": "/ca.pem"}
    # Other hosts keep trust_env, so the SDK reads the variables itself.
    assert "verify" not in openai_http_options("https://llm.example.test/v1")


@CALLERS
@pytest.mark.parametrize("host", ["127.1", "2130706433", "0x7f000001", "0177.0.0.1"])
def test_numeric_loopback_spellings_bypass_the_proxy(
    call, setting: str, host: str, serve, tmp_path: Path, monkeypatch
) -> None:
    proxy, server = serve(), serve()
    monkeypatch.setenv("http_proxy", proxy.url)
    url = server.url.replace("127.0.0.1", host)
    if call is _chat and host.startswith("0177"):
        # The SDK's HTTP library refuses octal notation before it connects.
        with pytest.raises(LlmError):
            call(url, tmp_path)
        assert proxy.requests == []
        return
    call(url, tmp_path)
    assert proxy.requests == [] and len(server.requests) == 1


BROKEN_REPLIES = pytest.mark.parametrize(
    "raw",
    [
        b"garbage\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nshort",
        b"HTTP/1.1 500 Oops\r\nContent-Length: 100\r\n\r\nshort",
    ],
    ids=["bad-status-line", "incomplete", "incomplete-error"],
)


@CALLERS
@BROKEN_REPLIES
def test_broken_http_reply_is_a_clean_error(
    call, setting: str, raw: bytes, serve, tmp_path: Path
) -> None:
    server = serve()
    server.raw = raw
    if call is _models:
        assert call(server.url, tmp_path) == "down"
        return
    with pytest.raises(MeetscribeError):
        call(server.url, tmp_path)
    if call is _webhook:
        assert len(pending(tmp_path / "outbox")) == 1


@pytest.mark.parametrize("reply", ["broken", "missing-field"])
def test_broken_slack_reply_queues_the_note(reply: str, serve, tmp_path: Path, monkeypatch) -> None:
    server = serve()
    body = b'{"ok": true}'
    length = 100 if reply == "broken" else len(body)
    server.raw = f"HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\n".encode() + body
    monkeypatch.setattr(slack, "SLACK_API", f"{server.url}/api")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    config = AppConfig(publish=PublishSettings(kind="slack", slack_targets=("C0123ABC",)))
    outcome = publish_note(config, _note(tmp_path), outbox=tmp_path / "outbox")
    assert not outcome.sent and len(pending(tmp_path / "outbox")) == 1


@CALLERS
@pytest.mark.parametrize("base", ["http://user:pa55@127.0.0.1", "http://user:pa55@127.0.0.1:9"])
def test_url_credentials_never_reach_an_error(
    call, setting: str, base: str, tmp_path: Path
) -> None:
    if call is _models:
        assert call(base, tmp_path) == "down"
        return
    with pytest.raises(MeetscribeError) as caught:
        call(base, tmp_path)
    assert "pa55" not in str(caught.value) and "user:" not in str(caught.value)


def test_llm_url_with_credentials_still_works(serve, tmp_path: Path) -> None:
    server = serve()
    assert _chat(server.url.replace("http://", "http://user:pa55@"), tmp_path) == "答案"


def test_asr_progress_and_errors_show_only_the_server(tmp_path: Path) -> None:
    audio = tmp_path / "mic.wav"
    audio.write_bytes(b"RIFF")
    events: list = []
    asr = OpenAIApiWhisperAsr(model="m", server_url="http://127.0.0.1:9/key-secret?t=qs-secret")
    with pytest.raises(MeetscribeError) as caught:
        asr.transcribe(audio, track_id="mic", on_event=events.append)
    assert "http://127.0.0.1:9 failed" in str(caught.value)
    assert events[0].message == "POST http://127.0.0.1:9"
    assert "secret" not in str(caught.value) + str(events)


def test_llm_errors_and_backends_show_only_the_server(tmp_path: Path, monkeypatch) -> None:
    base = "http://user:pa55@127.0.0.1:9/v1?key=qs-secret"
    client = OpenAIChatClient(base_url=base, api_key="k", model="m", timeout=5.0)
    with pytest.raises(LlmError, match=r"http://127\.0\.0\.1:9 failed") as caught:
        client.complete(system="s", user="u")
    monkeypatch.setenv("OPENAI_BASE_URL", base)
    result = CliRunner().invoke(app, ["backends", "--llm-provider", "llama-server"])
    assert result.exit_code == 0 and "http://127.0.0.1:9" in result.output
    for text in (str(caught.value), result.output):
        assert "pa55" not in text and "qs-secret" not in text


def test_unparsable_llm_url_is_a_clean_error(tmp_path: Path) -> None:
    with pytest.raises(LlmError) as caught:
        _chat("http://user:s3cret/55@127.0.0.1", tmp_path)
    assert "s3cret" not in str(caught.value)


@pytest.mark.parametrize(
    "url",
    [
        "https://user:s3cret@YOUR-TEAM.app.n8n.cloud/s3cret?x=s3cret",
        "ftp://user:s3cret@host.example/s3cret",
        "s3cret-without-scheme",
        "http://user:s3cret/x@host.example/",
        "http://user:s3cret@host.example/hook",
        "http://[::1/s3cret",
    ],
)
def test_rejected_webhook_url_is_not_printed(url: str, tmp_path: Path) -> None:
    config = AppConfig(publish=PublishSettings(url=url))
    with pytest.raises(MeetscribeError, match=r"\[publish\]\.url") as caught:
        publish_note(config, _note(tmp_path), outbox=tmp_path / "outbox")
    assert "s3cret" not in str(caught.value)


def test_unreachable_webhook_hides_the_query(tmp_path: Path) -> None:
    config = AppConfig(publish=PublishSettings(url="http://127.0.0.1:9?token=s3cret"))
    outcome = publish_note(config, _note(tmp_path), outbox=tmp_path / "outbox")
    assert "http://127.0.0.1:9 unreachable" in (outcome.error or "")
    assert "s3cret" not in (outcome.error or "")


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        ("https://user:pw@Host.example:8443/path?q=1#f", "https://host.example:8443"),
        ("http://[::1]:8080/v1", "http://[::1]:8080"),
        ("http://localhost/v1", "http://localhost"),
        ("host.example/path", "(invalid URL)"),
        ("http://host:port/", "(invalid URL)"),
        ("", "(invalid URL)"),
    ],
)
def test_display_url(url: str, shown: str) -> None:
    assert display_url(url) == shown


def test_open_url_refuses_credentials_before_any_lookup(monkeypatch) -> None:
    lookups: list[object] = []
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: lookups.append(args))
    request = urllib.request.Request("http://user:pa55@host.example:9/")
    with pytest.raises(urllib.error.URLError, match="user name or password"):
        open_url(request, timeout=1.0)
    assert lookups == []


def test_webhook_error_leaves_out_the_reply(serve, tmp_path: Path) -> None:
    server = serve()
    server.raw = b'HTTP/1.1 404 No\r\n\r\n{"message": "webhook \\"path-secret\\" not registered"}'
    with pytest.raises(MeetscribeError) as caught:
        _webhook(server.url, tmp_path)
    assert str(caught.value) == "Webhook returned HTTP 404"


@pytest.mark.parametrize("call", [_asr, _chat])
def test_server_message_is_kept_without_the_configured_path(call, serve, tmp_path: Path) -> None:
    server = serve()
    # Padding puts the secret across the 500-character cut.
    body = "model not loaded; no route /path-secret/v1/audio " + "x" * 417 + " path-secret"
    reply = json.dumps({"error": {"message": body}}).encode()
    server.raw = b"HTTP/1.1 404 No\r\nContent-Type: application/json\r\n\r\n" + reply
    with pytest.raises(MeetscribeError) as caught:
        call(f"{server.url}/path-secret", tmp_path)
    assert "model not loaded; no route …/audio" in str(caught.value)
    assert "path-s" not in str(caught.value)


def test_non_json_asr_reply_is_masked(serve, tmp_path: Path) -> None:
    server = serve()
    server.raw = b"HTTP/1.1 200 OK\r\n\r\nwelcome to /path-secret/v1"
    with pytest.raises(MeetscribeError, match="non-JSON: welcome to …") as caught:
        _asr(f"{server.url}/path-secret", tmp_path)
    assert "path-secret" not in str(caught.value)


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("GET /a%20key/v1?t=q%26s&u=2", "GET …?…"),
        ("bad key 'a key'", "bad key '…'"),
        ("token q&s or q&amp;s", "token … or …"),
        (r"at \/a%20key\/v1", "at …"),
        ("login me with pw1", "login … with …"),
        ("some model whisper-v1 at 22", "some model whisper-v1 at 22"),
    ],
)
def test_mask_url(text: str, masked: str) -> None:
    assert mask_url(text, "http://me:pw1@host/a%20key/v1?t=q%26s&u=2") == masked
