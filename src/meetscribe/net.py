"""Rules for ASR, LLM, webhook, and Slack requests: no redirects, no proxy for loopback.

Model downloads by third-party libraries do not go through this module.

A redirect could hand a transcript, audio, or a secret header to another host,
or drop the body and still look like success. The user configures the final URL
instead. Loopback servers are always reached directly, whatever the proxy
environment says. Other hosts keep using it.
"""

from __future__ import annotations

import html
import ipaddress
import os
import re
import socket
import ssl
import urllib.error
import urllib.request
from http.client import HTTPException
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

INVALID_URL = "(invalid URL)"
# inet_aton may ignore text after whitespace, so only plain numbers reach it.
_NUMERIC_HOST = re.compile(r"[0-9a-fx.]+")


def is_loopback(url: str) -> bool:
    """True for localhost, 127.0.0.0/8, ::1, and the unspecified 0.0.0.0 and ::.

    Shorthand such as 127.1 or 0x7f000001 counts, because connecting accepts it.
    Names are not resolved.
    """

    try:
        host = (urlsplit(url).hostname or "").rstrip(".")
        if host == "localhost":
            return True
        address = _address(host)
    except (OSError, ValueError):
        return False
    address = getattr(address, "ipv4_mapped", None) or address
    return address.is_loopback or address.is_unspecified


def _address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        if not _NUMERIC_HOST.fullmatch(host):
            raise
        return ipaddress.IPv4Address(socket.inet_aton(host))


def display_url(url: str) -> str:
    """Scheme, host, and port only. Credentials, path, and query may be secrets."""

    try:
        parts = urlsplit(url.strip())
        host, port = parts.hostname, parts.port
    except ValueError:
        return INVALID_URL
    if not parts.scheme or not host:
        return INVALID_URL
    if ":" in host:
        host = f"[{host}]"
    return f"{parts.scheme}://{host}" + ("" if port is None else f":{port}")


def has_credentials(url: str) -> bool:
    return "@" in urlsplit(url).netloc


def failure_reason(exc: BaseException) -> str:
    """Error text that is safe to print. Parser errors quote the URL or a header."""

    if isinstance(exc, urllib.error.URLError):
        return str(exc.reason)
    if isinstance(exc, OSError | ImportError):
        return str(exc)
    return type(exc).__name__


def error_body(exc: urllib.error.HTTPError) -> str:
    """The error reply, or nothing when the reply is cut off."""

    try:
        return exc.read().decode("utf-8", "replace")
    except (OSError, HTTPException):
        return ""


def mask_url(text: str, url: str) -> str:
    """Hide the path, query, and credentials of a configured URL that a server repeats."""

    try:
        parts = urlsplit(url)
    except ValueError:
        return text
    path = parts.path.rstrip("/")
    # A version such as v1 is no secret on its own and may be part of a model name.
    segments = [item for item in path.split("/") if not re.fullmatch(r"v\d+", item)]
    values = [value for _, value in parse_qsl(parts.query)]
    pieces = {path, parts.query, parts.username, parts.password, *segments, *values}
    plain = {form for piece in pieces if piece for form in (piece, unquote(piece))}
    # Servers repeat the URL inside HTML or JSON, which escape it.
    forms = plain | {html.escape(form) for form in plain}
    forms |= {form.replace("/", "\\/") for form in forms}
    for form in sorted(forms, key=len, reverse=True):
        pattern = re.escape(form)
        if len(form) < 8:  # Short text could be part of an ordinary word.
            pattern = (r"\b" if form[0].isalnum() else "") + pattern
            pattern += r"\b" if form[-1].isalnum() else ""
        text = re.sub(pattern, "…", text, flags=re.IGNORECASE)
    return text


def is_redirect(status: int) -> bool:
    return 300 <= status < 400


def redirect_message(status: int, setting: str) -> str:
    """Leaves out the URL, the Location header, and the body: each may hold a secret."""

    return (
        f"answered with a redirect (HTTP {status}), which meetscribe does not follow. "
        f"Set {setting} to the final URL"
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Let every 3xx reach the default handler, which raises HTTPError."""

    def http_error_302(self, req: Any, fp: Any, code: Any, msg: Any, headers: Any) -> None:
        return None

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def open_url(request: urllib.request.Request, *, timeout: float) -> Any:
    """``urlopen`` with the rules above. A 3xx raises ``HTTPError``.

    urllib would look up ``user:password@host`` as a host name, so it is refused.
    """

    if has_credentials(request.full_url):
        raise urllib.error.URLError("the URL must not contain a user name or password")
    handlers: list[urllib.request.BaseHandler] = [_NoRedirect()]
    if is_loopback(request.full_url):
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers).open(request, timeout=timeout)


def openai_http_options(base_url: str) -> dict[str, Any]:
    """The same rules as keyword arguments for ``openai.DefaultHttpxClient``."""

    options: dict[str, Any] = {"follow_redirects": False}
    if is_loopback(base_url):
        options["trust_env"] = False
        # trust_env also covers the custom CA variables; honor them in the SDK's order.
        if cafile := os.environ.get("SSL_CERT_FILE"):
            options["verify"] = ssl.create_default_context(cafile=cafile)
        elif capath := os.environ.get("SSL_CERT_DIR"):
            options["verify"] = ssl.create_default_context(capath=capath)
    return options
