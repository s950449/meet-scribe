"""Keep speech, model output, titles, and names from acting as Markdown.

Only characters that would change the structure or load something are escaped.
Chinese and ordinary punctuation stay as they are.
"""

from __future__ import annotations

import re

from meetscribe.text import one_line

_INLINE = re.compile(
    r"""
    # A URL up to the next space, as GitHub reads it: a backslash in there would join the address.
    # After "[" comes an IPv6 address, which GitHub does not link.
    (?P<url>(?<![A-Za-z])(?i:(?:https?|ftp)://(?!\[)|www\.)[^ \t]*)
    | (?P<backslash>\\(?=[!-/:-@\[-`{-~]|$))   # would escape the next character
    | (?P<char>[`*~|\[])                     # code, emphasis, strike, tables, links, images
    | (?P<underscore>(?<![^\W_])_|_(?![^\W_]))  # but not inside a word: grpc_checkout
    | (?P<tag><(?=[A-Za-z/!?]))              # HTML and <https://...>; "a < b" stays
    | (?P<entity>&(?=\#?\w+;))
    """,
    re.VERBOSE,
)
_IN_URL = re.compile(r"[`*~|<\[\]\\]|(?<![^\W_])_|_(?![^\W_])")
_ENTITY = re.compile(r"&(?=#?\w+;)")
# Headings, quotes, lists, rules, underlined headings, and table rules.
_LINE_START = re.compile(r"[#>]|[-+](?:\s|$|-)|=+$|:-")
_NUMBERED = re.compile(r"\d{1,9}[.)](?:\s|$)")


def escape_line(text: str) -> str:
    """One line of literal text, safe at the start of a line or inside one."""

    line = _INLINE.sub(_replacement, one_line(text)).strip()
    if _NUMBERED.match(line):
        return re.sub(r"^(\d+)", r"\1\\", line)
    if _LINE_START.match(line):
        return "\\" + line
    return line


def escape_lines(text: str) -> str:
    """Like escape_line, but line breaks and blank lines are kept."""

    return "\n".join(escape_line(line) for line in text.splitlines()).strip()


def _replacement(match: re.Match[str]) -> str:
    if match.lastgroup == "url":
        # A backslash would become part of the address; a percent code means the same character.
        url = _IN_URL.sub(lambda found: f"%{ord(found.group()):02X}", match.group())
        return _ENTITY.sub("&amp;", url)
    # Not every Markdown renderer knows "\<", but all know the entity.
    return {"tag": "&lt;", "entity": "&amp;"}.get(match.lastgroup or "", "\\" + match.group())
