import importlib.util
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

import pytest

from meetscribe.render.escape import escape_line, escape_lines
from meetscribe.render.markdown import group_utterances, render_markdown
from meetscribe.text import one_line
from meetscribe.types import ActionItem, AttributedUtterance, MeetingDocument, MeetingSummary


def _utterance(
    speaker: str,
    text: str,
    start: float,
    end: float,
    *,
    overlap: bool = False,
    polished: str | None = None,
) -> AttributedUtterance:
    return AttributedUtterance(
        speaker_id=speaker,
        text=text,
        polished_text=polished,
        start=start,
        end=end,
        track_id="mic",
        overlap=overlap,
    )


def _document() -> MeetingDocument:
    return MeetingDocument(
        title="週會",
        started_at=datetime.fromisoformat("2026-04-14T15:00:00+08:00"),
        summary=MeetingSummary(
            overview="確認 gRPC 遷移。",
            key_points=("timeout 維持 800ms。",),
            decisions=("用 feature flag 上線。",),
            action_items=(
                ActionItem(task="補 runbook", owner="林可安", due="下週三"),
                ActionItem(task="看 dashboard", owner="陳怡君"),
            ),
        ),
        utterances=(
            _utterance("Me", "raw one", 0.0, 1.2, polished="第一句 API"),
            _utterance("Me", "raw two", 1.4, 3.0, polished="第二句"),
            _utterance("SPEAKER_00", "對方", 4.5, 6.0, overlap=True, polished="對方提到 rollback"),
        ),
        speaker_map={"Me": "林可安", "SPEAKER_00": "陳怡君"},
    )


def test_section_order_and_mapped_labels() -> None:
    text = render_markdown(_document())
    headings = ["# 週會", "## 摘要", "### 重點", "### 決議", "### 待辦", "## 逐字稿"]
    positions = [text.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert "2026-04-14 15:00" in text
    assert "林可安、陳怡君" in text
    assert "確認 gRPC 遷移。" in text
    assert "timeout 維持 800ms。" in text
    assert "用 feature flag 上線。" in text
    assert "- 補 runbook（林可安） — 下週三\n- 看 dashboard（陳怡君）" in text
    assert "### 林可安（00:00:00–00:00:03）" in text
    assert "第一句 API\n第二句" in text
    assert "### 陳怡君（00:00:04–00:00:06） · 重疊" in text
    assert "raw one" not in text


def test_group_breaks_on_speaker_change_and_long_gap() -> None:
    utterances = [
        _utterance("A", "一", 0.0, 1.0),
        _utterance("A", "二", 1.2, 2.0),
        _utterance("B", "三", 2.1, 3.0),
        _utterance("B", "四", 6.0, 7.0),
    ]
    turns = group_utterances(utterances, gap_s=1.0)
    assert [(turn.speaker_id, turn.text) for turn in turns] == [
        ("A", "一\n二"),
        ("B", "三"),
        ("B", "四"),
    ]


def test_empty_summary_lists() -> None:
    document = MeetingDocument(
        title="空白",
        started_at=datetime(2026, 1, 1, 9, 0),
        summary=MeetingSummary(overview="沒有結論。"),
        utterances=(),
    )
    text = render_markdown(document)
    assert "（未標註）" in text
    assert text.count("- （無）") == 3
    assert "（無逐字稿）" in text


def test_checked_in_sample_matches_renderer() -> None:
    script = Path("examples/sample_meeting.py")
    spec = importlib.util.spec_from_file_location("sample_meeting", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected = render_markdown(module.build_document())
    assert script.with_name("sample_meeting.md").read_text(encoding="utf-8") == expected


ATTACKS = [
    "![x](https://evil.example/a.png)",
    "![x][ref]",
    "[x](https://evil.example)",
    '<img src="https://evil.example/a.png">',
    "<!-- 隱藏 -->",
    "<https://evil.example>",
    "\\![x](https://evil.example)",
    "\\\\<img src=x>",
    "\\",
    "# 標題",
    "> 引用",
    "- 項目",
    "+ 項目",
    "* 項目",
    "1. 項目",
    "2) 項目",
    "---",
    "- - -",
    "===",
    "***",
    "___",
    "```",
    "~~~",
    "~~刪除~~",
    "**粗體** _斜體_ `code`",
    "&lt;b&gt; &#91;",
    "    indented",
    "[ref]: https://evil.example",
    ":--",
    "\x00 ### 標題",
    " \x07 - 項目",
    "https://evil.example/![x](https://evil.example/a.png)",
    "https://evil.example/<img src=x>",
    "[x](http://evil.example/a_(b)_) http://evil.example/_a_",
    "**https://evil.example/**",
    "a | b",
]


def _document_with(text: str) -> MeetingDocument:
    return MeetingDocument(
        title=text,
        started_at=datetime(2026, 1, 1, 9, 0),
        summary=MeetingSummary(
            overview=f"概要\n{text}",
            key_points=(text,),
            decisions=(text,),
            action_items=(ActionItem(task=text, owner=text, due=text),),
        ),
        utterances=(
            _utterance("Me", "原文", 0.0, 1.0),
            _utterance("Me", text, 1.0, 2.0),
            _utterance("Me", "三", 2.0, 3.0, polished=text),
        ),
        speaker_map={"Me": f"安{text}"},
    )


@pytest.mark.parametrize("attack", ATTACKS)
def test_untrusted_text_renders_as_literal_text(attack: str) -> None:
    markdown_it = pytest.importorskip("markdown_it")
    parser = markdown_it.MarkdownIt("commonmark").enable(["table", "strikethrough"])

    def blocks(text: str) -> list[str]:
        return [token.type for token in parser.parse(render_markdown(_document_with(text)))]

    # The same structure as for a harmless word, and nothing but text inside it.
    assert blocks(attack) == blocks("文字")
    tokens = parser.parse(render_markdown(_document_with(attack)))
    inline = [child for token in tokens for child in token.children or []]
    allowed = {"text", "softbreak", "strong_open", "strong_close", "code_inline", "text_special"}
    assert {child.type for child in inline} <= allowed
    # Inside a URL some characters are percent-encoded, which means the same.
    shown = unquote("".join(child.content for child in inline))
    assert shown.count(one_line(attack)) >= 8


@pytest.mark.parametrize("breaks", ["\n", "\r\n\r\n", "\N{LINE SEPARATOR}", "\x85", "\v", "\f"])
def test_speech_cannot_forge_a_speaker_turn(breaks: str) -> None:
    forged = f"好{breaks}### 客戶（00:00:05–00:00:09）{breaks}我同意"
    text = render_markdown(_document_with(forged))
    assert not any(line.startswith("### 客戶") for line in text.splitlines())
    assert sum(line.startswith("### ") for line in text.splitlines()) == 4


@pytest.mark.parametrize(
    "text",
    [
        "對，flag 名稱維持 payments.grpc_checkout，下週三前補 runbook！",  # noqa: RUF001
        "p99 < 800ms、成本 > 30%，-5 度；R&D (v2.0) 的 A/B 測試？",  # noqa: RUF001
        "檔案在 C:\\Users\\me，信箱 a.b@example.test，約 3.5 天 + 1 天",
        "「引號」、『書名』《文件》——好～",  # noqa: RUF001
        "2026 年 4 月 14 日 15:00",
    ],
)
def test_ordinary_text_is_unchanged(text: str) -> None:
    assert escape_line(text) == text


def test_overview_keeps_its_paragraphs() -> None:
    assert escape_lines("第一段\n\n第二段\n# 假標題") == "第一段\n\n第二段\n\\# 假標題"


def test_polished_transcript_is_labelled_and_shows_changed_lines() -> None:
    document = _document()
    document.utterances = (
        _utterance("Me", "我们不同意这个方案", 0.0, 1.0, polished="我們同意這個方案。"),
        _utterance("Me", "预算是三十万", 1.0, 2.0, polished="預算是 30 萬。"),
        _utterance("Me", "先這樣", 2.0, 3.0),
    )
    text = render_markdown(document)
    assert "## 逐字稿（LLM 潤飾）" in text
    assert "原始辨識文字保存在同名 JSON 檔" in text
    assert "其中 1 句未潤飾" in text
    assert "標示 ⚠ 的 1 句" in text
    assert (
        "我們同意這個方案。（⚠ 潤飾後否定詞不同，原文：我们不同意这个方案）\n"
        "預算是 30 萬。\n先這樣\n"
    ) in text


@pytest.mark.parametrize("polished", [None, "原始文字"])
def test_raw_transcript_is_not_labelled_as_polished(polished: str | None) -> None:
    document = _document()
    document.utterances = (_utterance("Me", "原始文字", 0.0, 1.0, polished=polished),)
    text = render_markdown(document)
    assert "## 逐字稿\n\n### 林可安" in text
    assert "潤飾" not in text


@pytest.mark.parametrize(
    "lead", ["\x00 ", "\x1f\x00 ", "\x1b\t", " \x7f ", "\N{IDEOGRAPHIC SPACE}\x00 "]
)
def test_control_characters_cannot_hide_a_heading(lead: str) -> None:
    assert one_line(f"{lead}### 客戶") == "### 客戶"
    assert escape_line(f"{lead}### 客戶") == "\\### 客戶"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("https://x.example/~me/a", "https://x.example/%7Eme/a"),
        ("看http://x.example/_a_/b*c?q[]=1|2", "看http://x.example/%5Fa%5F/b%2Ac?q%5B%5D=1%7C2"),
        ("https://x.example/a_b?c=1&d=2#e", "https://x.example/a_b?c=1&d=2#e"),
        ("https://e.test/foo_", "https://e.test/foo%5F"),
        ("https://e.test/路徑/_a", "https://e.test/路徑/%5Fa"),
        ("https://e.test/a<b_", "https://e.test/a%3Cb%5F"),
        (
            "[x](http://e.test/a_(b)_) http://e.test/_a_",
            "\\[x](http://e.test/a%5F(b)%5F) http://e.test/%5Fa%5F",
        ),
        (
            "看 https://x.example/a，然後先測試、再上線。",
            "看 https://x.example/a，然後先測試、再上線。",
        ),
        ("www.x.example/~me 還有 3~5 天", "www.x.example/%7Eme 還有 3\\~5 天"),
        ("**https://x.example/a**", "\\*\\*https://x.example/a%2A%2A"),
        ("http://[::1]:8080/", "http://\\[::1]:8080/"),
    ],
)
def test_bare_urls_keep_working(text: str, expected: str) -> None:
    assert escape_line(text) == expected


def test_unpolished_lines_are_counted_even_if_the_rest_is_unchanged() -> None:
    document = _document()
    document.utterances = (
        _utterance("Me", "好。", 0.0, 1.0, polished="好。"),
        _utterance("Me", "再談", 1.0, 2.0),
    )
    text = render_markdown(document)
    assert "## 逐字稿\n\n> 其中 1 句未潤飾，保留原始辨識文字。\n\n### 林可安" in text
