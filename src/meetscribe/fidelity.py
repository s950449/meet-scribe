"""Point out polished lines that may no longer say what the speaker said.

This is a rough comparison, not a check of meaning. It reports four things:

* negation words were added or lost,
* a number was added, lost, or changed, also its minus sign or a unit such as ms,
* the line became much longer or much shorter,
* most of the original words are gone.

Punctuation, spacing, filler words, repeated words, and Chinese versus Arabic
numerals are ignored. A Simplified character is not compared, because its
Traditional form is a different character: it is one that GB 2312 has and Big5
lacks.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Fewer words than this change too easily to say anything about the wording.
MIN_WORDS = 8
# Polishing often drops a few words, but seldom adds them.
MIN_WORDS_LOST = 6
MIN_WORDS_ADDED = 4
MAX_LENGTH_RATIO = 1.6
MIN_KEPT = 0.5

_DIGITS = dict(
    zip("零〇一二兩两三四五六七八九", (0, 0, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9), strict=True)
)
_UNITS = {"十": 10, "百": 100, "千": 1000, "萬": 10**4, "万": 10**4, "億": 10**8, "亿": 10**8}
_D = "".join(_DIGITS)
_U = "".join(_UNITS)

_FILLER = re.compile(
    "[嗯呃啊喔哦噢欸誒诶唉哎哈嘛啦吧呢齁蛤]|那[個个]|[這这][個个]|就是[說说]?|然[後后]|"
    "的[話话]|基本上|其[實实]|[對对]不[對对]|[對对]"
)
_REPEAT = re.compile("([\u3400-\u9fff]{1,4}?)\\1+")
_WORD = re.compile(r"[a-z]+|[^\W\d_]")

# "是不是" and "有沒有" ask; the others contain a negation character without negating.
_NOT_NEGATION = re.compile(
    r"(\w)不\1|有[沒没]有|不[過过]|不好意思|差不多|不[錯错]|[沒没][錯错]|[沒没][關关][係系]|"
    r"[沒没][問问][題题]|不[論论管]|[無无][論论線线]|未[來来]|非常|除非|[能是可與与]否"
)
_NEGATION = re.compile(
    "[不沒没無无未非勿否]|(?<![特分個个類类級级識识區区差性判告辨派])[別别](?![人的處处針针緻致])"
)
_NEGATION_EN = re.compile(
    r"\b(?:not?|never|without|cannot|dont|cant|wont|nobody|nothing|none|neither|nor|nowhere)\b|n't\b"
)

_NUMBER = re.compile(rf"(\d{{1,15}})(?:\.(\d{{1,15}}))?\s*([百千萬万億亿]*)|[{_D}十][{_D}{_U}]*")
# 一點五億 is one number, 1.5億. Without a unit the point may also tell the time (三點五分).
_SPOKEN_DECIMAL = re.compile(rf"([{_D}])[點点]([{_D}]{{1,4}})([萬万億亿])")
_NUMERAL = re.compile(rf"[\d{_D}{_U}]")


_NEGATIVE = re.compile(rf"(?:(?<![0-9a-z\u3400-\u9fff-])-|[負负]|零下)(?=[\d{_D}十])")
# Only units that are easily confused. A side that names no unit is not compared.
_UNIT = re.compile(
    rf"(?<=[\d{_D}{_U}])\s*(毫秒|秒|分[鐘钟]|小[時时]|(?:ms|us|ns|s|kb|mb|gb|tb)(?![a-z]))"
)
_UNIT_NAMES = {"毫秒": "ms", "秒": "s", "分钟": "分鐘", "小时": "小時"}


def change_reasons(raw: str, polished: str) -> tuple[str, ...]:
    """Say why ``polished`` looks different in meaning, or return nothing."""

    before, after = _words(raw), _words(polished)
    if before and not any(char.isalnum() for char in polished):
        return ("整句被刪除",)
    reasons = []
    if _negations(raw) != _negations(polished):
        reasons.append("否定詞不同")
    if _numbers_differ(raw, polished):
        reasons.append("數字不同")
    short, long = sorted((len(before), len(after)))
    minimum = MIN_WORDS_ADDED if len(after) > len(before) else MIN_WORDS_LOST
    if long - short >= minimum and long > short * MAX_LENGTH_RATIO:
        reasons.append("長度差異大")
    comparable = [word for word in before if _encodable(word, "big5")]
    if len(comparable) >= MIN_WORDS:
        kept = (Counter(comparable) & Counter(after)).total()
        if kept < len(comparable) * MIN_KEPT:
            reasons.append("用字差異大")
    return tuple(reasons)


def line_tokens(text: str) -> Counter[str]:
    """Everything that tells one line from another: words, fillers, and numbers."""

    words = _WORD.findall(_REPEAT.sub(r"\1", _NUMERAL.sub(" ", _normal(text))))
    return Counter(words) + Counter(_numbers(text)[1])


def script(word: str) -> str | None:
    """Tell a character that only Simplified or only Traditional Chinese uses."""

    simplified, traditional = _encodable(word, "gb2312"), _encodable(word, "big5")
    if simplified == traditional:
        return None
    return "simplified" if simplified else "traditional"


def _normal(text: str) -> str:
    return (
        unicodedata.normalize("NFKC", text).lower().replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")
    )


def _words(text: str) -> list[str]:
    """Content words: one per CJK character or Latin word, without fillers and numbers."""

    text = _NUMERAL.sub(" ", _FILLER.sub(" ", _normal(text)))
    # Repeats are found across spaces and commas, as in "我們，我們".
    words = _WORD.findall(text)
    joined = "".join(f" {word} " if word.isascii() else word for word in words)
    return _WORD.findall(_REPEAT.sub(r"\1", joined))


def _encodable(word: str, codec: str) -> bool:
    try:
        word.encode(codec)
    except UnicodeEncodeError:
        return False
    return True


def _negations(text: str) -> int:
    text = _normal(text)
    chinese = _NOT_NEGATION.sub(" ", _REPEAT.sub(r"\1", re.sub(r"[\W_]+", "", text)))
    return len(_NEGATION.findall(chinese)) + len(_NEGATION_EN.findall(text))


def _numbers_differ(raw: str, polished: str) -> bool:
    before, before_any = _numbers(raw)
    after, after_any = _numbers(polished)
    units, new_units = _units(raw), _units(polished)
    return (
        not (before <= after_any and after <= before_any)
        or bool(_NEGATIVE.search(_normal(raw))) != bool(_NEGATIVE.search(_normal(polished)))
        or not (units <= new_units or new_units <= units)
    )


def _units(text: str) -> set[str]:
    return {_UNIT_NAMES.get(unit, unit) for unit in _UNIT.findall(_normal(text))}


def _numbers(text: str) -> tuple[set[str], set[str]]:
    """Numbers that must appear on the other side, and all that may match one there.

    ``一`` is only in the second set, because it is mostly not a number (一下, 一起).
    So is a pair such as ``三四``, which can be 34 or "three or four".
    """

    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", _normal(text))
    text = text.replace("百分之百", "100")
    text = text.replace("零下", "")
    text = re.sub("十分(?![鐘钟之])", "", text)
    text = _SPOKEN_DECIMAL.sub(lambda m: f"{_arabic(m[1])}.{_arabic(m[2])}{m[3]}", text)
    text = re.sub(rf"(?<=[\d{_D}十])\s*[點点]半", "點30", text)
    text = re.sub(rf"(?<=[\d{_D}十])\s*[個个]半", "點5", text)
    text = re.sub("半[個个]?(?=小[時时]|[鐘钟][頭头])", "30", text)
    afternoon = re.search("下午|晚上|傍晚", text) is not None
    strict: set[str] = set()
    loose: set[str] = set()
    for match in _NUMBER.finditer(text):
        whole, fraction, units = match.groups()
        token = match.group()
        if whole is not None:
            if units:
                value = float(f"{whole}.{fraction or 0}")
                for unit in units[:3]:
                    value *= _UNITS[unit]
                strict.add(str(round(value)))
                continue
            loose |= {whole, str(int(whole))}
            if text[match.end() : match.end() + 1] == ":" and 12 < int(whole) < 24:
                loose.add(str(int(whole) - 12))  # 14:00 may be 下午兩點.
            if whole != "00" or text[match.start() - 1 : match.start()] != ":":
                strict.add(str(int(whole)))
            if fraction:
                strict.add(fraction)
        elif any(char in _UNITS for char in token):
            parsed = _chinese_number(token)
            if parsed is not None:
                strict.add(str(parsed))
        elif token == "一":
            loose.add("1")
        elif len(token) <= 15:
            digits = _arabic(token)
            loose |= {digits, str(int(digits))}
            if len(digits) == 2 and int(digits[1]) == int(digits[0]) + 1:
                loose |= set(digits)
            else:
                strict.add(digits)
    loose |= strict
    if afternoon:
        loose |= {str(int(value) + 12) for value in loose if len(value) < 3 and int(value) < 12}
    return strict, loose


def _arabic(digits: str) -> str:
    return "".join(str(_DIGITS[char]) for char in digits)


def _chinese_number(token: str) -> int | None:
    if len(token) > 30:
        return None
    total = section = last_unit = 0
    pending: int | None = None
    for char in token:
        if char in _DIGITS:
            if pending:
                return None
            pending = _DIGITS[char]
            if pending == 0:
                last_unit = 0
            continue
        last_unit = _UNITS[char]
        if last_unit >= 10**4:
            section += pending or 0
            total += section * last_unit
            section = 0
        else:
            section += (pending or 1) * last_unit
        pending = None
    if pending:
        # 兩千五 is 2500 and 一百二 is 120, but 一百零二 is 102.
        section += pending * max(1, last_unit // 10)
    return total + section
