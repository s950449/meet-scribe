"""Notice polished text that belongs to another line of the batch.

A model can count from 1, or merge or split a line and keep counting. Each index
is then valid, but the words land on another speaker. So every returned text is
compared with its own raw line and with the lines around it. When in doubt the
raw text is kept: that is a missed improvement, not a false quote.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from meetscribe.fidelity import line_tokens, script

# How many lines away a text may come from.
REACH = 3
# A row next to a misplaced one is trusted only if it fits its own line better by this much.
CLEAR_LEAD = 0.3
# A row that holds this share of a neighbour's words, beyond its own, has swallowed that line.
MERGED_SHARE = 0.5


def misplaced_rows(
    raw: Sequence[str], texts: Sequence[str | None], *, first_missing: bool
) -> set[int]:
    """Indexes of texts that may belong to another line.

    ``first_missing`` says that the reply has no row 0, as when it counts from 1.
    A text that fits the previous line just as well is then doubtful too.
    """

    sources = [line_tokens(line) for line in raw]
    leads: dict[int, float] = {}
    doubtful: set[int] = set()
    unrelated: set[int] = set()
    for index, text in enumerate(texts):
        if text is None:
            continue
        tokens = line_tokens(text)
        own = _resemblance(sources[index], tokens)
        others = {
            other: _resemblance(sources[other], tokens)
            for other in range(max(0, index - REACH), min(len(raw), index + REACH + 1))
            if other != index
        }
        leads[index] = own - max(others.values(), default=0.0)
        if own == 0 and sources[index]:
            unrelated.add(index)  # Refused, but not a sign that the lines around it moved.
        if (
            leads[index] < 0
            or (first_missing and own <= others.get(index - 1, 0.0))
            or any(
                _holds_too(sources[index], sources[other], tokens)
                for other in (index - 1, index + 1)
                if other in others
            )
        ):
            doubtful.add(index)
    pending = list(doubtful)
    while pending:
        index = pending.pop()
        for other in (index - 1, index + 1):
            if other not in doubtful and leads.get(other, CLEAR_LEAD) < CLEAR_LEAD:
                doubtful.add(other)
                pending.append(other)
    return doubtful | unrelated


def _holds_too(own: Counter[str], other: Counter[str], polished: Counter[str]) -> bool:
    """Whether the words that are not from the own line are mostly those of the other line."""

    extra = polished - own
    found = (extra & other).total()
    # Traditional characters that the own line's Simplified ones do not account for.
    converted = _count(extra - other, "traditional") - _count(own - polished, "simplified")
    found += max(0, min(converted, _count(other - extra, "simplified")))
    return found >= MERGED_SHARE * max(1, other.total())


def _count(words: Counter[str], wanted: str) -> int:
    return sum(count for word, count in words.items() if script(word) == wanted)


def _resemblance(raw: Counter[str], polished: Counter[str]) -> float:
    """Share of words in common, from 0 to 1.

    A Simplified character left over on one side and a Traditional one on the
    other may be the same word, so such a pair counts half.
    """

    shared = float((raw & polished).total())
    simplified = _count(raw - polished, "simplified")
    shared += min(simplified, _count(polished - raw, "traditional")) / 2
    return 2 * shared / max(1, raw.total() + polished.total())
