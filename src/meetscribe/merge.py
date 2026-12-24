"""Assign a speaker to each ASR segment.

The time that each speaker's turns cover in the segment is added up, and the
speaker with the largest total wins. Turns that name a track only match segments
from that track, so a mic utterance is not given to the system-audio speaker. A
tie goes to the speaker whose turn started first. A segment with no positive
overlap becomes ``UNKNOWN``.

``overlap`` on the utterance is set when the chosen speaker's longest turn there
says so, or when one other speaker's total is at least ``overlap_ratio`` of the
segment.
"""

from __future__ import annotations

from collections.abc import Sequence

from meetscribe.types import AttributedUtterance, SpeakerTurn, TranscriptSegment

UNKNOWN_SPEAKER = "UNKNOWN"


def assign_speakers(
    segments: Sequence[TranscriptSegment],
    turns: Sequence[SpeakerTurn],
    *,
    overlap_ratio: float = 0.3,
) -> list[AttributedUtterance]:
    assigned: list[AttributedUtterance] = []
    turns = sorted(turns, key=lambda turn: turn.start)
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        ranked = _ranked_speakers(segment, turns)
        if not ranked:
            speaker_id = UNKNOWN_SPEAKER
            is_overlap = False
        else:
            _, speaker_id, flagged = ranked[0]
            duration = max(segment.end - segment.start, 1e-6)
            second_ratio = ranked[1][0] / duration if len(ranked) > 1 else 0.0
            is_overlap = flagged or second_ratio >= overlap_ratio - 1e-9
        assigned.append(
            AttributedUtterance(
                speaker_id=speaker_id,
                text=text,
                start=segment.start,
                end=segment.end,
                track_id=segment.track_id,
                overlap=is_overlap,
                words=segment.words,
            )
        )
    assigned.sort(key=lambda utterance: (utterance.start, utterance.track_id, utterance.speaker_id))
    return assigned


def _ranked_speakers(
    segment: TranscriptSegment,
    turns: Sequence[SpeakerTurn],
) -> list[tuple[float, str, bool]]:
    """Seconds of the segment that each speaker covers, longest first.

    ``turns`` must be sorted by start time.

    The flag is that of the speaker's turn covering the most of the segment.
    """

    by_speaker: dict[str, list[tuple[float, float, bool]]] = {}
    for turn in turns:
        if turn.track_id is not None and turn.track_id != segment.track_id:
            continue
        start, end = max(segment.start, turn.start), min(segment.end, turn.end)
        if end > start:
            by_speaker.setdefault(turn.speaker_id, []).append((start, end, turn.overlap))
    ranked = []
    for speaker_id, parts in by_speaker.items():
        covered = 0.0
        reached = segment.start
        for start, end, _ in parts:
            # Turns of one speaker can overlap; count that time once.
            covered += max(0.0, end - max(start, reached))
            reached = max(reached, end)
        flagged = max(parts, key=lambda part: part[1] - part[0])[2]
        ranked.append((covered, speaker_id, flagged))
    # Stable sort: on a tie the speaker whose turn started first wins.
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked
