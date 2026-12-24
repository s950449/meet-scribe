"""Notice files that were joined byte by byte, of which most readers see only the first.

ffmpeg reads joined MP3, AAC, AC-3, MPEG-TS and AVI completely. For the other formats the
start of a second file is looked for. libsndfile stops early in many joined MP3s, so what it
read is compared with the frames in the file.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import IO

CHUNK_BYTES = 4 * 1024 * 1024
START_BYTES = 96  # More than any pattern below matches.
MOST_PARTS = 1000
SLACK_S = 0.5
OGG_TAIL_BYTES = 128 * 1024  # Holds at least one whole page.
OGG_LATE_START_S = 60  # A recorded stream can start its clock at any time.

# How a file starts. Long enough not to appear in audio by chance.
OGG = re.compile(rb"OggS\0[\x02\x06]", re.DOTALL)
FLAC = re.compile(rb"fLaC[\0\x80]\0\0\x22", re.DOTALL)
WAV = re.compile(rb"(?:RIFF|RF64)....WAVE", re.DOTALL)
WAV_CHUNKS = 16  # Before the fmt chunk, which most often is the first.
# The document type is one of the first entries. ffmpeg leaves out later parts, or mixes them up.
MATROSKA = re.compile(rb"\x1a\x45\xdf\xa3.{1,64}?\x42\x82.{1,8}?(?:webm|matroska)", re.DOTALL)
OTHERS = (
    re.compile(rb"FORM....AIF[FC]", re.DOTALL),
    re.compile(rb"caff\0\x01..desc", re.DOTALL),
    re.compile(rb"\.snd\0\0......\0\0\0.\0", re.DOTALL),
    re.compile(rb"riff\x2e\x91\xcf\x11\xa5\xd6\x28\xdb\x04\xc1\0\0", re.DOTALL),
    re.compile(rb"\0\0\0.ftyp", re.DOTALL),
    re.compile(rb"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\0\xaa\0\x62\xce\x6c", re.DOTALL),
    re.compile(rb"FLV\x01.\0\0\0\x09", re.DOTALL),
    re.compile(rb"#!AMR(?:-WB)?\n"),
    MATROSKA,
)

MPEG_SYNC = re.compile(rb"\xff[\xe2-\xe7\xf2-\xf7\xfa-\xff][\x10-\xef]")
MPEG_TRIES = 1_000_000  # Limits the work for a crafted file.
# In kbit/s, for layers I, II and III of MPEG-1, and then for layers I and II/III of MPEG-2.
MPEG1_RATES = (
    (32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),
    (32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),
    (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
)
MPEG2_RATES = (
    (32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
    (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
)


def joined_lengths(path: Path) -> list[float]:
    """The seconds in each part of a joined Ogg or FLAC, with 0 for a part that does not say."""

    with path.open("rb") as handle:
        head = handle.read(START_BYTES)
        if OGG.match(head):
            lengths = _ogg_lengths(handle, path.stat().st_size)
        elif FLAC.match(head):
            lengths = [_flac_seconds(info) for info in _flac_infos(handle)]
        else:
            return []
    return lengths if len(lengths) > 1 else []


def joined_message(path: Path, decoded_s: float, wav_start: int = 1) -> str | None:
    """Say so when parts of a joined file were not read, or not correctly.

    ``wav_start`` is where the samples of a WAV start, if that is known. They are searched too,
    not only what follows them: if the first file is cut off, its header promises samples up to
    a place inside the second one.
    """

    advice = "Transcribe the parts one by one, or join them with ffmpeg instead."
    if lengths := joined_lengths(path):
        seconds = sum(lengths)
        if seconds - decoded_s > SLACK_S:
            return (
                f"{path.name} consists of joined files with {seconds:.1f}s of audio, but only "
                f"{decoded_s:.1f}s could be read. {advice}"
            )
        if all(lengths) and decoded_s - seconds > SLACK_S:
            return (
                f"{path.name} consists of joined files with {seconds:.1f}s of audio, but reading "
                f"them gave {decoded_s:.1f}s, so that a part is not read correctly. {advice}"
            )
    with path.open("rb") as handle:
        head = handle.read(START_BYTES)
        if WAV.match(head):
            more = any(_wav_starts(handle, wav_start))
        elif FLAC.match(head):  # A streamed part does not say how long it is.
            infos = [] if all(lengths) else _flac_infos(handle)
            more = len({info >> 36 for info in infos}) > 1  # Rate, channels and sample size.
        else:
            pattern = next((item for item in OTHERS if item.match(head)), None)
            more = pattern is not None and any(_starts(handle, pattern, 1))
            if more and pattern is MATROSKA:
                return (
                    f"{path.name} consists of joined files, and parts of them may be missing or "
                    f"wrong. {advice}"
                )
    if not more:
        return None
    return (
        f"{path.name} consists of joined files, of which only the first is read correctly. {advice}"
    )


def mpeg_seconds(path: Path) -> tuple[float, float]:
    """The length of all frames in an MP3, and of its longest frame.

    Anything between the frames is skipped: tags, padding, and damage. A frame counts if
    another one of the same kind follows it, or comes before it.
    """

    seconds = longest = 0.0
    end = tries = 0
    with path.open("rb") as scan, path.open("rb") as handle:
        for start in _starts(scan, MPEG_SYNC, most=None):
            if start < end:
                continue
            kind, position, frames, length = b"", start, 0, 0.0
            while frame := _mpeg_frame(_read_at(handle, position, 4)):
                if frames and frame[0] != kind:
                    break
                kind, position = frame[0], position + frame[1]
                frames, length = frames + 1, length + frame[2]
                longest = max(longest, frame[2]) if frames > 1 else longest
            if frames > 1:
                seconds, end = seconds + length, position
            elif (tries := tries + 1) > MPEG_TRIES:
                break
    return seconds, longest


def _read_at(handle: IO[bytes], position: int, size: int) -> bytes:
    handle.seek(position)
    return handle.read(size)


@lru_cache(maxsize=4096)
def _mpeg_frame(header: bytes) -> tuple[bytes, int, float] | None:
    """What frames of one stream have in common, and the bytes and seconds of this one."""

    if len(header) < 4 or not MPEG_SYNC.match(header) or header[2] >> 2 & 3 == 3:
        return None
    version, layer = header[1] >> 3 & 3, 4 - (header[1] >> 1 & 3)  # 3: MPEG-1, 0: MPEG-2.5.
    rate = (44_100, 48_000, 32_000)[header[2] >> 2 & 3] >> {3: 0, 2: 1, 0: 2}[version]
    rates = MPEG1_RATES[layer - 1] if version == 3 else MPEG2_RATES[layer > 1]
    bits, padding = rates[(header[2] >> 4) - 1] * 1000, header[2] >> 1 & 1
    samples = 384 if layer == 1 else 576 if layer == 3 and version != 3 else 1152
    slot = 4 if layer == 1 else 1
    size = (samples // 8 // slot * bits // rate + padding) * slot
    return bytes((header[1] & 0xFE, header[2] & 0x0C)), size, samples / rate


def _wav_starts(handle: IO[bytes], position: int) -> Iterator[int]:
    """Where a WAV header with a valid format is found. Samples can hold the letters by chance."""

    for start in list(_starts(handle, WAV, position)):
        at = start + 12
        for _ in range(WAV_CHUNKS):
            chunk = _read_at(handle, at, 24)
            if len(chunk) < 24:
                break
            size = int.from_bytes(chunk[4:8], "little")
            if chunk[:4] != b"fmt ":
                at += 8 + size + size % 2
                continue
            channels = int.from_bytes(chunk[10:12], "little")
            rate, byte_rate, frame = struct.unpack("<IIH", chunk[12:22])
            # Compressed formats have other byte rates, but no reader takes them for samples.
            if 16 <= size <= 64 and channels and rate and frame and byte_rate == rate * frame:
                yield start
            break


def _starts(
    handle: IO[bytes], pattern: re.Pattern[bytes], position: int = 0, most: int | None = MOST_PARTS
) -> Iterator[int]:
    """Where the pattern is found from ``position`` on."""

    found = 0
    handle.seek(position)
    data = handle.read(CHUNK_BYTES)
    while data and (most is None or found < most):
        more = handle.read(CHUNK_BYTES)
        # A match that starts in the last bytes is found again, whole, in the next round.
        keep = max(0, len(data) - START_BYTES) if more else len(data)
        for match in pattern.finditer(data + more[:START_BYTES]):
            if match.start() < keep:
                yield position + match.start()
                found += 1
        data, position = data[keep:] + more, position + keep


def _flac_infos(handle: IO[bytes]) -> list[int]:
    """The rate, channels, sample size and length, in one number, that each part records."""

    starts = list(_starts(handle, FLAC))
    return [int.from_bytes(_read_at(handle, start + 18, 8), "big") for start in starts]


def _flac_seconds(info: int) -> float:
    return (info & (1 << 36) - 1) / rate if (rate := info >> 44) else 0.0


def _ogg_lengths(handle: IO[bytes], size: int) -> list[float]:
    """The length of each part. A part starts with one page for each of its streams."""

    parts: list[tuple[int, bytes, float]] = []  # Start, serial number and rate of the audio.
    after = -1
    for start in list(_starts(handle, OGG)):
        handle.seek(start)
        page = handle.read(27 + 255 + 255)
        body = 27 + page[26] if len(page) > 26 else len(page)
        rate = _ogg_rate(page[body:])
        if start != after:
            parts.append((start, page[14:18], rate))
        elif rate and not parts[-1][2]:
            parts[-1] = (parts[-1][0], page[14:18], rate)
        after = start + body + sum(page[27:body])
    ends = [start for start, _, _ in parts[1:]] + [size]
    return [
        _ogg_seconds(handle, start, end, serial, rate) if rate else 0.0
        for (start, serial, rate), end in zip(parts, ends, strict=True)
    ]


def _ogg_rate(header: bytes) -> float:
    if header[:7] == b"\x01vorbis":
        return int.from_bytes(header[12:16], "little")
    if header[:8] == b"OpusHead":
        return 48_000
    if header[:8] == b"Speex   ":
        return int.from_bytes(header[36:40], "little")
    if header[:5] == b"\x7fFLAC":
        return int.from_bytes(header[27:30], "big") >> 4
    return 0


def _ogg_seconds(handle: IO[bytes], start: int, end: int, serial: bytes, rate: float) -> float:
    def times(begin: int, stop: int) -> list[float]:
        handle.seek(begin)
        data = handle.read(stop - begin)
        found = []
        for match in re.finditer(rb"OggS\0.(.{8})" + re.escape(serial), data, re.DOTALL):
            granule = int.from_bytes(match[1], "little", signed=True)
            if granule > 0:  # 0 for headers, -1 if no packet ends in the page.
                found.append(granule / rate)
        return found

    last = times(max(start, end - OGG_TAIL_BYTES), end)
    first = times(start, min(end, start + OGG_TAIL_BYTES))
    if not last:
        return 0.0
    return last[-1] - (first[0] if first and first[0] > OGG_LATE_START_S else 0)
