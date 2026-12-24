"""Notice that the end of a compressed file is missing.

The sizes that containers record are compared with the file, or the end mark of Ogg is
looked for. Estimated durations are not used: a video track can be longer than the audio,
and a gap in the audio makes it shorter, without anything missing.
"""

from __future__ import annotations

import os
import re
import struct
from pathlib import Path
from typing import IO

SLACK = 64  # Some programs write a size that is wrong by a few bytes.
FLAC_SLACK_S = 0.1
FLAC_FRAME_BYTES = 64 * 1024  # More than a frame of speech or stereo music needs.
FLAC_SYNCS = 16  # Limits the work for a crafted file. By chance there are 2 in 64 KB.
MP4_BOXES = 1_000_000
OGG_PAGE_BYTES = 27 + 255 + 255 * 255
OGG_LAST_PAGE = 0x04
MP4_MEDIA = {b"mdat", b"moof"}
MP4_FIRST = {b"ftyp", b"styp", b"moov", b"mdat", b"wide", b"free", b"skip"}
EBML = b"\x1a\x45\xdf\xa3"
MATROSKA_SEGMENT = b"\x18\x53\x80\x67"
ASF_HEADER = bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c")
ASF_DATA = bytes.fromhex("3626b2758e66cf11a6d900aa0062ce6c")


def missing_end(path: Path, decoded_s: float) -> str | None:
    """Say that the file is cut off, and what shows it. Other formats give None.

    Raw streams (AAC, AC-3, AMR), MPEG-TS, MP3 without a Xing header and streamed files
    do not record how long they should be.
    """

    try:
        with path.open("rb") as handle:
            return _sign(handle, path.stat().st_size, decoded_s)
    except (
        OSError,
        OverflowError,
        ValueError,
    ):  # A damaged header can name a position that is not valid.
        return None


def _sign(handle: IO[bytes], size: int, decoded_s: float) -> str | None:
    head = handle.read(16)
    if head[:4] == b"OggS":
        return _ogg(handle, size)
    if head[:4] == b"fLaC":
        return _flac(handle, size, decoded_s)
    end: int | None = None
    if head[4:8] in MP4_FIRST:
        end = _mp4_end(handle, size)
    elif head[:4] == EBML:
        end = _matroska_end(handle)
    elif head == ASF_HEADER:
        end = _asf_end(handle)
    elif head[:3] == b"ID3" or (head[:1] == b"\xff" and head[1:2] >= b"\xe0"):
        end = _mp3_end(handle, head)
    if end is None or end - size <= SLACK:
        return None
    return f"is cut off: it should have {end:,} bytes, but has {size:,}"


def _ogg(handle: IO[bytes], size: int) -> str | None:
    """Every Ogg file ends with a page that is marked as the last one of its stream."""

    start = max(0, size - 2 * OGG_PAGE_BYTES)
    handle.seek(start)
    tail = handle.read(size - start)
    page = tail[max(0, tail.rfind(b"OggS\0")) :]
    if len(page) < 27 or len(page) < 27 + page[26] + sum(page[27 : 27 + page[26]]):
        return "is cut off: it ends inside a page"
    if page[5] & OGG_LAST_PAGE:
        return None
    return "may be cut off: it has no end mark, as after an interrupted recording"


def _flac(handle: IO[bytes], size: int, decoded_s: float) -> str | None:
    handle.seek(8)
    info = handle.read(34)
    if len(info) < 34:
        return None
    fields = int.from_bytes(info[10:18], "big")
    rate, samples = fields >> 44, fields & (1 << 36) - 1  # 0 samples: not known.
    if not rate or samples / rate - decoded_s <= FLAC_SLACK_S:
        return None
    # A part that was copied out of a longer file can keep that file's header.
    handle.seek(max(0, size - FLAC_FRAME_BYTES))
    if _ends_with_flac_frame(handle.read()):
        return None
    return (
        f"is cut off: its header promises {samples / rate:.1f}s of audio, "
        f"but only {decoded_s:.1f}s could be read"
    )


def _ends_with_flac_frame(tail: bytes) -> bool:
    """Whether the last frame is complete: a CRC-16 over it and its checksum gives 0."""

    for sync in [match.start() for match in re.finditer(rb"\xff[\xf8\xf9]", tail)][-FLAC_SYNCS:]:
        crc = 0
        for byte in tail[sync:]:
            crc ^= byte << 8
            for _ in range(8):
                crc = crc << 1 ^ (0x18005 if crc & 0x8000 else 0)
        if crc == 0:
            return True
    return False


def _mp4_end(handle: IO[bytes], size: int) -> int | None:
    """Where the media data that passes the end of the file should end."""

    position = 0
    for _ in range(MP4_BOXES):
        handle.seek(position)
        header = handle.read(16)
        if len(header) < 8:
            return None
        length, name = struct.unpack(">I4s", header[:8])
        if length == 1 and len(header) == 16:
            length = int.from_bytes(header[8:], "big")
        if length < 8:  # 0: up to the end of the file.
            return None
        position += length
        if position > size:
            return position if name in MP4_MEDIA else None
    return None


def _matroska_end(handle: IO[bytes]) -> int | None:
    handle.seek(4)
    length = _ebml_size(handle)
    if length is None:
        return None
    handle.seek(length, os.SEEK_CUR)
    if handle.read(4) != MATROSKA_SEGMENT:
        return None
    length = _ebml_size(handle)
    return None if length is None else handle.tell() + length


def _ebml_size(handle: IO[bytes]) -> int | None:
    """The size at this position. None: not known, as in a stream."""

    first = handle.read(1)
    if not first or not first[0]:
        return None
    extra = 8 - first[0].bit_length()
    unknown = (1 << 7 * (extra + 1)) - 1
    value = int.from_bytes(first + handle.read(extra), "big") & unknown
    return None if value == unknown else value


def _asf_end(handle: IO[bytes]) -> int | None:
    handle.seek(16)
    position = int.from_bytes(handle.read(8), "little")
    handle.seek(position)
    data = handle.read(24)
    return position + int.from_bytes(data[16:], "little") if data[:16] == ASF_DATA else None


def _mp3_end(handle: IO[bytes], head: bytes) -> int | None:
    """From the Xing header in the first frame, which most encoders write."""

    start = 0
    if head[:3] == b"ID3":
        start = 10  # The size of the tag has 7 bits in each byte.
        for shift, byte in enumerate(reversed(head[6:10])):
            start += (byte & 0x7F) << 7 * shift
        start += 10 if head[5:6] == b"\x10" else 0  # A footer.
    handle.seek(start)
    frame = handle.read(64)
    if len(frame) < 64 or frame[0] != 0xFF or frame[1] >> 5 != 7:
        return None
    mpeg1, mono = frame[1] >> 3 & 3 == 3, frame[3] >> 6 == 3
    at = 4 + ((17 if mono else 32) if mpeg1 else (9 if mono else 17))
    if frame[at : at + 4] not in (b"Xing", b"Info"):
        return None
    flags = int.from_bytes(frame[at + 4 : at + 8], "big")
    if not flags & 2:
        return None
    at += 12 if flags & 1 else 8
    return start + int.from_bytes(frame[at : at + 4], "big")
