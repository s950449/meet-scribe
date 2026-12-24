"""A compressed file whose end is missing is used with a warning; a whole one without."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import pytest

from meetscribe.audio.base import normalize_tracks
from meetscribe.audio.file_input import FileInput
from meetscribe.audio.truncation import missing_end

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

TONE = ["-f", "lavfi", "-i", "anoisesrc=r=48000:d=6:a=0.2"]
VIDEO = ["-f", "lavfi", "-i", "testsrc=s=64x64:r=5:d=9"]
FAST = ["-movflags", "faststart"]


def _ffmpeg(*args: object) -> None:
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)]
    made = subprocess.run(command, capture_output=True, text=True)
    if "Unknown encoder" in made.stderr:
        pytest.skip(made.stderr.strip())
    assert made.returncode == 0, made.stderr


def _warnings(path: Path) -> list[str]:
    events: list = []
    normalize_tracks(FileInput(path).record(path.parent), path.parent / "n", on_event=events.append)
    return [event.message for event in events if event.status == "warning"]


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("a.ogg", ["-c:a", "libvorbis"]),
        ("a.opus", ["-c:a", "libopus"]),
        ("a.flac", []),
        ("a.mp3", []),
        ("mono.mp3", ["-ac", "1", "-ar", "22050"]),
        ("plain.mp3", ["-id3v2_version", "0"]),
        ("a.m4a", FAST),
        ("fragments.mp4", ["-movflags", "frag_keyframe+empty_moov"]),
        ("a.webm", ["-c:a", "libopus"]),
        ("a.mkv", ["-c:a", "aac"]),
        ("a.wma", []),
    ],
)
def test_cut_off_file_is_used_with_a_warning(tmp_path: Path, name: str, options: list) -> None:
    path = tmp_path / name
    _ffmpeg(*TONE, *options, path)
    assert _warnings(path) == []
    path.write_bytes(path.read_bytes()[: path.stat().st_size * 6 // 10])
    (warning,) = _warnings(path)
    assert name in warning and "cut off" in warning
    assert "Continuing with the audio it holds" in warning


def test_ogg_that_ends_between_pages_may_be_cut_off(tmp_path: Path) -> None:
    path = tmp_path / "a.ogg"
    _ffmpeg(*TONE, "-c:a", "libvorbis", path)
    data = path.read_bytes()
    path.write_bytes(data[: data.rindex(b"OggS")])
    (warning,) = _warnings(path)
    assert "a.ogg may be cut off: it has no end mark" in warning


@pytest.mark.parametrize(
    ("name", "options"),
    [
        *[
            (f"a.{end}", [])
            for end in ("aac", "ac3", "aiff", "au", "caf", "m4a", "mp2", "ts", "w64")
        ],
        ("plain.mp3", ["-write_xing", "0"]),
        ("live.webm", ["-c:a", "libopus", "-live", "1"]),
        ("dash.mp4", ["-movflags", "dash+delay_moov", "-frag_duration", "1000000"]),
        # The video goes on for longer than the audio.
        *[(f"film.{end}", VIDEO) for end in ("mp4", "mkv", "webm", "ogv", "avi", "wmv", "flv")],
        ("fast.mp4", [*VIDEO, *FAST]),
    ],
)
def test_whole_file_has_no_warning(tmp_path: Path, name: str, options: list) -> None:
    rate = ["-ar", "44100"] if name.endswith("flv") else []
    _ffmpeg(*TONE, *options, *rate, tmp_path / name)
    assert _warnings(tmp_path / name) == []


@pytest.mark.parametrize(
    ("end", "muxer", "codec"),
    [
        ("webm", "webm", "libopus"),
        ("mkv", "matroska", "aac"),
        ("ogg", "ogg", "libvorbis"),
        ("flac", "flac", "flac"),
        ("mp3", "mp3", "libmp3lame"),
        ("wma", "asf", "wmav2"),
    ],
)
def test_streamed_file_has_no_warning(tmp_path: Path, end: str, muxer: str, codec: str) -> None:
    path = tmp_path / f"a.{end}"
    command = ["ffmpeg", "-nostdin", "-v", "error", *TONE, "-c:a", codec, "-f", muxer, "pipe:1"]
    made = subprocess.run(command, capture_output=True)
    if b"Unknown encoder" in made.stderr:
        pytest.skip(made.stderr.decode())
    path.write_bytes(made.stdout)
    assert _warnings(path) == []


@pytest.mark.parametrize("end", ["m4a", "mp3", "flac"])
def test_cover_art_and_copied_parts_have_no_warning(tmp_path: Path, end: str) -> None:
    cover, song, part = tmp_path / "c.png", tmp_path / f"a.{end}", tmp_path / f"b.{end}"
    _ffmpeg(*VIDEO, "-frames:v", "1", cover)
    art = ["-map", "0:a", "-map", "1:v", "-c:v", "copy", "-disposition:v", "attached_pic"]
    _ffmpeg(*TONE, "-i", cover, *art, song)
    assert _warnings(song) == []
    # A copied part of a FLAC keeps the header, with the length, of the whole.
    _ffmpeg("-ss", "2", "-t", "2", "-i", song, "-map", "0:a", "-c", "copy", part)
    assert _warnings(part) == []


def test_wma_with_an_impossible_header_size_is_read(tmp_path: Path) -> None:
    path = tmp_path / "a.wma"
    _ffmpeg(*TONE, path)
    data = path.read_bytes()
    path.write_bytes(data[:16] + b"\xff" * 8 + data[24:])
    assert missing_end(path, 6.0) is None
    assert _warnings(path) == []


@pytest.mark.parametrize(
    "data",
    [
        b"OggS",
        b"fLaC" + bytes(6) + b"\xff" * 12,
        b"fLaC" + bytes(14) + b"\x0a\xc4\x42\xf0\x7f\xff\xff\xff" + b"\xff\xf8" * 300_000,
        b"\0\0\0\x08free" * 1_100_000,
        b"\0\0\0\x01mdat" + b"\xff" * 4,
        b"\x1a\x45\xdf\xa3\x01" + b"\xff" * 30,
        b"\x1a\x45\xdf\xa3",
        bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c") + b"\xff" * 7 + b"\x7f",
        bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c") + b"\xff" * 8,
        b"ID3\4\0\0\x7f\x7f\x7f\x7f",
        b"\xff\xfb",
    ],
)
def test_damaged_headers_are_harmless(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "a"
    path.write_bytes(data)
    started = time.monotonic()
    missing_end(path, 1.0)
    assert time.monotonic() - started < 30
