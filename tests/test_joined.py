"""Files joined byte by byte: all of the audio is read, or a message says that it is not."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from meetscribe.audio import io, joined
from meetscribe.audio.base import normalize_tracks
from meetscribe.audio.file_input import FileInput
from meetscribe.audio.io import read_audio
from meetscribe.errors import AudioError

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

STEREO = ("-ar", "48000", "-ac", "2")
MONO = ("-ar", "16000", "-ac", "1")
VORBIS = ("-c:a", "libvorbis")
OPUS = ("-c:a", "libopus")


def _make(path: Path, seconds: int, *options: str) -> bytes:
    """A tone with a click at the start of each second."""
    wave = "0.1*sin(2*PI*440*t)+0.8*sin(2*PI*2000*t)*lt(mod(t,1),0.02)"
    source = ["-f", "lavfi", "-i", f"aevalsrc='{wave}':s=48000:d={seconds}"]
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", *source, *options, str(path)]
    made = subprocess.run(command, capture_output=True, text=True)
    if "Unknown encoder" in made.stderr:
        pytest.skip(made.stderr.strip())
    assert made.returncode == 0, made.stderr
    return path.read_bytes()


def _join(tmp_path: Path, name: str, first: tuple, second: tuple) -> Path:
    path = tmp_path / name
    data = _make(tmp_path / f"1{path.suffix}", 6, *first)
    path.write_bytes(data + _make(tmp_path / f"2{path.suffix}", 4, *second))
    return path


def _normalize(path: Path) -> tuple[float, list[str]]:
    events: list = []
    result = normalize_tracks(
        FileInput(path).record(path.parent), path.parent / "n", on_event=events.append
    )
    warnings = [event.message for event in events if event.status == "warning"]
    return result.tracks[0].duration_s, warnings


def _clicks(path: Path) -> np.ndarray:
    samples, rate = read_audio(path)
    loud = np.flatnonzero(np.abs(samples) > 0.5)
    return loud[np.insert(np.diff(loud) > rate / 2, 0, True)] / rate


@pytest.mark.parametrize(
    ("name", "first", "second"),
    [
        ("a.ogg", (*VORBIS, *STEREO), (*VORBIS, *STEREO)),
        ("a.opus", (*OPUS, *MONO), (*OPUS, *MONO)),
        ("a.flac", STEREO, STEREO),
        ("a.mp3", STEREO, STEREO),
        ("rates.mp3", STEREO, ("-ar", "24000", "-ac", "1")),
        ("plain.mp3", ("-write_xing", "0", *STEREO), ("-write_xing", "0", *MONO)),
        ("a.aac", STEREO, STEREO),
    ],
)
def test_joined_file_is_read_to_its_end(tmp_path: Path, name: str, first, second) -> None:
    path = _join(tmp_path, name, first, second)
    seconds, warnings = _normalize(path)
    assert seconds == pytest.approx(10, abs=0.2)
    assert warnings == []
    assert len(_clicks(path)) == 10


def test_ogg_joined_with_itself_is_read_to_its_end(tmp_path: Path) -> None:
    # Both parts have the same serial number, as from recorders that always use one.
    path = tmp_path / "a.opus"
    path.write_bytes(_make(path, 4, *OPUS) * 2)
    assert _normalize(path) == (pytest.approx(8, abs=0.1), [])


@pytest.mark.parametrize(
    ("name", "first", "second"),
    [
        ("a.ogg", (*VORBIS, *STEREO), (*VORBIS, *MONO)),
        ("a.opus", (*OPUS, *MONO), (*OPUS, *STEREO)),
        ("a.oga", ("-c:a", "flac", *MONO), ("-c:a", "flac", *STEREO)),
        ("a.flac", MONO, STEREO),
    ],
)
def test_other_rate_or_channels_give_a_warning(tmp_path: Path, name: str, first, second) -> None:
    path = _join(tmp_path, name, first, second)
    seconds, warnings = _normalize(path)
    if seconds > 9.5 and not warnings:
        return  # A version of ffmpeg that reads all of it.
    (warning,) = warnings
    assert "joined files with 10.0s of audio, but only 6.0s could be read" in warning


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("a.wav", ()),
        ("float.wav", ("-c:a", "pcm_f32le")),
        ("big.wav", ("-rf64", "always")),
        ("a.aiff", ()),
        ("a.au", ()),
        ("a.caf", ()),
        ("a.w64", ()),
        ("a.m4a", ()),
        ("fast.m4a", ("-movflags", "faststart")),
        ("a.wma", ()),
        ("a.flv", ("-c:a", "aac", "-ar", "44100")),
        ("a.amr", ("-c:a", "libopencore_amrnb", "-ar", "8000", "-ac", "1")),
    ],
)
def test_format_of_which_only_the_first_is_read_gives_a_warning(
    tmp_path: Path, name: str, options: tuple
) -> None:
    whole = tmp_path / f"whole-{name}"
    data = _make(whole, 6, *options)
    assert _normalize(whole)[1] == []
    path = tmp_path / name
    path.write_bytes(data * 2)
    (warning,) = _normalize(path)[1]
    assert f"{name} consists of joined files, of which only the first is read" in warning


@pytest.mark.parametrize(
    ("name", "first", "second"),
    [
        ("a.ogg", (*VORBIS, *STEREO), (*VORBIS, *MONO)),
        ("a.opus", OPUS, OPUS),
        ("a.flac", STEREO, STEREO),
        ("a.mp3", STEREO, STEREO),
        ("plain.mp3", ("-write_xing", "0", *STEREO), ("-write_xing", "0", *MONO)),
    ],
)
def test_joined_file_is_refused_without_ffmpeg(
    tmp_path: Path, monkeypatch, name: str, first, second
) -> None:
    pytest.importorskip("soundfile")
    path = _join(tmp_path, name, first, second)
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(
        AudioError, match=r"consists of joined files.*Install ffmpeg.*to read all of it"
    ):
        read_audio(path)


@pytest.mark.parametrize("tag", ["none", "id3v1", "ape"])
@pytest.mark.parametrize(
    ("name", "options"),
    [("a.ogg", VORBIS), ("a.opus", OPUS), ("a.flac", ()), ("a.mp3", ()), ("p.mp3", ("-ac", "1"))],
)
def test_both_readers_agree_on_an_ordinary_file(
    tmp_path: Path, monkeypatch, name: str, options: tuple, tag: str
) -> None:
    pytest.importorskip("soundfile")
    path = tmp_path / name
    data = _make(path, 5, *options)
    if tag != "none":
        if path.suffix != ".mp3":
            pytest.skip("a tag for MP3")
        end = b"TAG" + b"x" * 125 if tag == "id3v1" else b"APETAGEX" + b"x" * 5000
        path.write_bytes(data + end)

    def unsupported(path: Path) -> None:
        raise AudioError("unsupported")

    with monkeypatch.context() as patch:
        patch.setattr(io, "_read_soundfile", unsupported)
        other, clicks = read_audio(path), _clicks(path)
    monkeypatch.setattr("shutil.which", lambda name: None)  # Only libsndfile is left.
    samples, rate = read_audio(path)
    # ffmpeg trims the end only if the size in the header is right, which the tag changes.
    slack = 0.001 if tag == "none" else 0.05
    assert len(samples) / rate == pytest.approx(len(other[0]) / other[1], abs=slack)
    assert len(clicks) == 5
    assert _clicks(path) == pytest.approx(clicks, abs=0.001)


@pytest.mark.parametrize(
    ("name", "options", "rate"),
    [("a.mka", ("-c:a", "aac"), "24000"), ("a.webm", OPUS, "48000"), ("a.mkv", VORBIS, "24000")],
)
def test_joined_matroska_always_gives_a_warning(
    tmp_path: Path, name: str, options: tuple, rate: str
) -> None:
    path = _join(tmp_path, name, options, options)  # ffmpeg can skip the third part.
    assert _normalize(tmp_path / f"1{path.suffix}")[1] == []
    path.write_bytes(path.read_bytes() + (tmp_path / f"2{path.suffix}").read_bytes())
    assert "parts of them may be missing or wrong" in "".join(_normalize(path)[1])
    _join(tmp_path, name, options, (*options, "-ar", rate))
    assert "parts of them may be missing or wrong" in "".join(_normalize(path)[1])


ID3V1 = b"TAG" + b"hi".ljust(125, b"\0")
APE = b"APETAGEX" + (2000).to_bytes(4, "little") + (32).to_bytes(4, "little") + bytes(2016)
ID3V2 = b"ID3\4\0\0\0\0\x0f\x50" + bytes(2000)
PADDING = [ID3V1, APE, ID3V2, bytes(7), bytes(5000), b"\xff" * 300, APE + ID3V1]


@pytest.mark.parametrize("between", PADDING)
def test_mp3_joined_after_a_tag_or_padding(tmp_path: Path, monkeypatch, between: bytes) -> None:
    pytest.importorskip("soundfile")
    options = ("-id3v2_version", "0", *STEREO)
    path = _join(tmp_path, "a.mp3", options, options)
    first, second = ((tmp_path / f"{n}.mp3").read_bytes() for n in (1, 2))
    path.write_bytes(first + between + second)
    assert _normalize(path) == (pytest.approx(10, abs=0.1), [])
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(
        AudioError, match=r"consists of joined files.*Install ffmpeg.*to read all of it"
    ):
        read_audio(path)
    path.write_bytes(first + between)
    samples, rate = read_audio(path)
    assert np.array_equal(samples, read_audio(tmp_path / "1.mp3")[0])
    assert len(samples) / rate == pytest.approx(6, abs=0.05)


@pytest.mark.parametrize("change", [lambda data: data[1000:], lambda data: bytes(1000) + data])
def test_mp3_that_starts_with_something_else(tmp_path: Path, monkeypatch, change) -> None:
    pytest.importorskip("soundfile")
    path = tmp_path / "a.mp3"
    path.write_bytes(change(_make(path, 6, "-id3v2_version", "0")))
    monkeypatch.setattr("shutil.which", lambda name: None)
    samples, rate = read_audio(path)
    assert len(samples) / rate == pytest.approx(6, abs=0.2)


def test_gsm_is_opened_by_its_name(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("soundfile")
    path = tmp_path / "a.gsm"
    _make(path, 3, "-ar", "8000", "-ac", "1")
    monkeypatch.setattr("shutil.which", lambda name: None)
    samples, rate = read_audio(path)
    assert len(samples) / rate == pytest.approx(3, abs=0.05)


@pytest.mark.parametrize(
    ("options", "header"),
    [
        (("-ar", "44100", "-b:a", "128k"), b"\xff\xfb\x90"),
        (("-ar", "24000", "-b:a", "64k"), b"\xff\xf3\x84"),
        (("-ar", "11025", "-b:a", "32k"), b"\xff\xe3\x40"),
        (("-ar", "32000", "-c:a", "mp2", "-f", "mp2", "-b:a", "128k"), b"\xff\xfd\x88"),
        (("-ar", "24000", "-c:a", "mp2", "-f", "mp2", "-b:a", "64k"), b"\xff\xf5\x84"),
        (("-ar", "44100", "-q:a", "2"), b"\xff\xfb"),
    ],
)
def test_length_of_an_mp3_from_its_frames(tmp_path: Path, options: tuple, header: bytes) -> None:
    path = tmp_path / "a.mp3"
    data = _make(path, 6, "-id3v2_version", "0", "-write_xing", "0", *options)
    assert data.startswith(header)
    seconds, frame = joined.mpeg_seconds(path)
    assert 6 <= seconds <= 6 + 4 * frame


def test_joined_file_that_comes_out_too_long_gives_a_warning(tmp_path: Path) -> None:
    path = _join(tmp_path, "a.flac", STEREO, STEREO)
    assert joined.joined_message(path, 10.1) is None
    message = joined.joined_message(path, 12.0)
    assert message is not None and "10.0s of audio, but reading them gave 12.0s" in message


def _stream(path: Path, *options: str) -> bytes:
    """As written to a pipe, where the length in the header cannot be filled in."""
    whole = path.with_name(f"whole-{path.name}")
    _make(whole, 4, *options)
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(whole), *options]
    made = subprocess.run([*command, "-f", path.suffix[1:], "pipe:1"], capture_output=True)
    assert made.returncode == 0, made.stderr
    path.write_bytes(made.stdout)
    return made.stdout


@pytest.mark.parametrize("size", [b"\xff\xff\xff\xff", b"\0\0\0\0", b"\0\xf0\xff\x7f"])
def test_joined_streamed_wav_gives_a_warning(tmp_path: Path, size: bytes) -> None:
    path = tmp_path / "a.wav"
    data = _stream(path, *MONO)
    at = data.index(b"data") + 4
    data = data[:at] + size + data[at + 4 :]
    path.write_bytes(data)
    assert not [text for text in _normalize(path)[1] if "joined" in text]
    path.write_bytes(data * 2)
    assert [text for text in _normalize(path)[1] if "consists of joined files" in text]


def test_samples_that_look_like_a_wav_header_give_no_warning(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    data = _stream(path, *MONO)
    chance = (b"RIFF\1\2\3\4WAVE" + b"\5" * 32, b"RIFF\1\2\3\4WAVEfmt \x10\0\0\0" + b"\5" * 32)
    path.write_bytes(data + b"".join(chance) * 100 + data[-1000:])
    assert _normalize(path)[1] == []


def test_cut_off_wav_joined_with_a_longer_one_gives_a_warning(tmp_path: Path) -> None:
    # The first header promises samples up to a place after the second header.
    path = tmp_path / "a.wav"
    first, second = _make(tmp_path / "1.wav", 60, *MONO), _make(tmp_path / "2.wav", 50, *MONO)
    path.write_bytes(first[: len(first) // 2] + second)
    seconds, warnings = _normalize(path)
    assert seconds == pytest.approx(60, abs=0.1)
    (warning,) = warnings
    assert "a.wav consists of joined files, of which only the first is read correctly" in warning


def test_samples_of_a_sized_wav_can_hold_parts_of_a_header(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    data = _make(path, 6, *MONO)
    valid = b"fmt \x10\0\0\0\1\0\1\0\x80\x3e\0\0\0\x7d\0\0\2\0\x10\0"
    chance = (b"RIFF", b"WAVE", b"RIFFWAVE", b"RIFF\1\2\3\4WAVE" + b"\5" * 32, valid)
    path.write_bytes(data[:-20_000] + b"".join(chance) + data[-20_000 + sum(map(len, chance)) :])
    assert _normalize(path)[1] == []
    # A whole header cannot be told from that of a joined file. The warning stops nothing.
    embedded = b"RIFF\x40\0\0\0WAVE" + valid + b"data\x10\0\0\0"
    path.write_bytes(data[:-20_000] + embedded + data[-20_000 + len(embedded) :])
    seconds, warnings = _normalize(path)
    assert seconds == pytest.approx(6) and len(warnings) == 1


@pytest.mark.parametrize("second", [("-ar", "48000", "-ac", "2"), ("-ar", "16000", "-ac", "2")])
def test_joined_streamed_flac_of_other_format_gives_a_warning(tmp_path: Path, second) -> None:
    path = tmp_path / "a.flac"
    data = _stream(path, *MONO)
    path.write_bytes(data * 2)
    assert _normalize(path) == (pytest.approx(8, abs=0.1), [])
    path.write_bytes(data + _stream(tmp_path / "b.flac", *second))
    (warning,) = _normalize(path)[1]
    assert "only the first is read correctly" in warning


def test_a_failing_check_never_stops_a_run(tmp_path: Path, monkeypatch) -> None:
    def fail(*args: object) -> None:
        raise RuntimeError("a bug in a parser")

    path = tmp_path / "a.mp3"
    _make(path, 3)
    for name in ("cut_off_message", "unread_message", "joined_lengths", "mpeg_seconds"):
        monkeypatch.setattr(io, name, fail)
    assert _normalize(path) == (pytest.approx(3, abs=0.1), [])
    path.write_bytes(b"\xff\xfb\x90" + b"x" * 5000)  # Failures of the decoding still count.
    with pytest.raises(AudioError):
        _normalize(path)


def test_start_is_found_across_blocks(tmp_path: Path, monkeypatch) -> None:
    path = _join(tmp_path, "a.flac", STEREO, STEREO)
    first = (tmp_path / "1.flac").stat().st_size
    for size in (first - 3, first, first + 2, 64, 1000):
        monkeypatch.setattr(joined, "CHUNK_BYTES", size)
        with path.open("rb") as handle:
            assert list(joined._starts(handle, joined.FLAC)) == [0, first]
