"""Damaged, hostile, and very long input files."""

import os
import platform
import shutil
import struct
import subprocess
import sys
import textwrap
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from meetscribe import programs
from meetscribe.asr.vulkan import VulkanWhisperAsr
from meetscribe.audio import ffmpeg, limits
from meetscribe.audio.base import normalize_tracks
from meetscribe.audio.ffmpeg import _timeout, decode_audio
from meetscribe.audio.file_input import FileInput
from meetscribe.audio.io import (
    cut_off_message,
    prepare_track,
    probe_wav,
    read_audio,
    resample_linear,
)
from meetscribe.audio.sync import SyncedWavSession
from meetscribe.config import AppConfig
from meetscribe.errors import AudioError
from meetscribe.hardware import HardwareInfo
from meetscribe.pipeline import run_meeting
from meetscribe.probe import describe_backend
from meetscribe.registry import build_registry
from test_pipeline import FakeAsr

posix = pytest.mark.skipif(os.name == "nt", reason="a shell script stands in for the program")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


class Sink:
    def __init__(self) -> None:
        self.events = []

    def emit(self, event) -> None:
        self.events.append(event)


def write_wav(path: Path, *, rate: int = 16000, frames: int = 16000, width=2, channels=1) -> Path:
    tone = np.sin(np.arange(frames * channels) * 0.1) * 0.3
    if width == 3:
        data = b"".join(int(v * 8388607).to_bytes(3, "little", signed=True) for v in tone)
    else:
        data = (tone * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        handle.writeframes(data)
    return path


def make(path: Path, *options: str) -> None:
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", *options, str(path)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if done.returncode and "nknown encoder" in done.stderr:
        pytest.skip(done.stderr.strip().splitlines()[0])
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("rate", [1, 3999, 384001, 2_000_000_000])
def test_absurd_sample_rate_is_refused(tmp_path: Path, rate: int) -> None:
    source = write_wav(tmp_path / "a.wav", rate=rate, frames=4000)
    with pytest.raises(AudioError, match=f"sample rate of {rate} Hz"):
        prepare_track(source, tmp_path / "out.wav", "mic")
    assert not (tmp_path / "out.wav").exists()


@pytest.mark.parametrize("rate", [4000, 8000, 11025, 16000, 22050, 44100, 48000, 96000, 384000])
def test_blocks_give_the_same_audio_as_the_whole_file(tmp_path, monkeypatch, rate) -> None:
    monkeypatch.setattr("meetscribe.audio.io.BLOCK_SAMPLES", 1000)
    source = write_wav(tmp_path / "a.wav", rate=rate, frames=rate, channels=2)
    track = prepare_track(source, tmp_path / "out.wav", "mic")
    converted, _ = read_audio(track.path)
    expected = resample_linear(*read_audio(source), 16000)
    assert converted.size == expected.size == 16000
    assert np.abs(converted - expected).max() < 0.001


@pytest.mark.skipif(sys.platform != "linux", reason="needs RLIMIT_AS")
def test_long_file_is_converted_in_bounded_memory(tmp_path: Path) -> None:
    source = tmp_path / "long.wav"
    size = 2 * 48000 * 1200  # 20 minutes, 115 MB, sparse.
    write_wav(source, rate=48000, frames=48000)
    with source.open("r+b") as handle:
        handle.seek(4)
        handle.write(struct.pack("<I", size + 36))
        handle.seek(40)
        handle.write(struct.pack("<I", size))
        handle.truncate(44 + size)
    code = """
        import resource, sys
        from pathlib import Path
        from meetscribe.audio.io import prepare_track
        used = int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
        resource.setrlimit(resource.RLIMIT_AS, (used + 100_000_000,) * 2)
        print(prepare_track(Path(sys.argv[1]), Path(sys.argv[2]), "mic").duration_s)
    """
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), str(source), str(tmp_path / "out.wav")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.stdout.strip() == "1200.0", done.stderr


def test_duration_limit_names_the_setting(tmp_path: Path, monkeypatch) -> None:
    source = write_wav(tmp_path / "a.wav", frames=16000 * 5)
    monkeypatch.setenv(limits.MAX_HOURS_ENV, "0.001")  # 3.6 seconds
    with pytest.raises(AudioError, match=r"0\.001 hours.*MEETSCRIBE_MAX_AUDIO_HOURS"):
        prepare_track(source, tmp_path / "out.wav", "mic")
    monkeypatch.setenv(limits.MAX_HOURS_ENV, "0.002")
    assert prepare_track(source, tmp_path / "out.wav", "mic").duration_s == 5
    for bad in ("nan", "0", "-1", "38", "many"):
        monkeypatch.setenv(limits.MAX_HOURS_ENV, bad)
        with pytest.raises(AudioError, match="must be a number up to 37"):
            prepare_track(source, tmp_path / "out.wav", "mic")


@needs_ffmpeg
def test_ffmpeg_output_stops_at_the_duration_limit(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "long.mka"
    make(source, "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "600", "-c:a", "flac")
    assert source.stat().st_size < 200_000
    monkeypatch.setenv(limits.MAX_HOURS_ENV, "0.01")  # 36 seconds
    decode_audio(source, tmp_path / "decoded.wav")
    assert (tmp_path / "decoded.wav").stat().st_size < 38 * 32000
    with pytest.raises(AudioError, match="MEETSCRIBE_MAX_AUDIO_HOURS"):
        prepare_track(source, tmp_path / "out.wav", "mic")


@needs_ffmpeg
def test_ffmpeg_does_not_fill_the_temporary_directory(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "long.mka"
    make(source, "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "600", "-c:a", "flac")
    usage = shutil.disk_usage(tmp_path)._replace(free=2_000_000)
    monkeypatch.setattr(ffmpeg.shutil, "disk_usage", lambda _: usage)
    with pytest.raises(AudioError, match=r"Not enough free space.*TMPDIR"):
        prepare_track(source, tmp_path / "out.wav", "mic")


def test_ffmpeg_that_hangs_is_stopped(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "a.m4a"
    source.write_bytes(b"x" * 100)
    calls = []

    def run(command, **kwargs):
        calls.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(ffmpeg, "find_program", lambda _: "/bin/ffmpeg")
    monkeypatch.setattr(ffmpeg.subprocess, "run", run)
    with pytest.raises(AudioError, match=r"within 10 minutes.*16-bit WAV"):
        prepare_track(source, tmp_path / "out.wav", "mic")
    assert len(calls) == 1
    # A small speech file of many hours gets more time, and so does a large video.
    assert _timeout(60_000_000, 24 * 3600) > 4000
    assert _timeout(20_000_000_000, 24 * 3600) > 8000


FORMATS = {
    "aac.m4a": ["-c:a", "aac"],
    "alac.m4a": ["-c:a", "alac"],
    "a.mp3": ["-c:a", "libmp3lame"],
    "a.mp4": ["-c:a", "aac"],
    "video.mp4": ["VIDEO", "-c:v", "mpeg4", "-c:a", "aac"],
    "video.mov": ["VIDEO", "-c:v", "mpeg4", "-c:a", "pcm_s16le"],
    "video.mkv": ["VIDEO", "-c:v", "mpeg4", "-c:a", "aac"],
    "a.webm": ["-c:a", "libopus"],
    "vorbis.webm": ["-c:a", "libvorbis"],
    "video.flv": ["VIDEO", "-c:v", "flv", "-c:a", "aac"],
    "video.ts": ["VIDEO", "-c:v", "mpeg2video", "-c:a", "aac"],
    "video.avi": ["VIDEO", "-c:v", "mpeg4", "-c:a", "libmp3lame"],
    "video.mpg": ["VIDEO", "-c:v", "mpeg1video", "-c:a", "mp2"],
    "a.ogg": ["-c:a", "libvorbis"],
    "a.opus": ["-c:a", "libopus"],
    "a.flac": ["-c:a", "flac"],
    "a.aac": ["-c:a", "aac"],
    "a.ac3": ["-c:a", "ac3"],
    "a.amr": ["-c:a", "libopencore_amrnb", "-ar", "8000", "-ac", "1", "-b:a", "12.2k"],
    "a.3gp": ["-c:a", "libopencore_amrnb", "-ar", "8000", "-ac", "1", "-b:a", "12.2k"],
    "a.wma": ["-c:a", "wmav2"],
    "a.aiff": ["-c:a", "pcm_s16be"],
    "a.au": ["-c:a", "pcm_s16be"],
    "a.caf": ["-c:a", "pcm_s16le"],
    "a.w64": ["-c:a", "pcm_s16le"],
    "a.wav": ["-c:a", "pcm_s16le"],
    "float.wav": ["-c:a", "pcm_f32le"],
    "adpcm.wav": ["-c:a", "adpcm_ms"],
    "rf64.wav": ["-c:a", "pcm_s16le", "-rf64", "always"],
}


@needs_ffmpeg
@pytest.mark.parametrize("native", [True, False], ids=["any reader", "ffmpeg only"])
@pytest.mark.parametrize("name", FORMATS)
def test_common_recordings_are_accepted(tmp_path, monkeypatch, name: str, native: bool) -> None:
    if not native:
        for reader in ("_read_wav", "_read_soundfile"):
            original = getattr(sys.modules["meetscribe.audio.io"], reader)

            def only_decoded(path, original=original):
                if path.parent == tmp_path:
                    raise AudioError("not this reader")
                return original(path)

            monkeypatch.setattr(f"meetscribe.audio.io.{reader}", only_decoded)
    options = list(FORMATS[name])
    video = []
    if options[0] == "VIDEO":
        options = [*options[1:], "-shortest"]
        video = ["-f", "lavfi", "-i", "testsrc=s=64x64:r=25:d=2"]
    source = tmp_path / name
    make(source, *video, "-f", "lavfi", "-i", "sine=f=440:r=48000:d=2", *options)
    track = prepare_track(source, tmp_path / "out" / "mic.wav", "mic")
    assert abs(track.duration_s - 2) < 0.25
    assert np.abs(read_audio(track.path)[0]).max() > 0.05


@needs_ffmpeg
@pytest.mark.parametrize("suffix", ["m4a", "wav", "mp3", "m3u8", "ffconcat", "sdp"])
@pytest.mark.parametrize("kind", ["concat", "hls", "dash"])
def test_playlist_never_opens_the_files_it_lists(tmp_path: Path, suffix: str, kind: str) -> None:
    write_wav(tmp_path / "private.wav")
    make(tmp_path / "private.ts", "-i", str(tmp_path / "private.wav"), "-c:a", "aac")
    source = tmp_path / f"meeting.{suffix}"
    source.write_text(
        {
            "concat": "ffconcat version 1.0\nfile private.wav\n",
            "hls": "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nprivate.ts\n#EXT-X-ENDLIST\n",
            "dash": '<?xml version="1.0"?>\n<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" '
            'type="static" mediaPresentationDuration="PT1S"><Period><AdaptationSet '
            'mimeType="audio/mp4"><Representation id="1" bandwidth="1"><BaseURL>private.ts'
            "</BaseURL></Representation></AdaptationSet></Period></MPD>",
        }[kind]
    )
    with pytest.raises(AudioError, match=r"could not decode|holds no audio"):
        prepare_track(source, tmp_path / "out.wav", "mic")
    assert not (tmp_path / "out.wav").exists()


@pytest.mark.parametrize("cut", [0, 1, 2, 3])
@pytest.mark.parametrize("width", [2, 3])
def test_cut_off_wav_is_used_with_a_warning(tmp_path: Path, cut: int, width: int) -> None:
    source = write_wav(tmp_path / "a.wav", frames=32000, width=width, channels=2)
    data = source.read_bytes()
    source.write_bytes(data[: 44 + 16000 * width * 2 + cut])
    events = []
    result = normalize_tracks(
        FileInput(source).record(tmp_path), tmp_path / "out", on_event=events.append
    )
    assert result.tracks[0].duration_s == 1
    (warning,) = [event for event in events if event.status == "warning"]
    assert "a.wav is cut off" in warning.message
    assert "promises 2.0s" in warning.message and "holds 1.0s" in warning.message


def test_killed_take_is_used_without_a_warning(tmp_path: Path) -> None:
    room, left = tmp_path / "room", tmp_path / "left"
    session = SyncedWavSession(output_dir=room, sample_rate=48000)
    for second in range(3):
        for track_id in ("mic", "system"):
            session.write(track_id, second, np.full(48000, 0.2, dtype=np.float32), 48000)
    shutil.copytree(room, left)  # What is on disk if the process dies now.
    session.finish(datetime.now().astimezone())
    events = []
    result = normalize_tracks(
        FileInput(left).record(tmp_path), tmp_path / "out", on_event=events.append
    )
    assert not (left / "session.json").exists()
    assert [track.duration_s for track in result.tracks] == [3, 3]
    assert not [event for event in events if event.status == "warning"]


def test_complete_and_streamed_wavs_have_no_warning(tmp_path: Path) -> None:
    source = write_wav(tmp_path / "a.wav")
    assert cut_off_message(source, 0.0) is None
    for length in (0xFFFFFFFF, 0x7FFFFFFF, 0x7FFFF000):
        with source.open("r+b") as handle:
            handle.seek(40)
            handle.write(struct.pack("<I", length))
        assert cut_off_message(source, 0.0) is None
        assert prepare_track(source, tmp_path / "out.wav", "mic").duration_s == 1
    (tmp_path / "a.mp3").write_bytes(b"ID3")
    assert cut_off_message(tmp_path / "a.mp3", 0.0) is None


@pytest.mark.parametrize("size", [0, 3, 12, 30])
def test_tiny_wav_is_an_audio_error(tmp_path: Path, size: int) -> None:
    source = write_wav(tmp_path / "a.wav")
    source.write_bytes(source.read_bytes()[:size])
    capture = FileInput(source).record(tmp_path)  # EOFError here reached the user as "Aborted."
    with pytest.raises(AudioError, match=f"a.wav holds no audio.*{size} bytes"):
        normalize_tracks(capture, tmp_path / "out")


def test_wav_without_samples_is_an_audio_error(tmp_path: Path) -> None:
    source = write_wav(tmp_path / "a.wav", frames=0)
    with pytest.raises(AudioError, match=r"a\.wav holds no audio"):
        prepare_track(source, tmp_path / "out.wav", "mic")


def test_windows_never_runs_a_program_from_the_current_directory(tmp_path, monkeypatch) -> None:
    here, installed = tmp_path / "download", tmp_path / "bin"
    for directory in (here, installed):
        directory.mkdir()
        for name in ("ffmpeg", "whisper-cli"):
            (directory / f"{name}.EXE").write_bytes(b"")
    monkeypatch.chdir(here)
    monkeypatch.setattr(programs, "WINDOWS", True)
    monkeypatch.setenv("PATHEXT", os.pathsep.join([".COM", ".EXE"]))
    (here / "sub").mkdir()
    (here / "sub" / "ffmpeg.EXE").write_bytes(b"")
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", "sub", str(here)]))
    assert programs.find_program("ffmpeg") is None
    assert programs.find_whisper_cli("") is None
    assert programs.find_whisper_cli("whisper-cli.EXE") is None
    monkeypatch.setenv("PATH", os.pathsep.join([str(here), str(installed)]))
    assert programs.find_program("ffmpeg") == str(installed / "ffmpeg.EXE")
    assert programs.find_whisper_cli("whisper-cli.EXE") == str(installed / "whisper-cli.EXE")
    # A path the user configured is still used as it is.
    assert programs.find_whisper_cli(str(here / "whisper-cli.EXE")) == str(here / "whisper-cli.EXE")


@posix
def test_configured_whisper_cli_is_the_one_that_runs(tmp_path, monkeypatch) -> None:
    here, installed = tmp_path / "here", tmp_path / "bin"
    for directory in (here, installed):
        directory.mkdir()
        (directory / "whisper-cli").write_text("#!/bin/sh\n")
        (directory / "whisper-cli").chmod(0o755)
    model = tmp_path / "ggml-model.bin"
    model.write_bytes(b"model")
    monkeypatch.chdir(here)
    monkeypatch.setenv("PATH", str(installed))
    monkeypatch.delenv("MEETSCRIBE_WHISPER_CPP", raising=False)
    monkeypatch.setattr("meetscribe.asr.vulkan.resolve_ggml_file", lambda *args: (model, None))
    spec = build_registry().get("asr", "vulkan")
    machine = HardwareInfo(platform.system(), platform.machine(), False, False, False)
    for setting, directory in (("./whisper-cli", here), ("whisper-cli", installed)):
        for configured, variable in ((setting, ""), ("", setting)):
            monkeypatch.setenv("MEETSCRIBE_WHISPER_CPP", variable)
            commands = []

            def runner(command, output, commands=commands):
                commands.append(command[0])
                raise RuntimeError("stop")

            with pytest.raises(RuntimeError, match="stop"):
                VulkanWhisperAsr(
                    model="m", fallback_model="f", whisper_cpp_bin=configured, runner=runner
                ).transcribe(tmp_path / "a.wav", track_id="mic")
            assert commands == [str(directory / "whisper-cli")]
            status = describe_backend(spec, machine, whisper_cpp_bin=configured)
            assert f"whisper-cli at {commands[0]};" in status.reason


@pytest.mark.parametrize("riff", [0, 36])
@pytest.mark.parametrize("width", [2, 3])
def test_wav_with_a_header_never_completed_is_used(tmp_path, width: int, riff: int) -> None:
    source = write_wav(tmp_path / "a.wav", frames=16000, width=width, channels=2)
    expected = read_audio(source)[0]
    data = bytearray(source.read_bytes())
    data[4:8], data[40:44] = struct.pack("<I", riff), bytes(4)
    source.write_bytes(data + b"\x01")  # It can end inside a frame, too.
    assert np.array_equal(read_audio(source)[0], expected)
    events = []
    result = normalize_tracks(
        FileInput(source).record(tmp_path), tmp_path / "out", on_event=events.append
    )
    assert result.tracks[0].duration_s == 1
    (warning,) = [event for event in events if event.status == "warning"]
    assert "a.wav promises no audio" in warning.message and "1.0s" in warning.message


@pytest.mark.parametrize("tail", [b"", b"LIST\x04\x00\x00\x00INFO", b"id3 \x01\x00\x00\x00x"])
def test_empty_wav_with_metadata_holds_no_audio(tmp_path: Path, tail: bytes) -> None:
    source = write_wav(tmp_path / "a.wav", frames=0)
    source.write_bytes(source.read_bytes() + tail)
    assert cut_off_message(source, 0.0) is None
    with pytest.raises(AudioError, match=r"a\.wav holds no audio"):
        prepare_track(source, tmp_path / "out.wav", "mic")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="measures memory with /proc")
@pytest.mark.parametrize("case", ["chunk", "width"])
def test_crafted_wav_is_not_read_into_memory(tmp_path: Path, case: str) -> None:
    """1.5 GB (sparse) in a chunk before the samples, or in one sample."""
    huge = 1_500_000_000
    data = write_wav(tmp_path / "ok.wav").read_bytes()
    source = tmp_path / "a.wav"
    with source.open("wb") as handle:
        if case == "chunk":
            handle.write(data[:36] + b"JUNK" + struct.pack("<I", huge))
            handle.seek(huge, 1)
            handle.write(b"data" + bytes(4) + data[44:])
        else:
            riff = b"RIFF" + struct.pack("<I", huge + 36)
            handle.write(riff + data[8:32] + struct.pack("<HH", 8191, 65528) + b"data")
            handle.write(struct.pack("<I", huge))
            handle.truncate(44 + huge)
    code = """
        import resource, sys
        from pathlib import Path
        from meetscribe.audio import io
        from meetscribe.errors import AudioError
        used = int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
        resource.setrlimit(resource.RLIMIT_AS, (used + 200_000_000,) * 2)
        path = Path(sys.argv[1])
        try:
            with io._read_wav(path) as (rate, blocks):
                samples = sum(block.size for block in blocks)
                print(rate, samples, bool(io.cut_off_message(path, 0.0)))
        except AudioError as exc:
            print(exc)
    """
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), str(source)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    expected = "16000 16000 True" if case == "chunk" else "Unsupported WAV sample width: 8191 bytes"
    assert done.stdout.strip() == expected, done.stderr


@pytest.mark.parametrize("size", [0, 44])
@pytest.mark.parametrize("empty", ["mic", "system"])
def test_empty_track_of_a_killed_take_is_left_out_with_a_warning(tmp_path, empty, size) -> None:
    room = tmp_path / "room"
    room.mkdir()
    for name in ("mic", "system"):
        write_wav(room / f"{name}.wav")
    path = room / f"{empty}.wav"
    path.write_bytes(write_wav(tmp_path / "x.wav", frames=0).read_bytes()[:size])
    note = tmp_path / "note.md"
    for resume in (False, True):
        sink = Sink()
        result = run_meeting(
            AppConfig(),
            mic=room,
            output=note,
            asr=FakeAsr(),
            do_polish=False,
            do_summary=False,
            sink=sink,
            resume=resume,
        )
        other = "system" if empty == "mic" else "mic"
        assert {item.track_id for item in result.document.utterances} == {other}
        (warning,) = [event.message for event in sink.events if event.status == "warning"]
        assert f"{empty}.wav holds no audio" in warning
        assert f"will not have the {empty} track" in warning
    for name in ("mic", "system"):
        (room / f"{name}.wav").write_bytes(b"")
    with pytest.raises(AudioError, match=r"mic\.wav holds no audio"):
        normalize_tracks(FileInput(room).record(tmp_path), tmp_path / "out")


def float_wav(path: Path, width: int) -> None:
    samples = (np.sin(np.arange(32000) * 0.1) * 0.3).astype(f"<f{width}").tobytes()
    fmt = struct.pack("<IHHIIHH", 16, 3, 1, 16000, 16000 * width, width, 8 * width)
    header = b"RIFF" + struct.pack("<I", 36) + b"WAVEfmt " + fmt + b"data" + bytes(4)
    path.write_bytes(header + samples)


def hard_to_size(path: Path) -> None:
    """Two seconds of audio (the OGG: ten) in a file whose header does not say how much."""
    if path.stem in ("float32", "float64"):
        float_wav(path, int(path.stem[-2:]) // 8)
    elif path.suffix == ".ogg":
        if shutil.which("ffmpeg") is None:
            pytest.skip("ffmpeg makes this file")
        make(path, "-f", "lavfi", "-i", "sine=f=440:r=16000:d=20", "-c:a", "libvorbis")
        path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    else:
        samples = np.sin(np.arange(32000) * 0.1) * 0.3 * 32767
        if path.suffix == ".au":
            header = b".snd" + struct.pack(">5I", 24, 0, 3, 16000, 1)
            path.write_bytes(header + samples.astype(">i2").tobytes())
        else:  # As ffmpeg writes RF64 to a pipe.
            header = b"RF64" + b"\xff" * 4 + b"WAVEds64" + struct.pack("<I", 28) + bytes(28)
            header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
            path.write_bytes(header + b"data" + b"\xff" * 4 + samples.astype("<i2").tobytes())


@pytest.mark.parametrize("ffmpeg_found", [True, False], ids=["ffmpeg", "no-ffmpeg"])
@pytest.mark.parametrize("native", [True, False], ids=["soundfile", "no-soundfile"])
@pytest.mark.parametrize("name", ["float32.wav", "float64.wav", "rf64.wav", "cut.ogg", "size0.au"])
def test_track_with_audio_is_never_left_out(
    tmp_path: Path, monkeypatch, name: str, native: bool, ffmpeg_found: bool
) -> None:
    if native:
        pytest.importorskip("soundfile")
    mic, system = tmp_path / name, write_wav(tmp_path / "system.wav", frames=32000)
    hard_to_size(mic)
    if not native:
        monkeypatch.setitem(sys.modules, "soundfile", None)
    if not ffmpeg_found:
        monkeypatch.setattr(ffmpeg, "find_program", lambda name: None)
    elif shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    events = []
    capture = FileInput(mic, system).record(tmp_path)
    try:
        result = normalize_tracks(capture, tmp_path / "out", on_event=events.append)
    except AudioError as exc:
        assert name in str(exc)
        assert not [event for event in events if event.status == "warning"]
        assert not (ffmpeg_found and name in ("float32.wav", "float64.wav", "cut.ogg"))
        return
    assert [track.track_id for track in result.tracks] == ["mic", "system"]
    assert result.tracks[0].duration_s >= (5 if name == "cut.ogg" else 2)
    assert np.abs(read_audio(result.tracks[0].path)[0]).max() > 0.05
    assert not [event for event in events if "holds no audio" in (event.message or "")]


@pytest.mark.parametrize("riff", [36, 32036])
def test_riff_size_that_is_too_small_loses_no_audio(tmp_path, monkeypatch, riff: int) -> None:
    source = write_wav(tmp_path / "a.wav", frames=32000)
    with source.open("r+b") as handle:
        handle.seek(4)
        handle.write(struct.pack("<I", riff))
    if shutil.which("ffmpeg"):
        assert prepare_track(source, tmp_path / "out.wav", "mic").duration_s == 2
    monkeypatch.setitem(sys.modules, "soundfile", None)
    monkeypatch.setattr(ffmpeg, "find_program", lambda name: None)
    with pytest.raises(AudioError, match=r"Cannot decode a\.wav\. Install ffmpeg"):
        prepare_track(source, tmp_path / "out.wav", "mic")


def test_chunk_longer_than_the_riff_is_an_audio_error(tmp_path: Path, monkeypatch) -> None:
    source = write_wav(tmp_path / "a.wav")
    data = source.read_bytes()
    source.write_bytes(data[:36] + b"JUNK" + struct.pack("<I", 0x7FFFFFFF) + data[36:])
    with pytest.raises(AudioError, match="damaged header"):  # A RuntimeError without text.
        probe_wav(source)
    for name in ("ffmpeg", None):
        if name is None:
            monkeypatch.setattr(ffmpeg, "find_program", lambda name: None)
        with pytest.raises(AudioError, match=r"decode a\.wav"):
            normalize_tracks(
                FileInput(source, write_wav(tmp_path / "s.wav")).record(tmp_path), tmp_path / "out"
            )


def test_cut_off_file_that_nobody_can_read_has_no_warning(tmp_path: Path, monkeypatch) -> None:
    source = write_wav(tmp_path / "a.wav", frames=32000)
    source.write_bytes(source.read_bytes()[:44])  # The header promises audio: not proven empty.
    monkeypatch.setitem(sys.modules, "soundfile", None)
    monkeypatch.setattr(ffmpeg, "find_program", lambda name: None)
    events = []
    capture = FileInput(source, write_wav(tmp_path / "s.wav")).record(tmp_path)
    with pytest.raises(AudioError, match=r"a\.wav"):
        normalize_tracks(capture, tmp_path / "out", on_event=events.append)
    assert not [event for event in events if event.status == "warning"]
