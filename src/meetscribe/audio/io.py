"""WAV reading, linear resample, and 16 kHz mono writing.

WAV PCM is handled with the standard library. Other containers are read with
``soundfile`` when that extra is installed. Compressed meeting exports (m4a,
mp3) are decoded automatically when ffmpeg is available on PATH.
"""

from __future__ import annotations

import io
import struct
import tempfile
import wave
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import IO, TypeVar

import numpy as np

from meetscribe import files
from meetscribe.audio.ffmpeg import decode_audio
from meetscribe.audio.joined import joined_lengths, joined_message, mpeg_seconds
from meetscribe.audio.limits import AudioRefused, check_sample_rate, max_audio_seconds, too_long
from meetscribe.audio.truncation import missing_end
from meetscribe.checkpoint import make_private_dir, private_opener
from meetscribe.errors import AudioError
from meetscribe.programs import find_program
from meetscribe.types import AudioTrack

T = TypeVar("T")
Blocks = Iterator[np.ndarray]  # Mono float32 samples in ``[-1, 1]``.
BLOCK_SAMPLES = 1024 * 1024
WAV_HEADER_BYTES = 44
# libsndfile leaves out what the encoder added, which is less than this for one file.
MP3_SLACK_FRAMES = 8
FMT_BYTES = 40  # The longest fmt chunk that PCM uses.
TARGET_SAMPLE_RATE = 16_000


class NoAudio(AudioError):
    """The file is certainly empty. Zero samples from a reader do not prove that."""


class PartlyRead(AudioError):
    """The reader stops before the end of the audio in the file."""


def probe_wav(path: Path) -> tuple[int, int, int]:
    """Return ``(sample_rate, channels, nframes)`` for a PCM WAV file."""

    try:
        with wave.open(str(path), "rb") as handle:
            return handle.getframerate(), handle.getnchannels(), handle.getnframes()
    except (wave.Error, EOFError, RuntimeError) as exc:  # RuntimeError, without text: bad sizes.
        raise AudioError(f"Cannot probe WAV file {path}: {str(exc) or 'damaged header'}") from exc


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Return mono float32 samples in ``[-1, 1]`` and the source sample rate."""

    def collect(rate: int, blocks: Blocks) -> tuple[np.ndarray, int]:
        return np.concatenate([np.zeros(0, dtype=np.float32), *blocks]), rate

    return _read(path, collect)


def _read(path: Path, use: Callable[[int, Blocks], T]) -> T:
    """Pass the sample rate and the samples to ``use``, from the first reader that works.

    A reader can fail in the middle of a file. ``use`` is then called again from the start.
    """

    if not files.is_file(path):
        raise AudioError(f"Audio file not found: {path}")
    is_wav = path.suffix.lower() == ".wav"
    size = path.stat().st_size
    if size == 0 or (is_wav and size < WAV_HEADER_BYTES):
        raise NoAudio(f"{path.name} holds no audio: the file has only {size} bytes")
    found = _data_chunk(path)
    if found and found[1] == 0 and not _has_unsized_samples(path, found[0]):
        raise NoAudio(f"{path.name} holds no audio")
    if is_wav:
        try:
            with _read_wav(path) as (rate, blocks):
                return use(rate, _within_limit(path, rate, blocks))
        except AudioRefused:
            raise
        except AudioError:
            pass
    try:
        with _read_soundfile(path) as (rate, blocks):
            return use(rate, _within_limit(path, rate, blocks))
    except AudioRefused:
        raise
    except AudioError as problem:
        if isinstance(problem, PartlyRead) and find_program("ffmpeg") is None:
            raise
        with tempfile.TemporaryDirectory(prefix="meetscribe-decode-") as directory:
            decoded = Path(directory) / "audio.wav"
            decode_audio(path, decoded)
            try:
                frames = probe_wav(decoded)[2]
            except AudioError as exc:
                raise AudioError(f"ffmpeg produced invalid audio for {path.name}: {exc}") from exc
            if frames == 0:
                raise AudioError(f"ffmpeg produced empty audio for {path.name}") from None
            with _read_wav(decoded) as (rate, blocks):
                return use(rate, _within_limit(path, rate, blocks))


def _within_limit(path: Path, rate: int, blocks: Blocks) -> Blocks:
    left = max_audio_seconds() * rate
    for block in blocks:
        left -= block.size
        if left < 0:
            raise too_long(path.name)
        yield block


def prepare_track(src: Path, dest: Path, track_id: str) -> AudioTrack:
    """Convert to 16 kHz mono in blocks, so that memory use does not grow with the length."""

    def convert(rate: int, blocks: Blocks) -> int:
        check_sample_rate(rate, src.name)  # Raising 1 Hz to 16 kHz would fill the disk.
        return _write_wav(dest, _resample_blocks(blocks, rate), TARGET_SAMPLE_RATE)

    try:
        frames = _read(src, convert)
    except OSError as exc:  # A full disk, most likely.
        raise AudioError(f"Cannot convert {src.name}: {exc}") from exc
    if frames == 0:
        raise AudioError(f"No audio could be read from {src.name}")
    return AudioTrack(
        track_id=track_id,
        path=dest,
        sample_rate=TARGET_SAMPLE_RATE,
        channels=1,
        duration_s=frames / TARGET_SAMPLE_RATE,
    )


def _data_chunk(path: Path) -> tuple[int, int, bytes] | None:
    """Where the samples of a RIFF WAV start, their size in the header, and the fmt chunk."""

    with path.open("rb") as handle:
        head = handle.read(12)
        if head[:4] != b"RIFF" or head[8:] != b"WAVE":
            return None
        fmt = b""
        while len(chunk := handle.read(8)) == 8:
            name, length = struct.unpack("<4sI", chunk)
            start = handle.tell()
            if name == b"data":
                return start, length, fmt
            if name == b"fmt ":
                fmt = handle.read(min(length, FMT_BYTES))
            handle.seek(start + length + length % 2)
    return None


def _has_unsized_samples(path: Path, start: int) -> bool:
    """Whether samples follow a data size of 0, rather than nothing or only other chunks."""

    size = path.stat().st_size
    with path.open("rb") as handle:
        position = start
        while position < size:
            handle.seek(position)
            chunk = handle.read(8)
            if len(chunk) < 8 or not (chunk[:4].isascii() and chunk[:4].decode().isprintable()):
                return True
            length = int.from_bytes(chunk[4:], "little")
            if chunk[:4] == b"data" and length:
                return True
            position += 8 + length + length % 2
        return position > size + 1  # The padding byte of the last chunk may be missing.


def _riff_ends_early(path: Path, start: int, length: int, fmt: bytes) -> bool:
    """Whether the wave module, which stops at the RIFF size, would drop over 0.1s of samples."""

    with path.open("rb") as handle:
        riff_end = 8 + int.from_bytes(handle.read(8)[4:], "little")
    byte_rate = int.from_bytes(fmt[8:12], "little")
    return min(start + length, path.stat().st_size) - riff_end > byte_rate / 10


def reading_problems(path: Path, decoded_s: float) -> list[str]:
    """What to tell the user about a file that was read, but perhaps not completely."""

    checks = (cut_off_message, unread_message)
    found = [_quietly(check, path, decoded_s) for check in checks]
    return [problem for problem in found if problem]


def cut_off_message(path: Path, decoded_s: float) -> str | None:
    """Say so when a file holds less audio than its header promises."""

    if (found := _data_chunk(path)) is None:
        problem = missing_end(path, decoded_s)
        return problem and f"{path.name} {problem}. Continuing with the audio it holds."
    start, length, fmt = found
    byte_rate = int.from_bytes(fmt[8:12], "little")
    present = path.stat().st_size - start
    if length == 0:
        if not _has_unsized_samples(path, start):
            return None
        amount = f"{present / byte_rate:.1f}s" if byte_rate else "audio"
        return (
            f"The header of {path.name} promises no audio, as after an interrupted recording. "
            f"Continuing with the {amount} that follows it."
        )
    # Programs that write to a pipe cannot know the length and put one of these there.
    unknown = length >= 0xFFFFF000 or 0x7FFFF000 <= length <= 0x7FFFFFFF
    if unknown or length - present <= byte_rate / 10:
        return None
    if byte_rate == 0:
        return f"{path.name} is cut off. Continuing with the audio it holds."
    return (
        f"{path.name} is cut off: its header promises {length / byte_rate:.1f}s of audio, but the "
        f"file holds {present / byte_rate:.1f}s. Continuing with that part."
    )


def unread_message(path: Path, decoded_s: float) -> str | None:
    """Say so when the file consists of joined files and not all of them were read."""

    found = _data_chunk(path)
    return joined_message(path, decoded_s, found[0] if found else 1)


def resample_linear(samples: np.ndarray, origin_rate: int, target_rate: int) -> np.ndarray:
    """Linear interpolation. Good enough for a skeleton; ASR stacks resample again."""

    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if origin_rate <= 0:
        raise AudioError(f"Invalid sample rate: {origin_rate}")
    if mono.size == 0 or origin_rate == target_rate:
        return mono
    duration = mono.size / origin_rate
    target_count = max(1, round(duration * target_rate))
    origin_x = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
    target_x = np.linspace(0.0, 1.0, num=target_count, endpoint=False)
    return np.interp(target_x, origin_x, mono).astype(np.float32)


def _resample_blocks(blocks: Blocks, origin_rate: int) -> Blocks:
    """Linear interpolation like ``resample_linear``, one block at a time."""

    if origin_rate == TARGET_SAMPLE_RATE:
        yield from blocks
        return
    data = np.zeros(0, dtype=np.float32)  # Input that later output still needs.
    start = total = made = 0  # Index of data[0], input read, and output returned so far.

    def output(end: int) -> np.ndarray:
        positions = np.arange(made, end) * origin_rate / TARGET_SAMPLE_RATE - start
        return np.interp(positions, np.arange(data.size), data).astype(np.float32)

    for block in blocks:
        data = np.concatenate([data, block])
        total += block.size
        # Up to the last input sample: what follows it is in the next block.
        end = max(made, -(-(total - 1) * TARGET_SAMPLE_RATE // origin_rate))
        yield output(end)
        made = end
        used = min(made * origin_rate // TARGET_SAMPLE_RATE, total - 1) - start
        data = data[used:]
        start += used
    if total:
        end = max(1, round(total * TARGET_SAMPLE_RATE / origin_rate))
        if end > made:
            yield output(end)


def write_wav_mono(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    _write_wav(path, [np.asarray(samples, dtype=np.float32)], sample_rate)


def _write_wav(path: Path, blocks: Iterable[np.ndarray], sample_rate: int) -> int:
    """Write 16-bit mono PCM and return the number of samples."""

    make_private_dir(path.parent)
    frames = 0
    with open(path, "wb", opener=private_opener) as raw, wave.open(raw, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        for block in blocks:
            handle.writeframes((np.clip(block, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
            frames += block.size
    return frames


@contextmanager
def _read_wav(path: Path) -> Iterator[tuple[int, Blocks]]:
    try:
        found = _data_chunk(path)
        if found and found[1] == 0 and _has_unsized_samples(path, found[0]):
            handle, raw = _open_unsized_wav(path, found[0], found[2])
        elif found and _riff_ends_early(path, *found):
            raise AudioError(f"The RIFF size of {path.name} is too small")
        else:
            handle, raw = wave.open(str(path), "rb"), None  # noqa: SIM115
    except (wave.Error, EOFError, RuntimeError) as exc:  # RuntimeError: a chunk with a bad size.
        raise AudioError(
            f"Cannot read {path.name}. WAV PCM works out of the box. "
            "Convert m4a/mp3 with ffmpeg, or install meetscribe[audio] for FLAC and OGG."
        ) from exc
    with handle, raw or nullcontext():
        yield handle.getframerate(), _wav_blocks(handle, raw)


def _open_unsized_wav(path: Path, start: int, fmt: bytes) -> tuple[wave.Wave_read, IO[bytes]]:
    """The format from a new header, and the file at its first sample."""

    # Not the file's own header: other chunks in it can be very large.
    unknown = b"\xff" * 4
    header = b"RIFF" + unknown + b"WAVEfmt " + struct.pack("<I", FMT_BYTES)
    header += fmt.ljust(FMT_BYTES, b"\0") + b"data" + unknown
    handle = wave.open(io.BytesIO(header), "rb")  # noqa: SIM115
    raw = path.open("rb")
    raw.seek(start)
    return handle, raw


def _wav_blocks(handle: wave.Wave_read, unsized: IO[bytes] | None = None) -> Blocks:
    width, channels = handle.getsampwidth(), handle.getnchannels()
    if width > 4:  # Up to 8 KB, so that one block could be the whole file.
        raise AudioError(f"Unsupported WAV sample width: {width} bytes")
    count = max(1, BLOCK_SAMPLES // channels)

    def read() -> bytes:
        return unsized.read(count * width * channels) if unsized else handle.readframes(count)

    total = 0
    while raw := read():
        # A file that was cut off can end inside a frame.
        samples = _pcm_to_float(raw[: len(raw) - len(raw) % (width * channels)], width)
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        total += samples.size
        yield samples
    if not total:  # A size in the header is wrong. Another reader may know better.
        raise AudioError("The WAV reader found no samples")


def _pcm_to_float(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        return (data - 128.0) / 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sample_width == 3:
        return _pcm24_to_float(raw)
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    raise AudioError(f"Unsupported WAV sample width: {sample_width} bytes")


def _pcm24_to_float(raw: bytes) -> np.ndarray:
    byte_values = np.frombuffer(raw, dtype=np.uint8)
    if byte_values.size % 3 != 0:
        raise AudioError("Truncated 24-bit PCM")
    packed = byte_values.reshape(-1, 3).astype(np.int32)
    values = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
    values = np.where(values >= 0x800000, values - 0x1000000, values)
    return values.astype(np.float32) / 8388608.0


@contextmanager
def _read_soundfile(path: Path) -> Iterator[tuple[int, Blocks]]:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise AudioError(
            f"Cannot read {path.name}. WAV PCM works out of the box. "
            "Install meetscribe[audio] for formats libsndfile supports, "
            "or convert with ffmpeg to 16-bit WAV."
        ) from exc

    partly = PartlyRead(
        f"{path.name} consists of joined files or is damaged, and libsndfile reads only the "
        "first part. Install ffmpeg and put it on PATH to read all of it."
    )
    if _quietly(joined_lengths, path):
        raise partly

    def blocks() -> Blocks:
        total = 0
        while True:
            try:
                data = handle.read(count, dtype="float32", always_2d=True)
            except (RuntimeError, ValueError, OSError) as exc:
                raise AudioError(f"Cannot decode {path.name} with libsndfile: {exc}") from exc
            if not data.size:
                break
            total += len(data)
            yield data.mean(axis=1)
        if not total:  # Also for audio that libsndfile cannot size, such as a cut-off OGG.
            raise AudioError(f"libsndfile found no samples in {path.name}")
        if handle.format == "MP3" and (found := _quietly(mpeg_seconds, path)):
            seconds, frame = found
            if seconds - total / handle.samplerate > MP3_SLACK_FRAMES * frame:
                raise partly

    try:
        handle = sf.SoundFile(str(path))
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        raise AudioError(f"Cannot decode {path.name} with libsndfile: {exc}") from exc
    with handle:
        count = max(1, BLOCK_SAMPLES // handle.channels)
        yield int(handle.samplerate), blocks()


def _quietly(check: Callable[..., T], *args: object) -> T | None:
    """The result of a check that only adds a warning, so that it can never stop a run."""

    try:
        return check(*args)
    except Exception:
        return None
