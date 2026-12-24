"""Decode formats unsupported by the native readers using an optional ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from meetscribe.audio.limits import AudioRefused, max_audio_seconds
from meetscribe.errors import AudioError
from meetscribe.programs import find_program

# Media containers only. A playlist (concat, hls, dash, ...) under an audio file's name would
# make ffmpeg open the other files or network shares that it lists.
INPUT_FORMATS = (
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mp3,ogg,flac,aac,loas,ac3,eac3,"
    "amr,amrnb,amrwb,asf,wav,w64,aiff,au,caf,flv,avi,mpeg,mpegts"
)
BYTES_PER_SECOND = 16_000 * 2
# Leave some of the temporary directory, which is often RAM, to other programs.
FREE_SPACE_SHARE = 0.9


def decode_audio(source: Path, destination: Path) -> None:
    """Write a 16 kHz mono PCM WAV, without changing the source file.

    The output ends one second after the duration limit, so the caller can tell.
    """
    executable = find_program("ffmpeg")
    if executable is None:
        raise AudioError(
            f"Cannot decode {source.name}. Install ffmpeg and put it on PATH "
            "to import m4a, mp3, and other compressed audio, "
            "or install meetscribe[audio] for formats supported by libsndfile."
        )
    longest = max_audio_seconds() + 1
    space = int(shutil.disk_usage(destination.parent).free * FREE_SPACE_SHARE)
    command = [
        executable,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        INPUT_FORMATS,
        "-i",
        str(source.resolve()),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-t",
        f"{longest:.3f}",
        "-fs",
        str(space),
        "-f",
        "wav",
        str(destination),
    ]
    timeout = _timeout(source.stat().st_size, longest)
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, errors="replace", timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioRefused(
            f"ffmpeg did not finish decoding {source.name} within {timeout / 60:.0f} minutes. "
            "Convert it to a 16-bit WAV yourself and pass that file; WAV needs no ffmpeg."
        ) from exc
    except OSError as exc:
        raise AudioError(f"Cannot run ffmpeg to decode {source.name}: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip()[-2000:] or "No audio could be decoded."
        raise AudioError(
            f"ffmpeg could not decode {source.name}. Check that the file is valid "
            f"and contains an audio stream. {detail}"
        )
    if not destination.is_file():
        raise AudioError(f"ffmpeg produced no audio for {source.name}")
    # ffmpeg stops at the first packet that would pass -fs, which is not an error to it.
    if space < longest * BYTES_PER_SECOND and destination.stat().st_size > space - 1024 * 1024:
        raise AudioRefused(
            f"Not enough free space in {destination.parent.parent} to decode {source.name}. "
            "Free some, or set TMPDIR to a directory on a larger disk."
        )


def _timeout(size: int, longest: float) -> float:
    """Ten minutes, plus time for the audio that ``size`` bytes can hold and for reading them.

    That assumes 4 kbit/s speech decoded at 20 times real time from a disk with 5 MB/s.
    """
    return 600 + min(size / 500, longest) / 20 + size / 5_000_000
