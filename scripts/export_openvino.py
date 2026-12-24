#!/usr/bin/env python3
"""Export a Whisper checkpoint to OpenVINO IR for WhisperPipeline.

Requires optimum-intel. Breeze-ASR-25 is a Whisper Large checkpoint, so the
same automatic-speech-recognition export used for large-v3-turbo applies.
If the export rejects Breeze, export openai/whisper-large-v3-turbo and point
asr.model at that directory. meetscribe will also do that fallback when the
turbo IR exists and the Breeze IR does not.

    uv sync --extra openvino
    uv run --no-project --python 3.12 --exclude-newer 2026-12-20T00:00:00Z \\
        --with "optimum-intel[openvino]==2.4.1" --with openvino==2026.4.1 \\
        --with openvino-tokenizers==2026.4.1.0 python scripts/export_openvino.py --convert

Add --model openai/whisper-large-v3-turbo for the fallback. The openvino version
is the one in uv.lock, which reads the result.

GPU inference then uses:

    uv run meetscribe transcribe meeting.wav --asr-backend openvino
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from hf_snapshot import BREEZE, add_arguments, snapshot, user_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", default=BREEZE)
    add_arguments(parser)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Run Python files from the model repository. Whisper checkpoints do not need it",
    )
    parser.add_argument("--output", default="")
    parser.add_argument("--convert", action="store_true")
    args = parser.parse_args()
    output = user_path(args.output) if args.output else _default_output(args.model)
    if not args.convert:
        print(__doc__)
        print(f"Default output directory: {output}")
        return 0
    cli = shutil.which("optimum-cli")
    if cli is None:
        print(
            "optimum-cli is not on PATH. Run the command in --help.",
            file=sys.stderr,
        )
        return 1
    extra: tuple[str, ...] = ()
    if args.trust_remote_code:
        print(
            f"Warning: --trust-remote-code runs Python files from {args.model} with your "
            "permissions. Read them first.",
            file=sys.stderr,
        )
        extra = ("*.py",)
    source = snapshot(args.model, args.revision, allow_pickle=args.allow_pickle, extra=extra)
    output.mkdir(parents=True, exist_ok=True)
    command = [
        cli,
        "export",
        "openvino",
        "--model",
        str(source),
        "--task",
        "automatic-speech-recognition-with-past",
        *(["--trust-remote-code"] if args.trust_remote_code else []),
        str(output),
    ]
    print(" ".join(command))
    # OpenVINO and NNCF report usage to Google Analytics, except in CI.
    completed = subprocess.run(command, check=False, env={"CI": "true", **os.environ})
    if completed.returncode != 0:
        return completed.returncode
    print(f"OpenVINO model: {output}")
    return 0


def _default_output(model: str) -> Path:
    if "Breeze-ASR-25" in model:
        name = "breeze-asr-25-ov"
    elif "large-v3-turbo" in model:
        name = "whisper-large-v3-turbo-ov"
    else:
        name = "whisper-ov"
    return Path.home() / ".cache" / "meetscribe" / "models" / name


if __name__ == "__main__":
    raise SystemExit(main())
