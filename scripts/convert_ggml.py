#!/usr/bin/env python3
"""Convert MediaTek Breeze-ASR-25 (or another HF Whisper model) to GGML.

whisper.cpp ships models/convert-h5-to-ggml.py. This wrapper downloads a pinned
revision of the checkpoint, safetensors only, and runs that script.
There is no maintained public GGML build of Breeze-ASR-25. large-v3-turbo
GGML weights are published by ggerganov/whisper.cpp as ggml-large-v3-turbo.bin
and can be dropped in ~/.cache/meetscribe/models/ without conversion.

    git clone https://github.com/ggml-org/whisper.cpp.git
    git -C whisper.cpp checkout 96ec4d9823e9d0211944172da35f9f29134af990  # v1.9.6
    git clone https://github.com/openai/whisper.git
    git -C whisper checkout 31243bad24cc746f07d4c8bfdd2d974872cb1803  # v20250625
    uv run --no-project --python 3.12 --exclude-newer 2026-12-20T00:00:00Z \\
        --with huggingface_hub==2.8.0 --with torch==2.16.0 --with transformers==5.27.1 \\
        python scripts/convert_ggml.py --convert --whisper-cpp whisper.cpp \\
        --whisper-repo whisper

Vulkan runtime (separate from conversion):

    cmake -B whisper.cpp/build -S whisper.cpp -DGGML_VULKAN=1
    cmake --build whisper.cpp/build --target whisper-cli -j
    export MEETSCRIBE_WHISPER_CPP=$PWD/whisper.cpp/build/bin/whisper-cli

Or build the Python binding against that tree:

    GGML_VULKAN=1 uv pip install --no-binary pywhispercpp pywhispercpp==1.5.1
"""

from __future__ import annotations

import argparse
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
        "--whisper-cpp",
        default="",
        help="Checkout that contains models/convert-h5-to-ggml.py",
    )
    parser.add_argument(
        "--whisper-repo",
        default="",
        help="openai/whisper checkout (the converter reads whisper/assets/mel_filters.npz)",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output .bin path. Default: ~/.cache/meetscribe/models/ggml-breeze-asr-25.bin",
    )
    parser.add_argument("--convert", action="store_true")
    args = parser.parse_args()
    output = user_path(args.output) if args.output else _default_output(args.model)
    if not args.convert:
        print(__doc__)
        print(f"Default output path: {output}")
        return 0
    checkout = user_path(args.whisper_cpp) if args.whisper_cpp else None
    if checkout is None or not (checkout / "models" / "convert-h5-to-ggml.py").is_file():
        print("Pass --whisper-cpp pointing at a whisper.cpp checkout.", file=sys.stderr)
        return 1
    whisper_repo = user_path(args.whisper_repo) if args.whisper_repo else None
    if whisper_repo is None or not (whisper_repo / "whisper" / "assets").is_dir():
        print("Pass --whisper-repo pointing at an openai/whisper checkout.", file=sys.stderr)
        return 1
    source = snapshot(args.model, args.revision, allow_pickle=args.allow_pickle)
    command = [
        sys.executable,
        str(checkout / "models" / "convert-h5-to-ggml.py"),
        str(source),
        str(whisper_repo),
        str(checkout / "models"),
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        return completed.returncode
    produced = _newest_bin(source, checkout)
    if produced is None:
        print("Conversion finished but no .bin file was found.", file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(produced, output)
    print(f"GGML model: {output}")
    return 0


def _default_output(model: str) -> Path:
    name = "ggml-breeze-asr-25.bin" if "Breeze-ASR-25" in model else "ggml-model.bin"
    return Path.home() / ".cache" / "meetscribe" / "models" / name


def _newest_bin(*roots: Path) -> Path | None:
    found = [path for root in roots for path in root.rglob("*.bin")]
    if not found:
        return None
    return max(found, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
