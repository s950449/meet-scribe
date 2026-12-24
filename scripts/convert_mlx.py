#!/usr/bin/env python3
"""Point mlx-whisper at Breeze-ASR-25, or convert a Whisper checkpoint to MLX.

Preconverted weights already exist and are the default in meetscribe:

  schsu/breeze-asr-25-mlx
  mlx-community/whisper-large-v3-turbo

Conversion itself has to run on Apple Silicon. The official converter lives in
ml-explore/mlx-examples (whisper/convert.py). Breeze is a Hugging Face
Transformers Whisper checkpoint. This wrapper downloads a pinned revision of
it, safetensors only, runs the converter, and renames the weight file to
weights.safetensors, which is the name mlx-whisper loads.

    git clone https://github.com/ml-explore/mlx-examples.git
    git -C mlx-examples checkout 796f5b53cab69a3d48a44233ce21aae889e94a08
    uv run --no-project --python 3.12 --exclude-newer 2026-12-20T00:00:00Z \\
        --with mlx-whisper==0.4.3 python scripts/convert_mlx.py --convert \\
        --convert-script mlx-examples/whisper/convert.py

Then set asr.model to that directory, or pass it as --asr-model.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from hf_snapshot import BREEZE, add_arguments, present, snapshot, user_path

OLD = ".before-convert"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--torch-name-or-path", default=BREEZE)
    add_arguments(parser)
    parser.add_argument(
        "--mlx-path",
        default=str(Path.home() / ".cache/meetscribe/models/breeze-asr-25-mlx"),
    )
    parser.add_argument(
        "--convert-script",
        default="",
        help="Path to mlx-examples whisper/convert.py",
    )
    parser.add_argument("--dtype", default="float16")
    parser.add_argument(
        "--convert",
        action="store_true",
        help="Run the converter instead of printing instructions.",
    )
    args = parser.parse_args()
    if not args.convert:
        print(__doc__)
        return 0
    script = user_path(args.convert_script) if args.convert_script else None
    if script is None or not script.is_file():
        print("Pass --convert-script pointing at mlx-examples/whisper/convert.py", file=sys.stderr)
        return 1
    destination = user_path(args.mlx_path)
    if not _replaceable(destination):
        print(
            f"{destination} holds other files. Pass --mlx-path with a new or empty directory, "
            "or one that this script wrote.",
            file=sys.stderr,
        )
        return 1
    model = args.torch_name_or_path
    if "/" in model or model.startswith((".", "~")):  # Else one of OpenAI's names, like turbo.
        allow = args.allow_pickle
        model = str(snapshot(model, args.revision, allow_pickle=allow, pickle_first=True))
    destination.mkdir(parents=True, exist_ok=True)
    # An earlier checkpoint stays as it is until the new one is complete.
    with tempfile.TemporaryDirectory(prefix=".convert-", dir=destination) as tmp:
        converted = Path(tmp)
        command = [
            sys.executable,
            str(script),
            "--torch-name-or-path",
            model,
            "--mlx-path",
            tmp,
            "--dtype",
            args.dtype,
        ]
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            return completed.returncode
        weights = converted / "weights.safetensors"
        if not weights.is_file():
            weights = converted / "model.safetensors"
        if not weights.is_file() or not (converted / "config.json").is_file():
            print("Conversion finished but wrote no weights or no config.json.", file=sys.stderr)
            return 1
        try:
            _install(converted / "config.json", weights, destination)
        except OSError as exc:
            print(f"Could not replace the checkpoint in {destination}: {exc}", file=sys.stderr)
            return 1
    print(f"MLX checkpoint: {destination}")
    return 0


def _replaceable(destination: Path) -> bool:
    """Whether there is nothing to lose: no files, or a Whisper checkpoint in MLX format."""

    if not present(destination):
        return True
    if not destination.is_dir():
        return False
    names = {path.name for path in destination.iterdir()}
    if all(name.startswith(".convert-") for name in names):  # Left by a killed run.
        return True
    for name in ("config.json", "config.json" + OLD):
        try:
            config = json.loads((destination / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        # The Transformers format says num_mel_bins instead.
        return isinstance(config, dict) and "n_mels" in config
    return False


def _install(config: Path, weights: Path, destination: Path) -> None:
    """Replace both files, or put the earlier ones back.

    config.json leaves first and comes last. If the script is killed in between, loading
    fails for lack of it, instead of combining files of two checkpoints.
    """

    names = ("config.json", "weights.safetensors")
    kept, placed = [], []
    try:
        for name in names:
            if os.path.lexists(destination / name):
                (destination / name).replace(destination / (name + OLD))
                kept.append(name)
        for name, source in (("weights.safetensors", weights), ("config.json", config)):
            source.replace(destination / name)
            placed.append(name)
    except BaseException:
        for name in placed:
            (destination / name).unlink()
        for name in reversed(kept):
            (destination / (name + OLD)).replace(destination / name)
        raise
    for name in names:
        (destination / (name + OLD)).unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
