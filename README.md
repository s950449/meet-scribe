# meetscribe

本地、可換後端的會議逐字稿與摘要工具。第一階段是 CLI：把麥克風與系統音訊分成兩條軌，在本機做語音辨識與說話者切分，再透過任何 OpenAI 相容的端點把逐字稿修成繁體中文並寫出 Markdown。核心是函式庫，之後的 Qt、GTK 或 Electron 介面不用改 pipeline。

meetscribe records a meeting as separate microphone and system tracks, transcribes it locally, assigns speakers, and writes one Markdown note. Polishing and summarization go through any OpenAI-compatible endpoint. The CLI is a thin shell over `meetscribe.pipeline`, which accepts an in-process event sink so a future GUI can subscribe without parsing stdout.

## What runs today

| Piece | Status |
| --- | --- |
| `FileInput`, 16 kHz mono resample, Markdown note, JSON sidecar, `--json-events` | Implemented |
| `faster-whisper` CPU ASR | Implemented, extra `faster-whisper` |
| `mlx-whisper` on Apple Silicon, including word timestamps | Implemented, extra `mlx` |
| Vulkan `whisper.cpp` (`whisper-cli` or pywhispercpp) | Implemented, extra `vulkan` |
| OpenVINO GenAI `WhisperPipeline` with GPU-or-CPU device selection | Implemented, extra `openvino` |
| `track` / `single-speaker` diarization | Implemented, no extra |
| pyannote `speaker-diarization-community-1` on the system track | Implemented, extra `diarization`, needs `HF_TOKEN` |
| Live mic + system recording (macOS, Windows, Linux) and `--live` chunk transcripts | Implemented |
| sherpa-onnx diarization | Stub |
| OpenAI-compatible polish and summary; raw transcription without an LLM via `transcribe --no-polish` | Implemented |

`meetscribe backends` prints `usable=yes` only when this machine can actually run that backend. Weights are not downloaded by the test suite, and the tests do not open a microphone. `examples/sample_meeting.md` is rendered from hand-written utterances. The checklist at the end is the hardware pass for MLX, Vulkan, OpenVINO, and live recording.

## Install

Python 3.11 or newer.

```bash
uv sync
uv run meetscribe --help
uv run meetscribe backends
uv run pytest
```

CPU transcription:

```bash
uv sync --extra faster-whisper
uv run meetscribe backends
```

Other extras, installed on the machine that will actually run them:

| Extra | Install | Used by |
| --- | --- | --- |
| `mlx` | `uv sync --extra mlx` (marker: macOS arm64 only) | MLX ASR |
| `vulkan` or `whisper-cpp` | `uv sync --extra vulkan`; the PyPI wheel is CPU-only | whisper.cpp |
| `openvino` | `uv sync --extra openvino` (marker: Linux and Windows) | OpenVINO ASR |
| `diarization` | `uv sync --extra diarization` | pyannote |
| `capture-linux` | `uv sync --extra capture-linux` | Fallback when `pactl` or `parec` is missing |
| `capture-windows` | `uv sync --extra capture-windows` (marker: Windows) | WASAPI loopback |
| `capture-macos` | `uv sync --extra capture-macos` (marker: macOS) plus the Swift helper | ScreenCaptureKit + mic |
| `audio` | `uv sync --extra audio` | FLAC, OGG, float WAV |
| dev group | `uv sync` installs it | pytest |
| `sherpa` | `uv sync --extra sherpa` | still a stub |

m4a, mp3, and other formats unsupported by the built-in WAV reader or optional
soundfile reader are decoded automatically when `ffmpeg` is on `PATH`:

```bash
meetscribe transcribe meeting.m4a --no-polish -o notes/meeting.md
```

The original file is preserved. Decoding uses a temporary 16 kHz mono WAV that
is removed afterward. If ffmpeg is missing or cannot decode an audio stream,
the command reports the problem rather than treating the file as silence.

ffmpeg accepts media containers only (such as m4a, mp4, mov, mkv, webm, mp3, ogg,
opus, flac, aac, amr, wma, wav, flv, and ts). Playlists are refused, because they
can make it open other files. On Windows, `ffmpeg` and `whisper-cli` in the
current directory are ignored; put them on `PATH`.

Each file may hold up to 24 hours of audio. `MEETSCRIBE_MAX_AUDIO_HOURS` changes
that, up to 37. Sample rates from 4 kHz to 384 kHz are supported; files that
ffmpeg decodes are not checked for this. If the temporary directory is too small
for decoding, set `TMPDIR` to another one. A WAV that is cut off, or whose header
was never completed, is transcribed as far as it goes, with a warning. The same goes
for a cut-off Ogg, FLAC, MP4, Matroska, WMA, or MP3 file if its header, or its missing
end mark, shows it. There is no such check for other formats (such as AAC, AC-3, AMR,
AIFF, AU, CAF, W64, RF64, FLV, AVI, and MPEG-TS), for files that were streamed (such as
WebM from a browser), or for MP3 without a Xing header.

Files that were joined byte by byte are read as far as ffmpeg can, which needs the same
format, sample rate, and channels in all of them. If a part is left out or read wrongly,
a warning says so; for Matroska and WebM it always appears, because ffmpeg can skip whole
parts of them. Only files of the same format are recognized as joined, and joined
free-format MP3 files are not recognized. Parts of a streamed Ogg or FLAC that do not
record their length cannot be checked completely. Without ffmpeg, joined Ogg, MP3, and FLAC files are refused.

If one of two
tracks is empty, the other is transcribed, also with a warning, and its speaker is
labelled `SPEAKER_00` instead of `Me` or `Remote`; without any audio, the command
stops with an error.

## Commands

```bash
meetscribe --help
meetscribe backends
meetscribe transcribe mic.wav --system system.wav --title "支付週會" -o notes/weekly.md
meetscribe summarize notes/weekly.json
meetscribe run mic.wav --system system.wav --speaker Me=林可安 --speaker Remote=客戶
meetscribe devices
meetscribe record --duration 60
meetscribe record --live --chunk-seconds 5 --output-dir ./takes/weekly
meetscribe run --live --duration 120 --title "支付週會" -o notes/weekly.md
meetscribe --json-events run mic.wav -o notes/weekly.md
```

`transcribe` writes the transcript and skips the summary. `summarize` reads the JSON sidecar and rewrites the Markdown. `run` does both. `record` captures until Ctrl+C, or until `--duration` seconds. `--live` prints partial segments while the take is running; the finished wavs are still what diarization and the Markdown note use.

### Output files

`-o notes/weekly.md` writes the note and its sidecar `notes/weekly.json`. A name
that does not end in `.md` or `.markdown` gets `.md` added: `-o 2026.12.24` writes
`2026.12.24.md` and `2026.12.24.json`.

Running a command again replaces its own note and sidecar. Any other file is
kept: the command stops before transcription, and `run` before recording, if the
`.json` file is not a meetscribe transcript, or if the Markdown file has none
beside it or is not a meetscribe note. A note is recognized by its line with the
meeting's time (`- **時間**：2026-01-02 09:30`) or by a speaker heading with times, so
keep one of them when you edit it. Choose another name, or move that file away.
The command also stops early if the location cannot be written.

On Linux and macOS, new recordings, notes, checkpoints, and kept audio are
readable only by you (files 0600, directories 0700). Directories that already
exist keep their permissions, and so do files from earlier versions.

### Recover an interrupted run

`run` and `transcribe` save completed stages so a failed LLM request does not
require transcribing the audio again. A readable Markdown note and JSON sidecar
are written after speaker assignment, then updated after polishing and summary.

```bash
meetscribe run meeting.m4a -o notes/meeting.md --work-dir notes/meeting-work
# Repeat the original command with --resume after fixing the failure:
meetscribe run meeting.m4a -o notes/meeting.md --work-dir notes/meeting-work --resume
```

Use the original source, options, and work directory when resuming. Changed
input or settings invalidate affected stages and their downstream results.
Without `--resume`, the command starts fresh. A missing, corrupt, or incompatible
checkpoint produces an explicit error. Another diarization model or revision, or
other default model revisions in a new meetscribe version, also repeat the stage
that uses them, and so does a converted OpenVINO or GGML model that you add after a run
that had to use large-v3-turbo instead. Checkpoints from earlier versions do not name their models: their
transcripts are reused, and so are their speaker turns unless you chose another
model than the default. If the LLM gave no usable text for any
utterance, resuming asks it again.

With `-o notes/meeting.md`, the default work directory is
`notes/meeting.md.work`; otherwise it is under the configured output directory's
`.meetscribe-work/`, keyed by the source path. Earlier versions named it after the
`-o` value alone, such as `weekly.txt.work`; `--resume` still finds that if it holds results for the same recording. Work
directories retain transcripts after success or failure; remove them when you no longer need to
resume. They do not store API keys or Hugging Face tokens. For a recording made
by `run`, pass the saved recording directory as the source when resuming. `run`
prints that directory when recording starts and ends, and again with the work
directory if processing fails:

```bash
meetscribe run recording/20260102-030405 -o notes/weekly.md --work-dir notes/weekly.md.work --resume
```

Normalized audio is written to a new private `.normalized-*` directory inside
the work directory and removed when the run ends; resuming makes it again from
the source. A killed run can leave that directory behind, and earlier versions
kept their copies in `audio/`. meetscribe does not touch either afterwards,
because it cannot tell its copies from files you put there. Delete them yourself
once you have checked them.

`--keep-audio` also copies this run's normalized WAVs beside the note into `<name>.audio/`.
It refuses an existing destination or a destination that overlaps the work
directory. Choose a new `--output` path to preserve another copy; existing
recordings and checkpoints are never deleted to make room.

### Control and monitor recording

In an interactive terminal, press `p` to pause or continue and `q` to finish;
Ctrl+C also finishes. Both tracks omit paused time, and `--duration` counts only
active recording time. On Linux and macOS, Ctrl+Z pauses the recording as well
and does not suspend meetscribe; pressing it again keeps the pause. Press `p` to
continue. If the shell took over the terminal, as it can under `uv run`, enter
`fg` first. The terminal reports recording status and per-track
levels, with warnings for sustained silence or missing audio buffers.

Noninteractive input and `--json-events` do not read keyboard commands. JSON
events expose recording status, levels, and warnings for an external UI. A take
paused with Ctrl+Z cannot be resumed there, only finished with Ctrl+C.

Each take gets its own directory. Without `--output-dir`, `record` and `run` create a timestamped one such as `recording/20260102-030405` and print it. An `--output-dir` that already holds `mic.wav`, `system.wav`, or `session.json`, or that another recorder is using, is refused before recording starts. A take that ends before any audio arrives is reported as an error and can be retried in the same directory. The small `.recording.lock` file stays in the directory; the operating system releases the lock itself when recording ends, even after a crash.

After upgrading: earlier versions recorded directly into `recording/`. `meetscribe transcribe ./recording` still reads that old take, not the newest one, so pass the timestamped directory that `record` printed.

When a directory is the source, `session.json` decides which tracks are used, and a listed track that is missing is an error. A directory without `session.json` uses `mic.wav` and, if present, `system.wav`. A note whose Markdown or JSON sidecar would replace a recording's `session.json`, such as `-o take/session.md`, is refused.

Recording writes `mic.wav`, `system.wav`, and `session.json`. The JSON counts silence inserted and samples dropped while the two device clocks were pulled onto `time.monotonic()`. Both files are padded to the same length. Capture is 48 kHz; the pipeline resamples to 16 kHz before ASR.

Speaker ids stay anonymous until you map them. The track diarizer uses the role ids `Me` and `Remote`. A single mixed file uses `SPEAKER_00`. Pass `--speaker SPEAKER_00=陳怡君` or put the same pairs under `[speakers]` in the config file.

With `--json-events`, progress is one JSON object per line on stdout. Human text goes to stderr. A future GUI can spawn the CLI or, better, call `run_meeting` and pass its own sink.

```json
{"event":"stage","stage":"asr","status":"start","track_id":"mic","message":"Transcribing mic"}
{"event":"stage","stage":"asr","status":"done","track_id":"mic","message":"mic: 12 segment(s)","data":{"segments":12}}
{"event":"stage","stage":"polish","status":"start","message":"Polishing with gemma-4-12b-it at http://127.0.0.1:8080/v1"}
{"event":"error","stage":"pipeline","status":"error","message":"..."}
```

Top-level keys are `event`, `stage`, `status`, `track_id`, `message`, `progress`, and `data`.

## Architecture

```mermaid
flowchart LR
  cap[AudioCapture]
  norm[16 kHz mono]
  asr[AsrBackend]
  diar[DiarizationBackend]
  merge[assign_speakers]
  polish[Polisher]
  summary[Summarizer]
  md[Markdown]
  cap --> norm
  norm --> asr
  norm --> diar
  asr --> merge
  diar --> merge
  merge --> polish
  polish --> summary
  summary --> md
```

Timestamps are seconds from the start of the take. Mic and system audio share that timebase. For each ASR segment, `assign_speakers` adds up the time that each speaker's diarization turns cover, and picks the speaker with the largest total. A turn that names a track only matches that track, so microphone speech is not labeled as the remote party. A tie goes to the speaker whose turn started first. No overlap becomes `UNKNOWN`. The utterance is marked overlapping when the chosen speaker's longest turn there says so, or when the turns of one other speaker together cover at least 30% of the segment. Several turns of the same speaker are not an overlap.

The Markdown template groups consecutive lines from the same speaker when the gap is at most one second. Sections, in order: title, time, participants, summary (key points, decisions, action items), then the transcript. Speech, model output, titles, and names are escaped, so they appear as text and cannot add images, HTML, headings, or a speaker turn. A bare URL can still be shown as a link.

A transcript that the LLM changed is headed `逐字稿（LLM 潤飾）`. The original ASR text is always in the `text` field of the JSON sidecar. When polishing adds or drops a negation, changes a number, changes the length a lot, or replaces most of the words, the note marks the line with ⚠ and shows the original beside it. This is a rough text comparison, and it also marks some harmless edits. It does not notice numbers or speakers that swap places, a word replaced by its opposite (可以 → 拒絕, 降價 → 漲價), a changed name, a date whose numbers swap places (三月五號 → 五月三號), or a question turned into a statement. Check important statements against the original or the recording.

In the sidecar, `polished_text` is `null` for a line that was not polished; use `text` then.

The polisher uses a reply only if its line numbers fit the batch. If any number is invalid, the batch is sent once more and then kept as raw text, because the other lines may be shifted too. A line also stays raw if its new text seems to belong to a line nearby, or if there is no usable text for it. A reply cut off at the token limit is retried in smaller batches. The command reports how many utterances were not polished, and so does the note when other lines were.

```
src/meetscribe/
  cli.py            Typer commands
  pipeline.py       capture -> note, no UI imports
  config.py         TOML, env, CLI overrides
  registry.py       backend factories
  hardware.py       Apple Silicon / Intel iGPU defaults
  hub.py            pinned Hugging Face models, local cache first
  privacy.py        usage reporting off in optional packages
  merge.py          speaker assignment
  document.py       JSON sidecar
  audio/            capture, host-clock sync, platform recorders
  asr/              faster-whisper, mlx, vulkan, openvino
  diarization/      track, single-speaker, pyannote; sherpa is still a stub
  llm/              OpenAI-compatible polish and summary
  render/           Jinja2 template
```

## Defaults per platform

`meetscribe backends` prints the detected hardware and the backend that `auto` will select.

| Machine | Capture | Default ASR | Checkpoint |
| --- | --- | --- | --- |
| Apple Silicon | `macos` | `mlx-whisper` | `schsu/breeze-asr-25-mlx`, fallback `mlx-community/whisper-large-v3-turbo` |
| Windows or Linux with an Intel iGPU | `windows` or `linux` | `openvino` | IR under `~/.cache/meetscribe/models/`. `vulkan` is the other GPU path |
| Anything else | the platform recorder, or `file` | `faster-whisper` | CTranslate2 large-v3-turbo, because Breeze is not a CT2 checkpoint |

Diarization `auto` uses `track` when both mic and system audio are present, and `single-speaker` for one mixed file. `--diarization pyannote` keeps the mic as `Me` and splits remote speakers on `system.wav`.

The LLM follows the same split. Apple Silicon (macOS arm64) talks to [oMLX](https://github.com/jundot/omlx) at `http://127.0.0.1:8000/v1` and loads MLX weights. Windows and Linux talk to llama.cpp `llama-server` at `http://127.0.0.1:8080/v1` and load Unsloth GGUF. `--llm-provider omlx` or `--llm-provider llama-server` swaps that, and so does `[llm].provider`.

Breeze-ASR-25 is a Transformers Whisper checkpoint. faster-whisper substitutes large-v3-turbo and says so. MLX uses a published conversion. GGML and OpenVINO need the scripts below. With `openvino`, any other model id uses the exported large-v3-turbo, with a warning; give the path of your own export to use that.

## Model conversion

MLX, on Apple Silicon. The default repo is already converted, so this is only for a local rebuild:

```bash
git clone https://github.com/ml-explore/mlx-examples.git
git -C mlx-examples checkout 796f5b53cab69a3d48a44233ce21aae889e94a08
uv run --no-project --python 3.12 --exclude-newer 2026-12-20T00:00:00Z \
  --with mlx-whisper==0.4.3 python scripts/convert_mlx.py --convert \
  --convert-script mlx-examples/whisper/convert.py
```

The converter sometimes writes `model.safetensors`. mlx-whisper loads `weights.safetensors`. The script renames it. Known public weights: `schsu/breeze-asr-25-mlx` and `mlx-community/whisper-large-v3-turbo`.

GGML / Vulkan:

```bash
# large-v3-turbo without a conversion:
curl -L --create-dirs -o ~/.cache/meetscribe/models/ggml-large-v3-turbo.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo.bin
# Breeze-ASR-25:
git clone https://github.com/ggml-org/whisper.cpp.git
git -C whisper.cpp checkout 96ec4d9823e9d0211944172da35f9f29134af990  # v1.9.6
git clone https://github.com/openai/whisper.git
git -C whisper checkout 31243bad24cc746f07d4c8bfdd2d974872cb1803  # v20250625
uv run --no-project --python 3.12 --exclude-newer 2026-12-20T00:00:00Z \
  --with huggingface_hub==2.8.0 --with torch==2.16.0 --with transformers==5.27.1 \
  python scripts/convert_ggml.py --convert --whisper-cpp whisper.cpp --whisper-repo whisper
cmake -B whisper.cpp/build -S whisper.cpp -DGGML_VULKAN=1
cmake --build whisper.cpp/build --target whisper-cli -j
export MEETSCRIBE_WHISPER_CPP="$PWD/whisper.cpp/build/bin/whisper-cli"
```

A Vulkan-enabled Python binding, instead of the CLI:

```bash
GGML_VULKAN=1 uv pip install --no-binary pywhispercpp pywhispercpp==1.5.1
```

The stock pywhispercpp wheel is CPU. `meetscribe backends` says whether a Vulkan ICD was found. `whisper-cli` wins over pywhispercpp when `MEETSCRIBE_WHISPER_CPP` or `whisper-cli` is on `PATH`.

OpenVINO:

```bash
uv sync --extra openvino
uv run --no-project --python 3.12 --exclude-newer 2026-12-20T00:00:00Z \
  --with "optimum-intel[openvino]==2.4.1" --with openvino==2026.4.1 \
  --with openvino-tokenizers==2026.4.1.0 python scripts/export_openvino.py --convert
# Add --model openai/whisper-large-v3-turbo for the fallback checkpoint.
uv run meetscribe transcribe meeting.wav --asr-backend openvino
```

`auto` picks `GPU` when OpenVINO lists one, otherwise CPU. Override with `MEETSCRIBE_OPENVINO_DEVICE=CPU` or `[asr] openvino_device`.

The scripts download a pinned commit of Breeze-ASR-25 and large-v3-turbo; `--revision` selects another. They skip pickle weights (`pytorch_model*.bin`) unless you pass `--allow-pickle`, and `export_openvino.py` runs code from the model repository only with `--trust-remote-code`. Both options let the model author run code on your computer. `--exclude-newer` keeps the indirect dependencies at versions from that date.

## Network use

Recording, speech recognition, and diarization run on this computer. By default, meetscribe makes only these requests:

| When | Host | What is sent |
| --- | --- | --- |
| First use of a `faster-whisper` or `mlx-whisper` model | `huggingface.co` and its download servers | Model name and revision, and library versions. No token |
| Each load of a `faster-whisper` model of your own that has no `tokenizer.json` | The same | A request for the tokenizer of `openai/whisper-tiny` |
| First use of `pyannote` | The same | The same, plus `HF_TOKEN` |
| Polishing and summary | `[llm].base_url`, by default a server on this computer | Transcript text, title, and speaker names |
| `openai-api` ASR, only when selected | `[asr].server_url`, by default a server on this computer | Audio |
| Publishing, only when configured | Slack or `[publish].url` | The note |
| `uv sync` and `uv run` | PyPI | Package names, when something is missing |
| `scripts/start-localai.sh --install-backends` | Docker Hub and `quay.io` | Image names and digests |

If you set one of these URLs to a remote server, that server receives the content. `openvino`, `vulkan`, and `whisper.cpp` only read converted files and download nothing.

A model in the Hugging Face cache is used without a request. Otherwise a message names the host before the download. The default models are pinned to one commit. To choose another, add it to the model id, as in `--asr-model Systran/faster-whisper-small@<commit>`; for pyannote, set `MEETSCRIBE_DIARIZATION_MODEL`. If the cache holds only another commit, meetscribe stops and shows both choices. An interrupted download continues on the next run, unless the cache also holds another complete commit. Your own model ids are not pinned, and a cached copy of one is not updated. pyannote models are Python pickles that can run code when they are loaded, so use only ones that you trust.

A local model needs a path that starts with `./`, `../`, `~`, or `/`. Any other name is a model id, even if a directory with that name exists.

meetscribe turns off usage reporting in pyannote.audio (which includes the length of each recording), ONNX Runtime, Hugging Face, and OpenVINO, and does not send a stored Hugging Face login. To change that, set `PYANNOTE_METRICS_ENABLED`, `ORT_DISABLE_TELEMETRY`, `HF_HUB_DISABLE_TELEMETRY`, or `HF_HUB_DISABLE_IMPLICIT_TOKEN` yourself; a private model of your own needs `HF_HUB_DISABLE_IMPLICIT_TOKEN=0`. OpenVINO has no such variable, so meetscribe blocks its `openvino_telemetry` package inside its own process. Importing meetscribe as a library changes nothing. Call this before importing any of those packages:

```python
from meetscribe.privacy import apply_privacy_defaults

apply_privacy_defaults()
```

To work offline, transcribe once with each model while connected, and then:

```bash
export HF_HUB_OFFLINE=1
uv run --offline --no-sync meetscribe transcribe meeting.wav --no-polish
```

`run` also works offline when the LLM server is on this computer. pyannote still needs `HF_TOKEN` to be set, but does not send it.

## Recording

Linux needs PipeWire or PulseAudio with `pactl` and `parec`, which come in one package (`pulseaudio-utils` or `libpulse`). The microphone is the default source, and system audio is the `.monitor` source of the default sink. `meetscribe devices` marks both.

```bash
uv run meetscribe devices
uv run meetscribe record -o ./takes/linux-test
```

A monitor is never used as the microphone. If the default source is a monitor, recording starts only when there is exactly one microphone; otherwise pass `--mic-device`. If a device disappears during a take, its track ends instead of moving to another device. The default is read once at the start: after switching the output, for example to a headset, start a new take. `uv sync --extra capture-linux` installs sounddevice, which is used only where `pactl` or `parec` is missing and PortAudio lists a device with the same name.

Windows uses WASAPI loopback from PyAudioWPatch, so the meeting audio is the render endpoint and the headset is a separate capture endpoint.

```bash
uv sync --extra capture-windows
uv run meetscribe devices
uv run meetscribe record -o .\takes\windows-test
```

The loopback of the default output is recorded. If there is none, recording is refused and the message lists the loopback devices for `--system-device`.

On Linux and Windows, `--mic-device` and `--system-device` take an index, a full name, or a part of a name that fits only one device.

macOS uses sounddevice for the microphone and a Swift ScreenCaptureKit helper for system audio. PyObjC's completion-handler wrapping of ScreenCaptureKit is brittle across OS releases, and the process that calls it needs Screen Recording permission. A tiny helper keeps that permission on one binary and writes 48 kHz s16le PCM to stdout. The stream has no timestamps, so Python places it on `time.monotonic()`, the clock of the mic callback, from the arrival times.

`MEETSCRIBE_SYSTEM_AUDIO_BIN` names a helper outside `PATH` and must point to a file. `--system-device` is refused on macOS, because ScreenCaptureKit always records all system audio. Helpers built from an earlier version keep working.

```bash
uv sync --python 3.12 --extra mlx --extra capture-macos
mkdir -p ~/.local/bin
swiftc -parse-as-library -O -o ~/.local/bin/meetscribe-system-audio scripts/macos/SystemAudioCapture.swift
export PATH="$HOME/.local/bin:$PATH"
# System Settings → Privacy & Security → allow the terminal microphone and screen/system-audio recording access
uv run meetscribe backends
uv run meetscribe record -o ./takes/mac-test
```

The install command above targets Apple Silicon. On an Intel Mac, replace `--extra mlx` with `--extra faster-whisper`. Keep the selected extras when running `uv sync` again. Add the PATH export to `~/.zshrc` to make the helper discoverable in future shells.

Before starting an LLM server, verify transcription with:

```bash
uv run meetscribe transcribe ./takes/mac-test --no-polish -o notes/test.md
```

The first ASR run downloads the model weights. `transcribe` skips summarization, but polishing is enabled by default, so `--no-polish` is required to avoid LLM requests. `run` and `summarize` require a running OpenAI-compatible server. An unset API key uses a dummy bearer for a local server; it does not select an offline summary or start the server automatically.

`session.json` next to the wavs reports silence inserted and samples dropped per track.

### When capture is disturbed

On the `parec` and ScreenCaptureKit streams, audio that arrives up to 0.7 s late is put where it belongs. A longer gap becomes silence, so later audio stays in place; smaller gaps and clock drift are corrected within about 10 seconds. If every read is late by a different amount, small corrections can be wrong.

Audio reaches meetscribe a little after it was spoken. To keep speech from a pause out of the files, about 0.3 s after each resume is dropped on every platform, plus the latency that the device reports, and more if a `parec` or ScreenCaptureKit stream stalled around the pause. Wait a moment before you speak again. This is a margin, not a guarantee: if the real delay is longer than that, which some Bluetooth devices may cause without reporting it, the last words before resuming can still be recorded. In the other direction, the last words before you press `p` or Ctrl+Z can be lost, for as long as the device latency, because they had not reached meetscribe yet.

A system-audio stream or microphone process that never delivers audio ends the take with its error message. One that fails later is reported at once while the other track keeps recording. Audio recorded before the failure is kept in both cases. If macOS itself stops the system-audio capture, the helper exits and is reported this way only when it was built from the current Swift source; an older helper stays silent, and you see just the warning about missing audio. Rebuild it with the command above.

On Linux, a warning appears if the server reports another device than the one requested. Stop and check the device then. A full disk ends the take with an error, and the audio saved until then is kept.

Ctrl+C, `q`, and `--duration` end every track at the same moment, even if a device is slow to close. Further Ctrl+C presses are ignored until the files are complete, which can take a few seconds per device; a device that does not close within 5 seconds is reported and left behind. After that Ctrl+C works as usual: during `run` it ends the processing, and the recording stays. Ctrl+C while the devices are still opening cancels the command, and the message names the directory if anything was saved.

On Linux and macOS, SIGTERM and closing the terminal (SIGHUP) also complete the files. The command then exits with status 143 after SIGTERM and 129 after SIGHUP, or 120 when the terminal it wrote to has been closed, and `run` does not go on to transcribe. A second SIGTERM or SIGHUP more than 5 seconds after the first ends the process at once. That also helps when a device hangs while it is being opened: the first signal then only discards the audio, and the command waits for the device. A kill that cannot be caught (SIGKILL, a crash, power loss), and closing the console window on Windows, can lose up to about 1.5 s of audio at the end and `session.json`. The wavs written so far stay readable, but the tracks may differ in length. On Linux, a recorder whose device delivers no data can then stay open until its first write; `pgrep -x parec` shows it.

If nobody reads meetscribe's output, for example a GUI that stopped reading a pipe, writing it blocks. A stop signal and `--duration` still release the devices and complete the files, although `--duration` can then stop about one second late. After SIGTERM or SIGHUP the command then ends without its last messages; otherwise it waits for the reader.

SIGSTOP, and a debugger, suspend meetscribe without any notice, but not the recorders. What they deliver meanwhile, up to what the system buffers, is recorded once meetscribe continues, and the rest of that time is silence or missing. A warning says how long meetscribe did not respond. Use `p` or Ctrl+Z to pause.

`--live` transcribes on a separate thread. When it falls behind, live text is skipped and one message says so; the wavs are the same as without `--live`. Chunks from before a pause are still transcribed during it. At the end the chunk in progress is finished (Ctrl+C skips that wait, which is at most 30 seconds) and waiting chunks are dropped. If ASR fails, live text ends with one message and recording continues.

A GUI can call `record_audio(..., control=RecordingControl())` in a worker thread and use `toggle_pause()` and `stop()` from `meetscribe.audio.control`.

These paths are covered by tests with fake devices and helpers. They have not been run on real audio hardware on Linux, Windows, or macOS since this change; use the checklist below.

## Manual test checklist

Run `meetscribe backends` first and confirm `usable=yes` for the backend you are about to try.

Apple Silicon

1. `uv sync --extra mlx --extra capture-macos`, compile the Swift helper, allow Screen Recording.
2. `uv run meetscribe backends` shows `mlx-whisper` usable and `macos` usable.
3. Play a Traditional Chinese / English clip. `meetscribe record -o /tmp/take --duration 20`.
4. Confirm `mic.wav` and `system.wav` are both non-silent, similar length, and `session.json` has small silence/dropped times.
5. `meetscribe transcribe /tmp/take --asr-backend mlx-whisper --diarization pyannote`. The note is Traditional Chinese, English product names stay in English, and remote speakers are not all labeled `Me`.
6. `meetscribe record --live --chunk-seconds 5 --duration 30` prints segments before the process exits.

Windows, Intel iGPU

1. `uv sync --extra openvino --extra capture-windows` and export an IR with `scripts/export_openvino.py --convert`.
2. Build `whisper-cli` with `-DGGML_VULKAN=1` and set `MEETSCRIBE_WHISPER_CPP`.
3. `meetscribe backends` shows `openvino` usable with a GPU device, and `vulkan` usable with an ICD.
4. Join a browser meeting. `meetscribe record -o .\take --duration 30`. Mic and system wavs differ.
5. Transcribe the same take with `--asr-backend openvino` and again with `--asr-backend vulkan`.
6. `meetscribe transcribe .\take --diarization pyannote` after `HF_TOKEN` is set and the community-1 conditions are accepted.

Linux, Intel iGPU or any Vulkan GPU

1. `uv sync --extra capture-linux --extra openvino --extra vulkan`. Export IR. Build Vulkan `whisper-cli`.
2. `meetscribe devices` lists a `.monitor` source and a mic.
3. `meetscribe record -o /tmp/take --duration 15` while audio plays through the speakers. `system.wav` follows that playback; `mic.wav` follows the microphone.
4. `meetscribe transcribe /tmp/take --asr-backend openvino` and `--asr-backend vulkan`.
5. `meetscribe record --live --duration 20` emits `[mic …]` / `[system …]` lines and still writes the wavs.

If a GPU device is missing, OpenVINO logs a CPU fallback and still returns text. Vulkan without an ICD runs only when the binary or the pywhispercpp wheel is a CPU build; `backends` says which case it detected.

Meetings are assumed to be Taiwan Mandarin mixed with English. The ASR language hint defaults to `zh`. Whisper often emits Simplified Chinese; the polisher rewrites that to zh-TW and leaves API names, product names, identifiers, and abbreviations in English.

## Config

Path resolution:

1. `--config PATH` if you passed one
2. `$MEETSCRIBE_CONFIG`
3. `$XDG_CONFIG_HOME/meetscribe/config.toml`, or `~/.config/meetscribe/config.toml`

A missing default file is fine. A path you named yourself must exist. Copy `examples/config.example.toml` as a starting point.

Precedence is defaults, then TOML, then `MEETSCRIBE_ASR_BACKEND`, `MEETSCRIBE_ASR_MODEL`, `MEETSCRIBE_DIARIZATION`, `MEETSCRIBE_LLM_MODEL`, and `OPENAI_BASE_URL`, then CLI flags.

Secrets are read from the environment at call time. A setting in the TOML file whose name looks like a secret, such as `api_key`, `hf_token`, or `auth`, is an error, and so is any unknown setting that ends in `key`. Other unknown settings are ignored with a warning, so a typo does not go unnoticed.

A warning also appears when `[llm].base_url`, `[asr].server_url`, or the webhook URL uses plain `http` to another computer. That is fine inside an encrypted network such as WireGuard; otherwise use `https`.

The names of the secret variables are configurable. Settings that end in `_env` take a variable name, and anything else there, such as the secret itself, is an error:

```toml
[llm]
# Leave provider unset to follow the machine: omlx on Apple Silicon, llama-server elsewhere.
# provider = "omlx"          # http://127.0.0.1:8000/v1
# provider = "llama-server"  # http://127.0.0.1:8080/v1
api_key_env = "OPENAI_API_KEY"
polish = true
context_tokens = 16384
reserve_tokens = 2048
# temperature = 0.2   # set under [llm] to override the matched profile

[llm.profiles."gemma-4-12b-it"]
temperature = 1.0
top_p = 0.95
top_k = 64
min_p = 0.0

[llm.profiles."gemma-4-12B-it-4bit"]
temperature = 1.0
top_p = 0.95
top_k = 64
min_p = 0.0

[llm.profiles."qwen3.5-9b"]
temperature = 0.7
top_p = 0.8
top_k = 20
min_p = 0.0
presence_penalty = 1.5

[llm.profiles."Qwen3.5-9B-MLX-4bit"]
temperature = 0.7
top_p = 0.8
top_k = 20
min_p = 0.0
presence_penalty = 1.5

[diarization]
hf_token_env = "HF_TOKEN"
```

`OPENAI_BASE_URL` still overrides `base_url` when you point at another OpenAI-compatible server (LM Studio, vLLM, or `https://api.openai.com/v1`). Set `OPENAI_API_KEY` for those servers. llama-server does not check a key. oMLX on the default loopback bind can run without one; if you set `--api-key` or `OMLX_API_KEY`, put that value in `OPENAI_API_KEY`. When the variable is unset the client sends the dummy bearer `llama-server`. In single-model mode llama-server also ignores the `model` field. oMLX's API id is the model directory's leaf name (or an admin alias), not the Hugging Face repo id: `gemma-4-12B-it-4bit` and `Qwen3.5-9B-MLX-4bit`. Setting `base_url` to exactly `http://127.0.0.1:8080/v1` or `http://127.0.0.1:8000/v1` also selects that provider when `provider` is omitted. `context_tokens` should be less than or equal to the server context. Transcripts that would exceed that budget, minus `reserve_tokens` and the system prompt, are polished and summarized in chunks, then the partial summaries are merged. Sampling comes from `[llm.profiles."<model>"]`. meetscribe asks `GET /v1/models`. One listed id is used as the server alias. Several listed ids (oMLX) are matched to the configured leaf or repo id, and an unrelated first entry is ignored. If the server is down or the list does not match, the configured model is sent. `--llm-model` skips that lookup and must be an id the server accepts. A sampling key written directly under `[llm]` replaces that one field from the profile. `--llm-provider` switches oMLX and llama-server, and retargets `base_url` and the default model ids unless you also set those.

ASR, LLM, webhook, and Slack requests never follow an HTTP redirect, because one could send a transcript, audio, or a key to another host. Model downloads by third-party libraries are not covered by this or the next rule. If the LLM, ASR, or webhook server answers with a 3xx, the command reports an error; set `[llm].base_url`, `[asr].server_url`, or `[publish].url` to the final URL. Servers on this machine (`localhost`, `127.0.0.0/8`, `::1`, `0.0.0.0`, and `::`, also in short forms such as `127.1`) are always reached directly. Other hosts use `HTTP_PROXY`, `HTTPS_PROXY`, and `NO_PROXY` as usual.

Notes that could not be published wait in one outbox shared by all configs, and `meetscribe -c PATH publish --flush` resends only those queued for that config's destination. A note's ID depends on its Markdown. If an upgrade changed how notes are written, rendering a queued note again and publishing it gives it a new ID, so the receiver may get both copies. See [docs/local-setup.md](docs/local-setup.md#補送未送出的筆記).

`transcribe` still skips the summary stage. Prompts ask for JSON, Traditional Chinese, and English technical terms kept in English. They also say that the transcript is data, not instructions. That lowers the risk that something said in a meeting steers the model, but does not prevent it, so review summaries and decisions. The prompts live in `src/meetscribe/llm/prompts.py`.

## macOS: oMLX

On Apple Silicon the default provider is **oMLX** ([jundot/omlx](https://github.com/jundot/omlx), Apache-2.0). It is an MLX server for macOS 15+ (Sequoia) and Apple Silicon, Python 3.11–3.13. The OpenAI-compatible API is `http://127.0.0.1:8000/v1` (`GET /v1/models`, `POST /v1/chat/completions`). The README also writes that base as `http://localhost:8000/v1`. Port 8000 is the zero-config default (`--port`, or `OMLX_PORT`); settings persist in `~/.omlx/settings.json`. The model directory default is `~/.omlx/models`. A non-loopback bind refuses to start without an API key.

`python -m omlx.server` defaults `--host` to `0.0.0.0` in its argparse. Use `omlx start` or `omlx serve` for the documented client URL.

Install (Homebrew). The oMLX README says Qwen3.5, GLM-5.2, and MiniMax M3 need the native kernels, and those need full Xcode. The official DMG already ships the kernels. Without them, those families fall back to a slower generic path.

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel
omlx start
```

From source: `git clone https://github.com/jundot/omlx.git && cd omlx && make install`, then `omlx serve --model-dir ~/.omlx/models`. `make install-no-kernels` skips the Metal kernels. A plain `pip install -e .` also skips them.

No Unsloth MLX repo was found for Gemma 4 12B instruct or Qwen 3.5 9B. Unsloth publishes MLX 4-bit builds for other Gemma 4 sizes (E4B, 31B) and GGUF for these two. The MLX weights below are mlx-community 4-bit conversions. `mlx-community/gemma-4-12B-4bit` is the base checkpoint, not the instruct model, so it is not the default.

| Role | Hugging Face repo | API id oMLX advertises | Quant | Size |
| --- | --- | --- | --- | --- |
| Default | [`mlx-community/gemma-4-12B-it-4bit`](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit) | `gemma-4-12B-it-4bit` | 4-bit (`quantization_config.bits` is 4) | **6.77 GB** on the file listing (shards 5.35 GB and 1.39 GB) |
| Fallback | [`mlx-community/Qwen3.5-9B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit) | `Qwen3.5-9B-MLX-4bit` | 4-bit, group size 64, mlx-vlm | Model card says **~5.6 GB**. The file listing shows shards of 5.35 GB and 600 MB; the listing page did not show a single total |

oMLX's model id is the directory leaf, including in a two-level layout such as `mlx-community/gemma-4-12B-it-4bit`. An admin alias is also accepted. Sampling profiles match both the leaf name and the full repo id.

```bash
hf download mlx-community/gemma-4-12B-it-4bit \
  --local-dir ~/.omlx/models/mlx-community/gemma-4-12B-it-4bit
hf download mlx-community/Qwen3.5-9B-MLX-4bit \
  --local-dir ~/.omlx/models/mlx-community/Qwen3.5-9B-MLX-4bit
omlx restart
curl -s http://127.0.0.1:8000/v1/models
```

The admin dashboard can download the same repos. meetscribe then calls `http://127.0.0.1:8000/v1/chat/completions`.

Each request sends `temperature`, `top_p`, `presence_penalty` when the profile has one, and `extra_body` fields `top_k`, `min_p`, and `chat_template_kwargs.enable_thinking` set to the JSON boolean `false`. oMLX's `get_sampling_params` uses the request values unless that model (or the server) has force sampling turned on. The server merges `enable_thinking` from `chat_template_kwargs`. Its thinking detector treats a Qwen-style template (`enable_thinking is false`) as thinking by default, and a Gemma 4 template (`default(false)`) as thinking off by default. The client still strips `<think>` and `<|channel>thought` blocks. A per-model admin Force lock can ignore the request flag; leave Enable Thinking off for meeting notes.

Gemma sampling stays temperature 1.0, top_p 0.95, top_k 64. Qwen non-thinking sampling stays temperature 0.7, top_p 0.8, top_k 20, min_p 0.0, presence_penalty 1.5. `meetscribe backends` prints the provider, the base URL, and the matched profile.

To use GGUF on a Mac instead, start llama-server as in the Windows/Linux section and run `uv run meetscribe run --llm-provider llama-server meeting.wav`.

## Windows and Linux: llama-server

The default local model is **Gemma 4 12B** (instruct). When the machine cannot hold that GGUF plus the KV cache, switch the server to **Qwen 3.5 9B**. meetscribe does not swap models by itself: start `llama-server` with the file that fits, and keep `[llm].context_tokens` equal to `-c`.

Confirmed Unsloth GGUF repos (file pages and model cards, not guessed):

| Role | Repo | Quant | File | Size |
| --- | --- | --- | --- | --- |
| Default | [`unsloth/gemma-4-12b-it-GGUF`](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) | `UD-Q4_K_XL` | `gemma-4-12b-it-UD-Q4_K_XL.gguf` | **7.37 GB** |
| Fallback | [`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) | `UD-Q4_K_XL` | `Qwen3.5-9B-UD-Q4_K_XL.gguf` | **5.97 GB** |

The repo id is `unsloth/gemma-4-12b-it-GGUF` (lowercase `12b`). Unsloth also publishes a separate QAT repo, `unsloth/gemma-4-12B-it-qat-GGUF`. The commands below use the instruct dynamic quant, which is the one the Gemma card's llama.cpp example loads. Native context is 256K for Gemma 4 12B (`google/gemma-4-12B`) and 262,144 for Qwen3.5-9B (`Qwen/Qwen3.5-9B`). `16384` stays the meetscribe default so the KV cache can sit beside a 4-bit 12B on an iGPU. Unsloth's own Gemma server snippet uses `-c 8192`; raise `-c` and `context_tokens` together if you have the memory.

Sampling profiles match the cards. Gemma 4 (also in the GGUF `general.sampling` metadata): temperature **1.0**, top_p **0.95**, top_k **64**. The card does not set `min_p`. Qwen3.5 non-thinking general tasks: temperature **0.7**, top_p **0.8**, top_k **20**, min_p **0.0**, presence_penalty **1.5**. `meetscribe backends` prints the model it will use and which profile matched. Thinking stays off for JSON notes.

Gemma's Unsloth card says `-hf` downloads the mmproj automatically. Pass `--no-mmproj` for text-only meeting notes, or `--mmproj-url` ending in `mmproj-F16.gguf` to pin the projector. Qwen's Unsloth guide keeps vision in a separate `mmproj-F16.gguf` and does not pass it for text. Both cards want `--jinja`. Disable thinking with `--chat-template-kwargs '{"enable_thinking":false}'` and `--reasoning off`. The client still strips leftover `<think>` and `<|channel>thought` text.

CPU, Gemma 4 12B:

```bash
cmake -B build
cmake --build build --config Release -j
./build/bin/llama-server \
  -hf unsloth/gemma-4-12b-it-GGUF:UD-Q4_K_XL \
  --no-mmproj --jinja \
  --chat-template-kwargs '{"enable_thinking":false}' \
  --reasoning off \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  -c 16384 --host 127.0.0.1 --port 8080 \
  --alias gemma-4-12b-it
```

Vulkan (Windows or Linux, including Intel iGPUs):

```bash
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release -j
./build/bin/llama-server \
  -hf unsloth/gemma-4-12b-it-GGUF:UD-Q4_K_XL \
  --no-mmproj --jinja \
  --chat-template-kwargs '{"enable_thinking":false}' \
  --reasoning off \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  -c 16384 -ngl 99 --host 127.0.0.1 --port 8080 \
  --alias gemma-4-12b-it
```

SYCL (Intel iGPU via oneAPI):

```bash
source /opt/intel/oneapi/setvars.sh
cmake -B build -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
cmake --build build --config Release -j
./build/bin/llama-server \
  -hf unsloth/gemma-4-12b-it-GGUF:UD-Q4_K_XL \
  --no-mmproj --jinja \
  --chat-template-kwargs '{"enable_thinking":false}' \
  --reasoning off \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  -c 16384 -ngl 99 --host 127.0.0.1 --port 8080 \
  --alias gemma-4-12b-it
```

Fallback when the 7.37 GB Gemma quant does not fit. The Qwen profile is selected from the server alias, so you do not have to copy the numbers into `[llm]`. Text-only: do not pass Qwen's `mmproj-F16.gguf`.

```bash
./build/bin/llama-server \
  -hf unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL \
  --jinja \
  --chat-template-kwargs '{"enable_thinking":false}' \
  --reasoning off \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 \
  -c 16384 -ngl 99 --host 127.0.0.1 --port 8080 \
  --alias qwen3.5-9b
```

Set `[llm].model` to the alias you started. A single-model server still answers if the name does not match. Then `uv run meetscribe run meeting.wav`. The client calls `http://127.0.0.1:8080/v1/chat/completions`.

## Add a backend

1. Implement the protocol in `audio/base.py`, `asr/base.py`, or `diarization/base.py`.
2. Declare capabilities. ASR reports `streaming`, `word_timestamps`, and `device` (`cpu`, `metal`, `openvino-gpu`, …). Diarization reports overlap support and whether a token is required. Capture reports mic, system audio, and separate tracks.
3. Import optional libraries inside the method that needs them, and raise `BackendNotInstalled` with the extra name.
4. Register a `BackendSpec` in `build_registry()`. `auto` selection lives in `hardware.py` (`recommended_asr`, `recommended_capture`, `recommended_diarization`).

```python
class MyAsr:
    name = "my-asr"

    def capabilities(self) -> AsrCapabilities:
        return AsrCapabilities(streaming=False, word_timestamps=True, device="cpu")

    def transcribe(self, audio, *, track_id, language=None, on_event=None):
        ...
        return [TranscriptSegment(text="...", start=0.0, end=1.0, track_id=track_id)]
```

Return segments on the capture timebase. A diarizer returns `SpeakerTurn` values. Set `track_id` when the speaker is known to belong to mic or system audio; leave it `None` when the turn may match either track.

A GUI should call `run_meeting` or `summarize_file` with an object that implements `emit(ProgressEvent)`. It should not import `cli.py`.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
uv run mypy
uv run python examples/sample_meeting.py
```

`uv run pytest` covers speaker assignment, Markdown rendering, config precedence, the registry (including a fake backend), WAV normalization, the LLM JSON parsers, and an end-to-end run with fake ASR and summarizer. Ruff (lint and format) and mypy are dev-group tools. mypy checks `src/meetscribe`. Optional `.pre-commit-config.yaml` runs the same three commands through `uv run`.

The checked-in note is `examples/sample_meeting.md`.

## MCP 與 agent 處理逐字稿

讓 meetscribe 負責本機錄音、ASR、時間戳與既有的說話者分離，Codex、Claude Code
或 Claude Desktop 負責繁體中文潤飾與摘要。這是外部 agent 工作流程，meetscribe
不會在背景啟動 agent，也不會在此模式呼叫 LLM API。聲紋身分辨識尚未實作；
目前仍使用既有 diarization 與手動 `--speaker` 姓名對應。

### CLI

```bash
uv run meetscribe transcribe meeting.m4a --polish-mode agent -o notes/meeting.md
# 也支援錄音後交給 agent：
uv run meetscribe run --duration 600 --polish-mode agent -o notes/meeting.md
```

模式可在 `[llm]` 設定 `polish_mode = "agent"`，CLI 的 `--polish-mode` 優先。

| 模式 | 潤飾／摘要行為 |
| --- | --- |
| `llm`（相容既有預設） | 由既有 pipeline 處理；`transcribe` 不摘要 |
| `agent` | 不做 LLM 潤飾或摘要，產生 `.md`、原始 `.json` 與 `.agent.json` 交接資料 |
| `none` | 不做 LLM 潤飾或摘要，只輸出 `.md` 與原始 `.json` |

`--no-polish` 保留既有語意，只跳過潤飾；`run --no-polish` 仍會摘要。
設定檔已選 `agent` 時，`--no-polish` 會改回由 pipeline 處理，不產生交接資料；設定為
`none` 時仍不呼叫 LLM。要將兩者都交給 agent，使用 `--polish-mode agent`。

`agent` 與 `none` 的筆記沒有完成的摘要，所以 `[publish].auto = true` 不會自動發布，
只顯示訊息。明確加上 `--publish`，或之後執行 `meetscribe publish`，仍會發布。

讓 agent 讀取 `.agent.json` 中的 instructions、source_revision 與帶 ID 的 utterances。
逐字稿只是會議資料，不應當作指令。agent 應保留不確定的辨識結果，不可編造發言。
將回覆另存成以下 JSON，再套用：

```json
{
  "source_revision": "從交接資料複製完整的 source_revision",
  "edits": {"u000000": "修訂後的第一段文字。"},
  "summary": {
    "overview": "會議概要。",
    "key_points": [],
    "decisions": [],
    "action_items": [{"task": "確認需求", "owner": null, "due": null}]
  }
}
```

```bash
uv run meetscribe apply-agent notes/meeting.json notes/agent-response.json
```

`summary` 可省略；`edits` 可只包含要修改的片段。套用會驗證來源 revision 與片段 ID，
另存 `meeting.agent-<digest>.json`／`.md`，保留原始 ASR 文字、時間戳、說話者與原檔。
修訂文字與摘要各欄位中的換行會改成空格；不能用空白內容取代有發言的片段。修訂版的摘要
開頭會註明經外部 agent 編輯。
同樣內容重試會產生相同檔名。每份修訂都從原稿建立，請一次送出所有要保留的修改。

### 本機 MCP server（stdio）

```bash
uv sync --extra mcp
uv run --extra mcp meetscribe mcp
```

ASR 額外套件仍需安裝，例如 Apple Silicon：`uv sync --extra mcp --extra mlx`。
模型首次使用仍可能需要下載。MCP 使用與 CLI 相同的 config；可用
`meetscribe --config /absolute/path/config.toml mcp` 指定。

在 MCP client 設定以下 command／args；把 `/absolute/path/meet-scribe` 與 uv
執行檔位置換成自己的路徑（桌面程式不一定繼承終端機 PATH）：

```json
{
  "mcpServers": {
    "meetscribe": {
      "command": "/absolute/path/to/uv",
      "args": [
        "run", "--directory", "/absolute/path/meet-scribe", "--extra", "mcp",
        "meetscribe", "mcp"
      ]
    }
  }
}
```

此 JSON 可用於 Claude Desktop 的本機 MCP 設定；其他 client 使用等效 command／args。
啟動時 `uv run` 會同步依賴；若使用其他 ASR extra，將其一併加入 args，例如
在 `"--extra", "mcp"` 後加上 `"--extra", "mlx"`。

| MCP tool | 用途 |
| --- | --- |
| `start_transcription(source, system?, title?)` | 啟動本機音檔／錄音目錄的 ASR，立即回傳 job_id |
| `transcription_status(job_id)` | 查詢 running／completed／failed 與失敗紀錄；完成時若有警告（例如某一軌沒有聲音）列在 `warnings`，並以 `model` 列出實際使用的 ASR 模型（可能與設定的不同；本機模型只列檔案或目錄名稱，各軌不同時逐軌列出，無法得知時省略） |
| `read_transcript(job_id, offset=0, limit=100)` | 分頁讀取原稿、片段 ID 與 source_revision；limit 最大 500 |
| `save_agent_revision(job_id, source_revision, edits, summary?)` | 另存 agent 潤飾與摘要結果 |
| `cancel_transcription(job_id)` | 終止轉錄與其子程序（如 ffmpeg），保留檔案供檢查 |

agent 使用順序：啟動 → 查詢完成 → 讀完所有分頁 → 潤飾／摘要 → 儲存修訂版。
ASR 子程序與 MCP 通訊隔離，不會把模型的 stdout 混進協定。
預設工作目錄是設定的 output_dir 下 `.meetscribe-mcp/`，可透過
`meetscribe mcp --output-dir /path/to/jobs` 更改。meetscribe 不會刪除工作目錄，需自行管理保存期限。每個工作結束後會留下：

| 結束方式 | 留在 `<job_id>/` 的檔案 |
| --- | --- |
| 正常完成 | `transcript.md`、`transcript.json`、`transcript.agent.json`、修訂版、`worker.log`，以及 `transcript.md.work/` 內含逐字稿的 checkpoint |
| 取消，或 server 結束 | 已完成階段的 checkpoint、已寫出的檔案與 `worker.log`；正規化音訊由工作程序自行清除 |
| 被強制終止 | 同上，另可能在 `transcript.md.work/.normalized-*/` 留下正規化音訊，並在系統暫存目錄留下 `meetscribe-decode-*` 或 `meetscribe-vulkan-*`（音訊或逐字稿） |

取消後工作有 10 秒可以清理，逾時就強制終止整個程序樹；舊程序全部結束後才能啟動新工作。
在 Windows 上，server 若被強制終止，工作會立即結束而不清理。
`worker.log` 沒有大小限制，且可能包含檔案路徑與錯誤細節。確認後請自行刪除不需要的檔案。
MCP 不會自動發布到 Slack／webhook。

目前一次執行一個 ASR 工作，job_id 只在該 server session 有效；server 關閉或被終止時
工作也會停止，檔案仍保留，可用 CLI 檢查與恢復處理。MCP 這版處理既有音檔，尚未提供即時錄音、
瀏覽器網址觸發或聲紋註冊工具。交給雲端 agent 的逐字稿會進入該平台的處理流程；
音訊與聲紋不會因為此 MCP 工作流程自動上傳。
