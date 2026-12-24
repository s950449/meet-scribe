from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from meetscribe.asr import faster_whisper as ct2
from meetscribe.asr.faster_whisper import (
    BUILTIN_CT2_REPOS,
    CT2_ALIASES,
    FasterWhisperAsr,
    resolve_ct2_model,
)
from meetscribe.asr.mlx_whisper import MlxWhisperAsr
from meetscribe.asr.models import (
    BREEZE,
    MLX_REPOS,
    TURBO,
    resolve_ggml_file,
    resolve_mlx_repo,
    resolve_openvino_dir,
)
from meetscribe.config import AppConfig
from meetscribe.diarization import pyannote
from meetscribe.diarization.pyannote import PyannoteDiarizer
from meetscribe.errors import MeetscribeError, ModelMissing
from meetscribe.hub import PINNED_REVISIONS, fetch_snapshot, local_path, model_version
from meetscribe.pipeline import _asr_model, _diarization_model
from meetscribe.privacy import ENV_DEFAULTS, apply_privacy_defaults
from meetscribe.types import AudioTrack

SMALL = "Systran/faster-whisper-small"
SOURCE = str(Path(__file__).parents[1] / "src")
OTHER = "f" * 40
MAIN = "a" * 40


class FakeHub:
    """huggingface_hub with a cache on disk. ``calls`` holds the requests to the network.

    Like the real library, a download first saves the commit of a branch and the list of
    files. A cached copy that lacks a listed file is then refused; without a list, as after
    a download by an older version, any copy is returned.
    """

    def __init__(self, cache: Path) -> None:
        self.cache = cache
        self.calls: list[tuple[str, str, object]] = []
        self.files = ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"]
        self.error: BaseException | None = None
        self.error_after: int | None = None  # Files stored before the error; None: no contact.
        self.listed: dict[Path, list[str]] = {}

    def folder(self, repo: str, revision: str) -> Path:
        return self.cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision

    def store(self, repo: str, revision: str, files: list[str] | None = None) -> Path:
        folder = self.folder(repo, revision)
        for name in self.files if files is None else files:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(b"x")
        return folder

    def snapshot_download(
        self,
        repo: str,
        *,
        revision: str,
        allow_patterns: list[str],
        local_files_only: bool = False,
        token: object = None,
    ) -> str:
        ref = self.cache / ("models--" + repo.replace("/", "--")) / "refs" / revision
        if local_files_only:
            folder = self.folder(repo, ref.read_text() if ref.exists() else revision)
            if not folder.exists():
                raise FileNotFoundError("not cached")
            if any(not (folder / name).exists() for name in self.listed.get(folder, [])):
                raise FileNotFoundError("incomplete")
            return str(folder)
        self.calls.append((repo, revision, token))
        if self.error is not None and self.error_after is None:
            raise self.error
        commit = MAIN if revision == "main" else revision
        if commit != revision:
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(commit)
        self.listed[self.folder(repo, commit)] = list(self.files)
        folder = self.store(repo, commit, self.files[: self.error_after])
        if self.error is not None:
            raise self.error
        return str(folder)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch) -> FakeHub:
    fake = FakeHub(tmp_path / "hub")
    module = ModuleType("huggingface_hub")
    module.snapshot_download = fake.snapshot_download
    constants = ModuleType("huggingface_hub.constants")
    constants.HF_HUB_CACHE = str(fake.cache)
    constants.HF_HUB_OFFLINE = False
    constants.ENDPOINT = "https://huggingface.co"
    module.constants = constants
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", constants)
    return fake


@pytest.fixture
def loaded(monkeypatch) -> list[str]:
    """The paths that faster-whisper was asked to load."""

    paths: list[str] = []

    class WhisperModel:
        def __init__(self, path: str, **kwargs: object) -> None:
            paths.append(path)

        def transcribe(self, audio: str, **kwargs: object) -> tuple[list, SimpleNamespace]:
            return [], SimpleNamespace(language="zh")

    module = ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return paths


def _fetch(model: str, events: list | None = None, **kwargs: object) -> Path:
    return fetch_snapshot(
        model,
        ["*"],
        required=("config.json", "model.bin"),
        stage="asr",
        setting="[asr].model",
        on_event=None if events is None else events.append,
        **kwargs,
    )


def test_every_built_in_model_has_a_pinned_commit() -> None:
    models = {*CT2_ALIASES.values(), *BUILTIN_CT2_REPOS.values(), *MLX_REPOS.values()}
    assert models | {pyannote.DEFAULT_MODEL} == set(PINNED_REVISIONS)
    assert all(len(revision) == 40 for revision in PINNED_REVISIONS.values())


def test_missing_model_is_downloaded_once_with_a_message(hub: FakeHub) -> None:
    events: list = []
    path = _fetch(SMALL, events)
    # No stored token goes to a public repository.
    assert hub.calls == [(SMALL, PINNED_REVISIONS[SMALL], False)]
    assert "https://huggingface.co" in events[0].message
    assert _fetch(SMALL, events) == path
    assert len(hub.calls) == len(events) == 1


def test_download_is_announced_without_an_event_sink(hub: FakeHub, capsys) -> None:
    _fetch(SMALL)
    captured = capsys.readouterr()
    assert "https://huggingface.co" in captured.err
    assert captured.out == ""


def test_incomplete_cache_is_completed(hub: FakeHub) -> None:
    folder = hub.store(SMALL, PINNED_REVISIONS[SMALL], ["config.json"])
    (folder / "model.bin").symlink_to(folder / "gone")
    hub.files = ["config.json"]
    with pytest.raises(ModelMissing, match=r"has no model\.bin"):
        _fetch(SMALL, [])
    assert len(hub.calls) == 1


@pytest.mark.parametrize("repo", [SMALL, "acme/faster-whisper-small"])
@pytest.mark.parametrize("stored", [1, 2, 3])
def test_failed_download_is_resumed(hub: FakeHub, repo: str, stored: int) -> None:
    hub.error, hub.error_after = OSError("connection lost"), stored
    for _ in range(2):
        with pytest.raises(ModelMissing, match="connection lost"):
            _fetch(repo, [])
    hub.error = hub.error_after = None
    events: list = []
    path = _fetch(repo, events)
    assert sorted(item.name for item in path.iterdir()) == sorted(hub.files)
    assert "is incomplete in the local cache" in events[0].message
    assert _fetch(repo) == path
    assert len(hub.calls) == 3


class Panic(BaseException):
    """Like the exception of a panic in hf_xet, which is written in Rust."""


@pytest.mark.parametrize("kind", [Exception, RuntimeError, Panic])
def test_any_download_failure_is_reported_without_secrets(hub: FakeHub, kind: type) -> None:
    hub.error = kind(
        "Server disconnected: GET https://user:pw@cdn.example/blob?X-Amz-Signature=signed "
        "/blob?sig=signed 'Authorization: Bearer other' hf_stored mytoken"
    )
    with pytest.raises(ModelMissing) as caught:
        _fetch(SMALL, [], token="mytoken")
    text = str(caught.value)
    assert f"{kind.__name__}: Server disconnected: GET https://cdn.example " in text
    for secret in ("pw", "signed", "other", "hf_stored", "mytoken"):
        assert secret not in text


@pytest.mark.parametrize("kind", [KeyboardInterrupt, SystemExit])
def test_stopping_a_download_is_not_an_error(hub: FakeHub, kind: type) -> None:
    hub.error = kind()
    with pytest.raises(kind):
        _fetch(SMALL, [])


def test_other_cached_revision_is_reported_and_not_replaced(hub: FakeHub) -> None:
    cached = hub.store(SMALL, OTHER)
    with pytest.raises(ModelMissing) as caught:
        _fetch(SMALL)
    text = str(caught.value)
    assert f"{SMALL}@{OTHER}" in text
    assert f"{SMALL}@{PINNED_REVISIONS[SMALL]}" in text
    assert hub.calls == []
    assert _fetch(f"{SMALL}@{OTHER}") == cached
    assert hub.calls == []
    _fetch(f"{SMALL}@{PINNED_REVISIONS[SMALL]}")
    assert len(hub.calls) == 1


def test_own_model_gets_no_pinned_revision(hub: FakeHub) -> None:
    _fetch("acme/faster-whisper-small")
    assert hub.calls == [("acme/faster-whisper-small", "main", None)]


def test_offline_and_failed_downloads_are_clear(hub: FakeHub) -> None:
    hub.error = OSError("no route")
    with pytest.raises(ModelMissing, match="no route"):
        _fetch(SMALL)
    sys.modules["huggingface_hub.constants"].HF_HUB_OFFLINE = True
    hub.calls.clear()
    with pytest.raises(ModelMissing, match="HF_HUB_OFFLINE"):
        _fetch(SMALL)
    assert hub.calls == []


def test_faster_whisper_keeps_one_model_per_backend(
    hub: FakeHub, loaded: list[str], tmp_path: Path
) -> None:
    asr = FasterWhisperAsr(model="small", fallback_model=TURBO)
    for _ in range(3):
        asr.transcribe(tmp_path / "chunk.wav", track_id="mic")
    assert loaded == [str(hub.folder(SMALL, PINNED_REVISIONS[SMALL]))]
    assert len(hub.calls) == 1


@pytest.mark.parametrize(
    ("name", "missing"),
    [
        ("small", "tokenizer.json"),
        ("small", "vocabulary.txt"),
        ("turbo", "preprocessor_config.json"),
        ("large-v3", "preprocessor_config.json"),
        ("distil-large-v3", "preprocessor_config.json"),
    ],
)
def test_pinned_snapshot_needs_all_its_files(
    hub: FakeHub, loaded: list[str], name: str, missing: str
) -> None:
    repo = BUILTIN_CT2_REPOS[name]
    hub.files.append("preprocessor_config.json")
    # An older library left no list of files, so only meetscribe can notice.
    folder = hub.store(repo, PINNED_REVISIONS[repo])
    (folder / missing).unlink()
    constants = sys.modules["huggingface_hub.constants"]
    constants.HF_HUB_OFFLINE = True
    with pytest.raises(ModelMissing, match=f"incomplete.*{missing.split('.')[0]}.*OFFLINE"):
        ct2._load_model(name, "cpu", "int8")
    assert loaded == hub.calls == []
    constants.HF_HUB_OFFLINE = False
    ct2._load_model(name, "cpu", "int8")
    assert (folder / missing).exists()
    assert loaded == [str(folder)]


def test_older_cache_of_a_small_model_is_used_offline(hub: FakeHub, loaded: list[str]) -> None:
    folder = hub.store(SMALL, PINNED_REVISIONS[SMALL])  # It never had a preprocessor file.
    sys.modules["huggingface_hub.constants"].HF_HUB_OFFLINE = True
    ct2._load_model("small", "cpu", "int8")
    assert loaded == [str(folder)]


def test_faster_whisper_loads_a_local_directory(
    hub: FakeHub, loaded: list[str], tmp_path: Path
) -> None:
    events: list = []
    asr = FasterWhisperAsr(model=str(tmp_path), fallback_model=TURBO)
    asr.transcribe(tmp_path / "a.wav", track_id="mic", on_event=events.append)
    assert loaded == [str(tmp_path)]
    assert hub.calls == []
    assert any("tokenizer.json" in event.message for event in events)


def test_builtin_name_with_a_revision(hub: FakeHub, loaded: list[str]) -> None:
    assert resolve_ct2_model(f"small@{OTHER}", TURBO) == (f"small@{OTHER}", None)
    ct2._load_model(f"small@{OTHER}", "cpu", "int8")
    assert hub.calls == [(SMALL, OTHER, False)]


def test_mlx_gets_a_local_path(hub: FakeHub, monkeypatch, tmp_path: Path) -> None:
    hub.files = ["config.json", "weights.safetensors"]
    paths: list[object] = []

    def transcribe(audio: str, *, path_or_hf_repo: str, **kwargs: object) -> dict[str, object]:
        paths.append(path_or_hf_repo)
        return {}

    monkeypatch.setattr("meetscribe.asr.mlx_whisper._load_transcribe", lambda: transcribe)
    asr = MlxWhisperAsr(model=BREEZE, fallback_model=TURBO)
    asr.transcribe(tmp_path / "a.wav", track_id="mic")
    asr.transcribe(tmp_path / "a.wav", track_id="mic")
    repo = MLX_REPOS[BREEZE]
    assert paths == [str(hub.folder(repo, PINNED_REVISIONS[repo]))] * 2
    assert len(hub.calls) == 1


def test_only_explicit_paths_are_local(tmp_path: Path, monkeypatch) -> None:
    for name in ("./m", "../m", "~/m", ".", "..", str(tmp_path)):
        assert local_path(name) is not None
    for name in ("m", "a/m", ".hidden", "", BREEZE):
        assert local_path(name) is None

    monkeypatch.chdir(tmp_path)
    (tmp_path / BREEZE).mkdir(parents=True)
    models = tmp_path / "models"
    (models / "breeze-asr-25-ov").mkdir(parents=True)
    (models / "breeze-asr-25-ov" / "generation_config.json").write_text("{}")
    (models / "ggml-breeze-asr-25.bin").write_bytes(b"ggml")
    results = [
        resolve_ct2_model(BREEZE, TURBO),
        resolve_mlx_repo(BREEZE, TURBO),
        resolve_ggml_file(BREEZE, TURBO, models),
        resolve_openvino_dir(BREEZE, TURBO, models),
    ]
    assert [str(value) for value, _ in results] == [
        CT2_ALIASES[TURBO],
        MLX_REPOS[BREEZE],
        str(models / "ggml-breeze-asr-25.bin"),
        str(models / "breeze-asr-25-ov"),
    ]
    assert all(note and f"./{BREEZE}" in note for _, note in results)

    local = str(tmp_path.resolve() / BREEZE)
    assert resolve_ct2_model(f"./{BREEZE}", TURBO) == (local, None)
    assert resolve_mlx_repo(f"./{BREEZE}", TURBO) == (local, None)
    with pytest.raises(ModelMissing, match="not found"):
        resolve_mlx_repo("./missing-mlx", TURBO)


@pytest.fixture(params=["./name", "./a/b", "../name", "~/name", "absolute"])
def own_model(request, hub: FakeHub, tmp_path: Path, monkeypatch) -> tuple[str, Path]:
    """What the user wrote, and the directory that it names. The Hub refuses each request."""

    hub.error = AssertionError("a local model must not reach the Hub")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    given = str(tmp_path / "models" / "x") if request.param == "absolute" else request.param
    folder = Path(given).expanduser()
    folder.mkdir(parents=True)
    (folder / "tokenizer.json").write_text("{}")
    return given, folder.resolve()


def test_own_model_path_never_reaches_the_hub(
    own_model, hub: FakeHub, loaded: list[str], pipelines: list, tmp_path: Path, monkeypatch
) -> None:
    given, folder = own_model
    audio = tmp_path / "a.wav"
    config = AppConfig()
    config.asr.model = given

    FasterWhisperAsr(model=given, fallback_model=TURBO).transcribe(audio, track_id="mic")
    assert loaded == [str(folder)]

    paths: list[str] = []
    mlx = ModuleType("mlx_whisper")
    mlx.transcribe = lambda audio, *, path_or_hf_repo, **kwargs: paths.append(path_or_hf_repo) or {}
    monkeypatch.setitem(sys.modules, "mlx_whisper", mlx)
    MlxWhisperAsr(model=given, fallback_model=TURBO).transcribe(audio, track_id="mic")
    assert paths == [str(folder)]

    monkeypatch.setenv(pyannote.MODEL_ENV, given)
    config.diarization.backend = "pyannote"
    PyannoteDiarizer().diarize([AudioTrack("mic", audio, 16000, 1, 1.0)])
    assert pipelines == [((str(folder),), {})]

    assert hub.calls == []
    recorded = [_asr_model(config, name)[0] for name in ("faster-whisper", "mlx-whisper")]
    assert [*recorded, _diarization_model(config)] == [str(folder)] * 3

    (folder / "openvino_model.xml").write_text("")
    (folder / "openvino_encoder_model.xml").write_text("")
    assert resolve_openvino_dir(given, TURBO, tmp_path) == (folder, None)
    (folder / "ggml.bin").write_bytes(b"ggml")
    assert resolve_ggml_file(f"{given}/ggml.bin", TURBO, tmp_path) == (folder / "ggml.bin", None)


def test_unknown_home_directory_is_a_normal_error() -> None:
    model = "~no-such-user-here/x"
    for call in (
        local_path,
        model_version,
        lambda name: FasterWhisperAsr(model=name, fallback_model=TURBO),
        lambda name: MlxWhisperAsr(model=name, fallback_model=TURBO),
        lambda name: PyannoteDiarizer(model=name),
        lambda name: resolve_ggml_file(name, TURBO, Path()),
        lambda name: resolve_openvino_dir(name, TURBO, Path()),
    ):
        with pytest.raises(ModelMissing, match="Model path not found: ~no-such-user-here/x"):
            call(model)


def test_library_log_lines_lose_signed_urls(hub: FakeHub, monkeypatch) -> None:
    # The handler is on the parent, as in the library. Its filters would do; the parent's not.
    lines: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    parent = logging.getLogger("huggingface_hub")
    child = logging.getLogger("huggingface_hub.file_download")
    monkeypatch.setattr(parent, "handlers", [handler])
    download = hub.snapshot_download

    def noisy(*args: object, **kwargs: object) -> str:
        if not kwargs.get("local_files_only"):
            url = "https://cdn.example/f?X-Amz-Signature=secret"
            child.warning("Error while downloading from %s: %s", url, f"at {url}")
            child.warning(f"Retrying {url} at 50%")
        return download(*args, **kwargs)

    monkeypatch.setattr(sys.modules["huggingface_hub"], "snapshot_download", noisy)
    _fetch(SMALL, [])
    assert len(lines) == 2 and "secret" not in "".join(lines)
    assert "https://cdn.example" in lines[0] and "50%" in lines[1]
    assert child.filters == parent.filters == []


@pytest.mark.parametrize("name", ["httpx2", "httpcore.http11", "httpcore2.http11"])
def test_debug_lines_of_the_http_client_lose_signed_urls(
    hub: FakeHub, monkeypatch, caplog, name: str
) -> None:
    logger = logging.getLogger(name)
    download = hub.snapshot_download

    def noisy(*args: object, **kwargs: object) -> str:
        if not kwargs.get("local_files_only"):
            headers = [(b"Location", b"https://cdn.example/f?X-Amz-Signature=secret")]
            logger.debug(f"receive_response_headers.complete return_value={headers!r}")
        return download(*args, **kwargs)

    monkeypatch.setattr(sys.modules["huggingface_hub"], "snapshot_download", noisy)
    with caplog.at_level(logging.DEBUG, logger=name):
        _fetch(SMALL, [])
    assert "https://cdn.example" in caplog.text and "secret" not in caplog.text
    assert logger.filters == []


def test_revision_of_the_original_is_not_used_for_a_conversion() -> None:
    with pytest.raises(ModelMissing, match=CT2_ALIASES[TURBO]):
        resolve_ct2_model(f"{TURBO}@{OTHER}", TURBO)
    with pytest.raises(ModelMissing, match=MLX_REPOS[BREEZE]):
        resolve_mlx_repo(f"{BREEZE}@{OTHER}", TURBO)


@pytest.fixture
def pipelines(monkeypatch) -> list[tuple[tuple, dict]]:
    calls: list[tuple[tuple, dict]] = []

    class Pipeline:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> object:
            calls.append((args, kwargs))
            return lambda path: []

    audio = ModuleType("pyannote.audio")
    audio.Pipeline = Pipeline
    monkeypatch.setitem(sys.modules, "pyannote", ModuleType("pyannote"))
    monkeypatch.setitem(sys.modules, "pyannote.audio", audio)
    return calls


def test_pyannote_default_is_pinned_and_loaded_from_disk(
    hub: FakeHub, pipelines: list, tmp_path: Path
) -> None:
    hub.files = list(pyannote.MODEL_FILES)
    track = AudioTrack("mic", tmp_path / "mic.wav", 16000, 1, 1.0)
    PyannoteDiarizer(hf_token="hf_x").diarize([track])
    revision = PINNED_REVISIONS[pyannote.DEFAULT_MODEL]
    assert hub.calls == [(pyannote.DEFAULT_MODEL, revision, "hf_x")]
    config = hub.folder(pyannote.DEFAULT_MODEL, revision) / "config.yaml"
    assert pipelines == [((str(config),), {})]


def test_pyannote_model_can_be_chosen(
    hub: FakeHub, pipelines: list, tmp_path: Path, monkeypatch
) -> None:
    track = AudioTrack("mic", tmp_path / "mic.wav", 16000, 1, 1.0)
    monkeypatch.setenv(pyannote.MODEL_ENV, "acme/pipeline@v2")
    PyannoteDiarizer(hf_token="hf_x").diarize([track])
    assert pipelines.pop() == (("acme/pipeline",), {"revision": "v2", "token": "hf_x"})

    monkeypatch.chdir(tmp_path)
    (tmp_path / "acme" / "pipeline").mkdir(parents=True)
    with pytest.raises(MeetscribeError, match="current directory"):
        PyannoteDiarizer(hf_token="hf_x").diarize([track])
    assert pipelines == []

    monkeypatch.setenv(pyannote.MODEL_ENV, "./acme/pipeline")
    PyannoteDiarizer().diarize([track])
    assert pipelines == [((str(tmp_path.resolve() / "acme" / "pipeline"),), {})]
    assert hub.calls == []


@pytest.mark.parametrize("case", ["no permission", "too long"])
def test_pyannote_model_stops_if_a_local_one_cannot_be_ruled_out(
    pipelines: list, tmp_path: Path, monkeypatch, case: str
) -> None:
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "acme"
    (folder / "pipeline").mkdir(parents=True)
    name = "acme/pipeline"
    if case == "too long":
        name = "acme/" + "x" * 300
    elif os.name == "nt" or os.geteuid() == 0:
        pytest.skip("permissions do not stop this user")
    else:
        folder.chmod(0o600)
    monkeypatch.setenv(pyannote.MODEL_ENV, name)
    track = AudioTrack("mic", tmp_path / "mic.wav", 16000, 1, 1.0)
    try:
        with pytest.raises(MeetscribeError, match=f"Cannot access .*Correct {pyannote.MODEL_ENV}"):
            PyannoteDiarizer(hf_token="hf_x").diarize([track])
    finally:
        folder.chmod(0o700)
    assert pipelines == []


def test_privacy_defaults_keep_the_users_choice(monkeypatch) -> None:
    for name in ENV_DEFAULTS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "1")
    monkeypatch.delitem(sys.modules, "openvino_telemetry", raising=False)
    apply_privacy_defaults()
    assert os.environ["PYANNOTE_METRICS_ENABLED"] == "1"
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
    with pytest.raises(ImportError):
        import openvino_telemetry  # noqa: F401


BACKEND_PACKAGES = {
    "faster_whisper",
    "huggingface_hub",
    "mlx_whisper",
    "onnxruntime",
    "openvino",
    "openvino_telemetry",
    "pyannote",
}


@pytest.mark.parametrize("module", ["meetscribe.cli", "meetscribe.mcp_server"])
def test_entry_points_import_no_backend(module: str) -> None:
    """Both set the defaults in a function, so their imports must not load a backend."""

    code = f"import sys, {module}; print(*sorted(set(sys.modules) & {BACKEND_PACKAGES!r}))"
    env = {**os.environ, "PYTHONPATH": SOURCE}
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120
    )
    assert (result.returncode, result.stdout.strip()) == (0, ""), result.stderr


@pytest.mark.skipif(sys.platform == "darwin", reason="OpenVINO is not probed on macOS")
@pytest.mark.parametrize("module", ["meetscribe", "meetscribe.mcp_server"])
def test_defaults_precede_the_backends(module: str, tmp_path: Path) -> None:
    """The probe imports OpenVINO, in the CLI and in the MCP worker."""

    record = tmp_path / "imported.jsonl"
    (tmp_path / "openvino_genai.py").write_text("")
    (tmp_path / "openvino_telemetry.py").write_text("")
    (tmp_path / "openvino.py").write_text(
        "import json, os\n"
        "try:\n    import openvino_telemetry\n    telemetry = True\n"
        "except ImportError:\n    telemetry = False\n"
        f"values = {{name: os.environ.get(name) for name in {sorted(ENV_DEFAULTS)!r}}}\n"
        f"with open({str(record)!r}, 'a') as file:\n"
        "    file.write(json.dumps([telemetry, values]) + '\\n')\n"
        "class Core:\n    available_devices = ['CPU']\n"
    )
    env = {name: value for name, value in os.environ.items() if name not in ENV_DEFAULTS}
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), SOURCE])
    # A named model: otherwise the command asks the LLM server of this computer for its models.
    command = [sys.executable, "-m", module, "backends", "--llm-model", "test"]
    log = tmp_path / "output.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            command,
            cwd=tmp_path,
            env=env,
            stdin=subprocess.PIPE,  # The worker stops when this closes.
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        code = process.wait(120)
    finally:
        process.kill()
        process.communicate()
    assert code == 0, log.read_text()
    assert [json.loads(line) for line in record.read_text().splitlines()] == [[False, ENV_DEFAULTS]]
