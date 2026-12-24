from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
WEIGHTS = "model.safetensors"


@pytest.fixture
def download(tmp_path: Path, monkeypatch) -> list[dict]:
    """The arguments of each call to a fake Hub, which serves tmp_path / "snapshot"."""

    monkeypatch.syspath_prepend(str(SCRIPTS))
    calls: list[dict] = []
    source = tmp_path / "snapshot"
    source.mkdir()
    (source / WEIGHTS).write_bytes(b"x")

    def snapshot_download(model: str, **kwargs: object) -> str:
        calls.append({"model": model, **kwargs})
        return str(source)

    module = ModuleType("huggingface_hub")
    module.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    # Restored afterwards; the scripts set defaults for these.
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    return calls


def _script(name: str) -> ModuleType:
    return importlib.import_module(name)


def _export(tmp_path: Path, monkeypatch, *args: str) -> dict:
    """Run export_openvino.py against a fake optimum-cli that records its call."""

    record = tmp_path / "call.json"
    tool = tmp_path / "tool.py"
    tool.write_text(
        "import json, os, sys\n"
        f"open({str(record)!r}, 'w').write("
        "json.dumps({'args': sys.argv[1:], 'ci': os.environ.get('CI')}))\n"
    )
    script = _script("export_openvino")
    run = script.subprocess.run
    monkeypatch.setattr(script.shutil, "which", lambda name: name)
    monkeypatch.setattr(
        script.subprocess,
        "run",
        lambda command, **kwargs: run([sys.executable, str(tool), *command[1:]], **kwargs),
    )
    output = str(tmp_path / "ov")
    monkeypatch.setattr(sys, "argv", ["export", "--convert", "--output", output, *args])
    assert script.main() == 0
    return json.loads(record.read_text())


def test_export_runs_no_remote_code_by_default(download, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("CI", raising=False)
    call = _export(tmp_path, monkeypatch)
    assert "--trust-remote-code" not in call["args"]
    assert call["args"][call["args"].index("--model") + 1] == str(tmp_path / "snapshot")
    assert call["ci"] == "true"  # OpenVINO's switch against usage reporting.
    revisions = _script("hf_snapshot").REVISIONS
    assert download[0]["revision"] == revisions[download[0]["model"]]
    assert not any(pattern.endswith((".bin", ".py")) for pattern in download[0]["allow_patterns"])


def test_export_remote_code_is_an_explicit_choice(
    download, tmp_path: Path, monkeypatch, capsys
) -> None:
    call = _export(tmp_path, monkeypatch, "--trust-remote-code")
    assert "--trust-remote-code" in call["args"]
    assert "*.py" in download[0]["allow_patterns"]
    assert "Warning" in capsys.readouterr().err


def test_pinned_revision_belongs_to_its_model(download) -> None:
    snapshot = _script("hf_snapshot").snapshot
    snapshot("acme/whisper", "", allow_pickle=False)
    snapshot("acme/whisper", "v1", allow_pickle=True)
    assert [call["revision"] for call in download] == ["main", "v1"]
    assert "pytorch_model*.bin" not in download[0]["allow_patterns"]
    assert "pytorch_model*.bin" in download[1]["allow_patterns"]


def test_pickle_only_model_needs_consent(download, tmp_path: Path) -> None:
    (tmp_path / "snapshot" / WEIGHTS).unlink()
    snapshot = _script("hf_snapshot").snapshot
    with pytest.raises(SystemExit, match="--allow-pickle"):
        snapshot("acme/whisper", "", allow_pickle=False)
    snapshot("acme/whisper", "", allow_pickle=True)


@pytest.mark.parametrize("weights", ["pytorch_model.bin", "model.fp32.safetensors"])
def test_local_directory_gets_the_same_checks(
    download, tmp_path: Path, monkeypatch, weights: str
) -> None:
    for name in ("HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        monkeypatch.delenv(name)
    local = tmp_path / "local"
    local.mkdir()
    (local / weights).write_bytes(b"x")
    snapshot = _script("hf_snapshot").snapshot
    with pytest.raises(SystemExit, match="--allow-pickle"):
        snapshot(str(local), "", allow_pickle=False)
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert snapshot(str(local), "", allow_pickle=True) == local
    (local / WEIGHTS).write_bytes(b"x")
    assert snapshot(str(local), "", allow_pickle=False) == local
    assert download == []


def _convert_mlx(tmp_path: Path, monkeypatch, converter: str, *args: str) -> int:
    script = tmp_path / "convert.py"
    script.write_text(converter)
    argv = ["mlx", "--convert", "--convert-script", str(script)]
    monkeypatch.setattr(sys, "argv", [*argv, "--mlx-path", str(tmp_path / "out"), *args])
    return _script("convert_mlx").main()


def test_mlx_conversion_refuses_a_cached_pickle(download, tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "snapshot" / "pytorch_model.bin").write_bytes(b"x")
    converter = "raise SystemExit(3)"
    with pytest.raises(SystemExit, match="--allow-pickle"):
        _convert_mlx(tmp_path, monkeypatch, converter)
    assert _convert_mlx(tmp_path, monkeypatch, converter, "--allow-pickle") == 3  # It ran.


def test_mlx_conversion_replaces_only_after_success(download, tmp_path: Path, monkeypatch) -> None:
    converter = (
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--mlx-path') + 1])\n"
        '(out / \'config.json\').write_text(\'{"n_mels": 80, "is": "NEW"}\')\n'
        "(out / 'model.safetensors').write_text('NEW')\n"
    )
    out = tmp_path / "out"

    def written() -> dict[str, str]:
        found = {path.name: path.read_text() for path in out.iterdir()}
        return {**found, "config.json": json.loads(found["config.json"])["is"]}

    assert _convert_mlx(tmp_path, monkeypatch, converter.replace("NEW", "first")) == 0
    first = {"config.json": "first", "weights.safetensors": "first"}
    assert written() == first
    assert _convert_mlx(tmp_path, monkeypatch, converter + "raise SystemExit(3)") == 3
    assert _convert_mlx(tmp_path, monkeypatch, "") == 1
    assert written() == first
    assert _convert_mlx(tmp_path, monkeypatch, converter.replace("NEW", "second")) == 0
    second = {"config.json": "second", "weights.safetensors": "second"}
    assert written() == second

    # Each of the four renames fails once. The checkpoint stays complete.
    replace = Path.replace
    for failing in range(4):
        count = iter(range(100))

        def flaky(self: Path, target: Path, failing=failing, count=count) -> Path:
            if next(count) == failing:
                raise PermissionError("in use")
            return replace(self, target)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", flaky)
            assert _convert_mlx(tmp_path, monkeypatch, converter.replace("NEW", "third")) == 1
        assert written() == second


@pytest.mark.parametrize("config", [None, "{}", "not json", '{"num_mel_bins": 128}', "[1]"])
def test_mlx_conversion_keeps_out_of_other_directories(
    download, tmp_path: Path, monkeypatch, capsys, config: str | None
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "weights.safetensors").write_text("mine")
    if config is not None:
        (out / "config.json").write_text(config)
    before = {path.name: path.read_text() for path in out.iterdir()}
    assert _convert_mlx(tmp_path, monkeypatch, "raise SystemExit(3)") == 1
    assert "holds other files" in capsys.readouterr().err
    assert {path.name: path.read_text() for path in out.iterdir()} == before
    assert download == []


def test_scripts_make_paths_absolute(download, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    call = _export(tmp_path, monkeypatch, "--model", "./snapshot", "--output", "./-ov")
    assert call["args"][call["args"].index("--model") + 1] == str(tmp_path / "snapshot")
    assert call["args"][-1] == str(tmp_path / "-ov")
    with pytest.raises(SystemExit, match="Path not found: ~no-such-user-here/x"):
        _script("hf_snapshot").user_path("~no-such-user-here/x")


def test_ggml_conversion_uses_the_pinned_checkpoint(download, tmp_path: Path, monkeypatch) -> None:
    models = tmp_path / "whisper.cpp" / "models"
    models.mkdir(parents=True)
    (tmp_path / "whisper" / "whisper" / "assets").mkdir(parents=True)
    (models / "convert-h5-to-ggml.py").write_text(
        "import pathlib, sys\npathlib.Path(sys.argv[3], 'ggml-model.bin').write_text(sys.argv[1])\n"
    )
    output = tmp_path / "out.bin"
    args = ["ggml", "--convert", "--whisper-cpp", str(tmp_path / "whisper.cpp")]
    args += ["--whisper-repo", str(tmp_path / "whisper"), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    assert _script("convert_ggml").main() == 0
    assert output.read_text() == str(tmp_path / "snapshot")
    assert download[0]["revision"] == "cffe7ccb404d025296a00758d0a33468bec3a9d0"
