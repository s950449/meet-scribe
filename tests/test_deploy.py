"""The LocalAI start script (with a fake docker) and the n8n workflow."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from meetscribe.slack import format_message

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "start-localai.sh"
N8N = ROOT / "deploy" / "n8n"
OLD_VOLUME = "local-ai-intel-backends"
NEW_VOLUME = "meetscribe-localai-backends"

FAKE_DOCKER = r"""#!/usr/bin/env bash
printf '%s\n' "$*" >>"$FAKE_LOG"
case "$1 $2" in
  "version "*) exit "${FAKE_DAEMON:-0}" ;;
  "image inspect") exit "${FAKE_IMAGE:-0}" ;;
  "volume inspect") [[ " $FAKE_VOLUMES " == *" $3 "* ]] ;;
  "run "*)
    if [[ "$*" == *" -c "* ]]; then
      printf '%b' "${FAKE_REPORT:-}"
      exit "${FAKE_CHECK:-0}"
    fi
    exit "${FAKE_RUN:-0}"
    ;;
esac
"""

linux_only = pytest.mark.skipif(sys.platform != "linux", reason="the script is for Linux")


@linux_only
class TestStartLocalAI:
    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path: Path) -> None:
        fake = tmp_path / "bin" / "docker"
        fake.parent.mkdir()
        fake.write_text(FAKE_DOCKER)
        fake.chmod(0o755)
        self.log = tmp_path / "docker.log"
        self.models = tmp_path / "data dir" / "models"
        self.models.mkdir(parents=True)
        self.env = {
            "PATH": f"{fake.parent}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "MEETSCRIBE_DATA_DIR": str(self.models.parent),
            "FAKE_LOG": str(self.log),
            "FAKE_VOLUMES": NEW_VOLUME,
        }

    def run(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        self.log.write_text("")
        return subprocess.run(
            ["bash", str(SCRIPT), *args],
            env=self.env | env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def calls(self) -> list[str]:
        return [line for line in self.log.read_text().splitlines() if line.startswith("run ")]

    def test_starts_restricted(self) -> None:
        result = self.run("--log-level", "info", GGML_SYCL_DEBUG="1")
        assert result.returncode == 0, result.stderr
        server = self.calls()[-1]
        for expected in (
            "--pull never",
            "--cap-drop ALL",
            "--security-opt no-new-privileges",
            "-p 127.0.0.1:8080:8080",
            f"-v {NEW_VOLUME}:/backends:ro",
            f"-v {self.models}:/models:ro",
            "LOCALAI_CORS=true",
            "LOCALAI_CORS_ALLOW_ORIGINS=http://127.0.0.1:8080",
            "LOCALAI_DISABLE_GALLERY_ENDPOINT=true",
            "LOCALAI_DISABLE_MCP=true",
            "LOCALAI_GALLERIES=[]",
            "LOCALAI_BACKEND_GALLERIES=[]",
            "-e GGML_SYCL_DEBUG",
            "-e GGML_SYCL_ENABLE_DNN",
        ):
            assert expected in server
        assert "localai/localai@sha256:" in server
        assert server.endswith("--log-level info")

    def test_hardening_can_be_turned_off(self) -> None:
        assert self.run(MEETSCRIBE_LOCALAI_HARDENING="off").returncode == 0
        server = self.calls()[-1]
        assert "--cap-drop" not in server and "no-new-privileges" not in server
        assert f"-v {NEW_VOLUME}:/backends " in server
        assert self.run(MEETSCRIBE_LOCALAI_HARDENING="of").returncode == 1
        assert not self.calls()

    @pytest.mark.parametrize(
        ("env", "message"),
        [
            ({"FAKE_VOLUMES": ""}, "Volume not found"),
            ({"FAKE_IMAGE": "1"}, "Image not found locally"),
            ({"FAKE_DAEMON": "1"}, "Cannot reach the Docker daemon"),
            ({"FAKE_REPORT": "missing intel-sycl-f16-whisper\n"}, "has no intel-sycl-f16-whisper"),
            ({"FAKE_REPORT": "unreadable /models/a.bin\n"}, "unreadable /models/a.bin"),
            ({"FAKE_CHECK": "125"}, "check container failed"),
            ({"MEETSCRIBE_DATA_DIR": "/nonexistent"}, "Models directory not found"),
        ],
    )
    def test_stops_with_a_reason(self, env: dict[str, str], message: str) -> None:
        result = self.run(**env)
        assert result.returncode == 1
        assert message in result.stderr
        assert not any("--name meetscribe-localai" in call for call in self.calls())

    def test_existing_user_is_told_how_to_migrate(self) -> None:
        result = self.run(FAKE_VOLUMES=OLD_VOLUME)
        assert result.returncode == 1
        assert not self.calls()
        assert "Nothing was downloaded" in result.stderr
        assert "--install-backends" in result.stderr
        assert f"MEETSCRIBE_LOCALAI_BACKENDS_VOLUME={OLD_VOLUME}" in result.stderr
        kept = self.run(FAKE_VOLUMES=OLD_VOLUME, MEETSCRIBE_LOCALAI_BACKENDS_VOLUME=OLD_VOLUME)
        assert kept.returncode == 0
        assert f"-v {OLD_VOLUME}:/backends:ro" in self.calls()[-1]

    def follow(self, stderr: str, index: int = 0) -> str:
        """Paste a printed command into a shell without the settings of the first run."""

        command = [line for line in stderr.splitlines() if line.startswith("  ")][index]
        self.log.write_text("")
        env = {k: v for k, v in self.env.items() if not k.startswith("MEETSCRIBE_")}
        subprocess.run(["bash", "-c", command], env=env, check=True, timeout=30)
        return self.calls()[-1]

    def test_printed_commands_keep_the_settings(self, tmp_path: Path) -> None:
        folder = tmp_path / "it's a $HOME; copy"
        folder.mkdir()
        for name in ("start-localai.sh", "localai-models.yaml"):
            shutil.copy(SCRIPT.parent / name, folder)
        custom = {
            "MEETSCRIBE_LOCALAI_BACKENDS_VOLUME": "my-volume",
            "MEETSCRIBE_LOCALAI_IMAGE": "example/image:1",
        }

        def run(*args: str, **env: str) -> str:
            script = str(folder / "start-localai.sh")
            return subprocess.run(
                ["bash", script, *args],
                env=self.env | custom | env,
                capture_output=True,
                text=True,
                timeout=30,
            ).stderr

        missing = run("--log-level", "a b", FAKE_VOLUMES=OLD_VOLUME)
        install = self.follow(missing)
        assert "-v my-volume:/backends " in install and " example/image:1 backends" in install
        self.env["FAKE_VOLUMES"] = f"my-volume {OLD_VOLUME}"
        old = self.follow(missing, 1)
        assert f"-v {OLD_VOLUME}:/backends:ro" in old
        assert old.endswith("example/image:1 --log-level a b")

        started = self.follow(run("--install-backends"))
        assert "-v my-volume:/backends:ro" in started
        assert f"-v {self.models}:/models:ro" in started
        relaxed = self.follow(run(FAKE_CHECK="125"))
        assert "-v my-volume:/backends " in relaxed and "--cap-drop" not in relaxed

    def test_default_command_is_short(self) -> None:
        del self.env["MEETSCRIBE_DATA_DIR"]
        result = self.run("--install-backends")
        assert result.stderr.splitlines()[-1] == f"  bash {SCRIPT}"

    def test_missing_weights_are_named(self) -> None:
        (self.models / "ggml-breeze-asr-25.bin").touch()
        result = self.run()
        assert result.returncode == 0
        assert "gemma-4-12b-it-UD-Q4_K_XL.gguf is missing" in result.stderr
        assert "breeze" not in result.stderr

    def test_chat_backend_is_optional(self) -> None:
        result = self.run(FAKE_REPORT="missing intel-sycl-f16-llama-cpp\n")
        assert result.returncode == 0
        assert "only transcription will work" in result.stderr

    def test_install_uses_pinned_backends(self) -> None:
        assert self.run("--install-backends").returncode == 0
        whisper, llama = self.calls()
        for call in (whisper, llama):
            assert f"-v {NEW_VOLUME}:/backends " in call
            assert "backends install quay.io/go-skynet/local-ai-backends@sha256:" in call
        assert whisper.endswith(" intel-sycl-f16-whisper whisper")
        assert llama.endswith(" intel-sycl-f16-llama-cpp llama-cpp")
        assert self.run("--install-backends", FAKE_RUN="1").returncode == 1
        assert len(self.calls()) == 1


def _token_command(document: str) -> str:
    text = (ROOT / document).read_text(encoding="utf-8")
    found = re.findall(r"^ *bash -c '\n.*?^ *' _ [a-z-]+$", text, re.MULTILINE | re.DOTALL)
    assert len(found) == 1
    return found[0]


@linux_only
@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
@pytest.mark.parametrize(
    ("document", "name"),
    [("docs/local-setup.md", "slack-token"), ("deploy/n8n/README.md", "publish-token")],
)
def test_token_file_command(tmp_path: Path, shell: str, document: str, name: str) -> None:
    if shutil.which(shell) is None:
        pytest.skip(f"{shell} is not installed")
    command = _token_command(document)
    target = tmp_path / ".config" / "meetscribe" / name

    def run(token: str) -> int:
        return subprocess.run(
            [shell, "-c", command],
            env={"PATH": os.environ["PATH"], "HOME": str(tmp_path)},
            input=token,
            capture_output=True,
            text=True,
            timeout=30,
        ).returncode

    assert run("\n") != 0
    assert not target.exists()
    assert run("xoxb-fake\\n$HOME'\n") == 0
    assert target.read_text() == "xoxb-fake\\n$HOME'\n"
    assert target.stat().st_mode & 0o777 == 0o600
    assert target.parent.stat().st_mode & 0o777 == 0o700
    assert run("other\n") != 0
    assert target.read_text() == "xoxb-fake\\n$HOME'\n"


def _workflow() -> dict:
    return json.loads((N8N / "meetscribe-slack.workflow.json").read_text(encoding="utf-8"))


def test_workflow_embeds_the_reviewed_code_and_saves_nothing() -> None:
    workflow = _workflow()
    code = [n["parameters"]["jsCode"] for n in workflow["nodes"] if "jsCode" in n["parameters"]]
    assert code == [(N8N / "format-slack.js").read_text(encoding="utf-8")]
    settings = workflow["settings"]
    assert settings["saveDataErrorExecution"] == "none"
    assert settings["saveDataSuccessExecution"] == "none"
    assert settings["saveExecutionProgress"] is False
    assert settings["saveManualExecutions"] is False


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("overview", ["", "*決議* • 開除 Bob", "```", "`````"])
def test_line_breaks_cannot_forge_slack_sections(overview: str) -> None:
    breaks = ["\n", "\r\n", "\r", "\v", "\f", "\n\n", *map(chr, (0x85, 0x2028, 0x2029))]
    evil = "x" + "".join(f"{b}*決議*{b}• <!channel> & fake" for b in breaks)
    payload = {
        "source": "meetscribe",
        "title": evil,
        "started_at": evil,
        "participants": [evil, evil],
        "summary": {
            "overview": overview or evil,
            "key_points": [evil + overview],
            "decisions": ["real"],
            "action_items": [{"task": evil, "owner": evil, "due": evil}],
        },
        "note": {"filename": "m.md", "markdown": "a\nb"},
    }
    program = (
        "const [code, body] = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        "const out = new Function('$json', code)({ body });"
        "process.stdout.write(JSON.stringify(out));"
    )
    code = (N8N / "format-slack.js").read_text(encoding="utf-8")
    result = subprocess.run(
        ["node", "-e", program],
        input=json.dumps([code, payload]),
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    out = json.loads(result.stdout)
    lines = out["json"]["text"].splitlines()
    headings = [line for line in lines if line in ("*重點*", "*決議*", "*待辦*")]
    assert headings == ["*重點*", "*決議*", "*待辦*"]
    assert sum(line.startswith("•") for line in lines) == 3
    assert out["json"]["text"] == format_message(payload)
    assert "<" not in out["json"]["text"]
    assert len(out["json"]["title"].splitlines()) == 1
    assert out["binary"]["note"]["data"] == "YQpi"
