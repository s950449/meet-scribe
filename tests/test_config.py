import json
import platform
import re
import textwrap
import traceback
from pathlib import Path

import pytest
from typer.testing import CliRunner

from meetscribe.cli import app
from meetscribe.config import (
    AppConfig,
    PublishSettings,
    apply_overrides,
    llm_provider_for,
    load_config,
    parse_speaker_map,
    provider_defaults,
)
from meetscribe.errors import ConfigError, MeetscribeError
from meetscribe.publish import check_publish_config


def test_missing_default_file_uses_builtin_defaults(tmp_path: Path) -> None:
    config = load_config(environ={}, home=tmp_path)
    assert config.asr.backend == "auto"
    assert config.asr.model == "MediaTek-Research/Breeze-ASR-25"
    assert config.asr.fallback_model == "openai/whisper-large-v3-turbo"
    assert config.asr.language == "zh"
    assert config.diarization.backend == "auto"
    url, model, fallback = provider_defaults(config.llm.provider)
    assert config.llm.provider == llm_provider_for(platform.system(), platform.machine())
    assert config.llm.base_url == url
    assert config.llm.model == model
    assert config.llm.fallback_model == fallback
    assert config.llm.context_tokens == 16384
    assert config.llm.polish is True
    assert config.api_key({}) is None
    assert config.resolved_api_key({}) == "llama-server"


def test_toml_env_and_cli_precedence(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        """
output_dir = "~/Meetings"

[asr]
backend = "faster-whisper"
model = "tiny"
language = "zh"

[diarization]
backend = "track"
hf_token_env = "MY_HF_TOKEN"

[llm]
base_url = "http://toml/v1"
api_key_env = "MY_LLM_KEY"
model = "toml-model"
polish = true

[capture]
backend = "file"

[speakers]
Me = "我"
SPEAKER_00 = "舊名"
""".strip(),
        encoding="utf-8",
    )
    config = load_config(
        path,
        environ={
            "OPENAI_BASE_URL": "http://env/v1",
            "MEETSCRIBE_ASR_MODEL": "from-env",
            "MY_LLM_KEY": "sk-from-env",
            "MY_HF_TOKEN": "hf-from-env",
        },
        overrides={
            "llm_base_url": "http://cli/v1",
            "asr_backend": "whisper.cpp",
            "speaker_map": {"SPEAKER_00": "陳怡君"},
            "llm_polish": False,
        },
    )
    assert config.asr.backend == "whisper.cpp"
    assert config.asr.model == "from-env"
    assert config.llm.base_url == "http://cli/v1"
    assert config.llm.model == "toml-model"
    assert config.llm.polish is False
    assert config.diarization.backend == "track"
    assert config.capture.backend == "file"
    assert config.output_dir == Path("~/Meetings").expanduser()
    assert config.speaker_map == {"Me": "我", "SPEAKER_00": "陳怡君"}
    assert config.api_key({"MY_LLM_KEY": "sk-from-env"}) == "sk-from-env"
    assert config.hf_token({"MY_HF_TOKEN": "hf-from-env"}) == "hf-from-env"
    assert "sk-from-env" not in repr(config)


def test_secrets_in_toml_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        """
[llm]
api_key = "sk-should-not-load"
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="environment"):
        load_config(path, environ={})


def test_explicit_config_must_exist(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml", environ={})


def test_xdg_config_home(tmp_path: Path) -> None:
    config_dir = tmp_path / "xdg"
    path = config_dir / "meetscribe" / "config.toml"
    path.parent.mkdir(parents=True)
    path.write_text('[asr]\nbackend = "openvino"\n', encoding="utf-8")
    config = load_config(environ={"XDG_CONFIG_HOME": str(config_dir)}, home=tmp_path / "home")
    assert config.asr.backend == "openvino"


def test_invalid_toml(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("asr = [\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid TOML"):
        load_config(path, environ={})


def test_speaker_map_parser() -> None:
    assert parse_speaker_map(["Me=林可安", "SPEAKER_00=陳怡君"]) == {
        "Me": "林可安",
        "SPEAKER_00": "陳怡君",
    }
    with pytest.raises(ConfigError):
        parse_speaker_map(["林可安"])


def test_provider_defaults_by_platform() -> None:
    assert llm_provider_for("Darwin", "arm64") == "omlx"
    assert llm_provider_for("Darwin", "aarch64") == "omlx"
    assert llm_provider_for("Darwin", "x86_64") == "llama-server"
    assert llm_provider_for("Linux", "x86_64") == "llama-server"
    assert llm_provider_for("Windows", "AMD64") == "llama-server"
    url, model, fallback = provider_defaults("omlx")
    assert url == "http://127.0.0.1:8000/v1"
    assert model == "gemma-4-12B-it-4bit"
    assert fallback == "Qwen3.5-9B-MLX-4bit"
    url, model, fallback = provider_defaults("llama-server")
    assert url == "http://127.0.0.1:8080/v1"
    assert model == "gemma-4-12b-it"
    assert fallback == "qwen3.5-9b"
    with pytest.raises(ConfigError, match="provider"):
        provider_defaults("ollama")


def test_provider_override_keeps_explicit_url_and_model() -> None:
    base = load_config(environ={}, home=Path("/tmp/meetscribe-empty-home"))
    switched = apply_overrides(base, {"llm_provider": "omlx"})
    assert switched.llm.provider == "omlx"
    assert switched.llm.base_url == "http://127.0.0.1:8000/v1"
    assert switched.llm.model == "gemma-4-12B-it-4bit"
    assert switched.llm.fallback_model == "Qwen3.5-9B-MLX-4bit"
    kept = apply_overrides(
        switched,
        {"llm_provider": "llama-server", "llm_base_url": "http://custom/v1", "llm_model": "custom"},
    )
    assert kept.llm.provider == "llama-server"
    assert kept.llm.base_url == "http://custom/v1"
    assert kept.llm.model == "custom"
    assert kept.llm.model_locked is True


def test_known_base_url_selects_its_provider() -> None:
    mac = apply_overrides(
        load_config(environ={}, home=Path("/tmp/meetscribe-empty-home")),
        {"llm_provider": "omlx"},
    )
    pointed_at_llama = apply_overrides(mac, {"llm_base_url": "http://127.0.0.1:8080/v1"})
    assert pointed_at_llama.llm.provider == "llama-server"
    assert pointed_at_llama.llm.model == "gemma-4-12b-it"
    assert pointed_at_llama.llm.fallback_model == "qwen3.5-9b"
    kept = apply_overrides(
        mac,
        {"llm_provider": "omlx", "llm_base_url": "http://127.0.0.1:8080/v1", "llm_model": "custom"},
    )
    assert kept.llm.provider == "omlx"
    assert kept.llm.base_url == "http://127.0.0.1:8080/v1"
    assert kept.llm.model == "custom"


def test_toml_omlx_port_selects_provider_and_keeps_named_model(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[llm]\nbase_url = "http://127.0.0.1:8000/v1"\nmodel = "custom-alias"\n',
        encoding="utf-8",
    )
    config = load_config(path, environ={})
    assert config.llm.provider == "omlx"
    assert config.llm.model == "custom-alias"
    assert config.llm.model_locked is False


def test_provider_name_is_case_insensitive(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[llm]\nprovider = " OMLX "\n', encoding="utf-8")
    config = load_config(path, environ={})
    assert config.llm.provider == "omlx"
    assert config.llm.base_url == "http://127.0.0.1:8000/v1"


def test_toml_provider_selects_omlx_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[llm]\nprovider = "omlx"\n', encoding="utf-8")
    config = load_config(path, environ={})
    assert config.llm.base_url == "http://127.0.0.1:8000/v1"
    assert config.llm.model == "gemma-4-12B-it-4bit"


def test_apply_overrides_ignores_empty() -> None:
    config = load_config(environ={}, home=Path("/tmp/meetscribe-empty-home"))
    updated = apply_overrides(config, {"asr_backend": None, "language": "en"})
    assert updated.asr.backend == "auto"
    assert updated.asr.language == "en"


def test_llm_timeout_defaults_long_and_reads_toml(tmp_path) -> None:
    from meetscribe.config import AppConfig, load_config

    assert AppConfig().llm.timeout == 600.0
    path = tmp_path / "config.toml"
    path.write_text("[llm]\ntimeout = 90\n", encoding="utf-8")
    assert load_config(path, environ={}).llm.timeout == 90.0


@pytest.mark.parametrize(
    ("text", "place"),
    [
        ('[publish]\nslack_token = "SECRET-1"', "[publish].slack_token"),
        ('slack-token = "SECRET-1"', "slack-token"),
        ('[slack]\nbot = {accessToken = "SECRET-1"}', "slack.bot.accessToken"),
        ('[secrets]\nslack = "SECRET-1"', "secrets.slack"),
        ('[llm]\napiKey = "SECRET-1"', "[llm].apiKey"),
        ('[llm.profiles.x]\npassword = "SECRET-1"', "[llm.profiles.x].password"),
        ('[publish]\nheaders = [{Authorization = "SECRET-1"}]', "[publish].headers"),
        ('[asr]\ntokens = ["SECRET-1"]', "[asr].tokens"),
        ('[llm]\nkey = "SECRET-1"', "[llm].key"),
        ('[llm]\naccessKey = "SECRET-1"', "[llm].accessKey"),
        ('[publish]\nauth = "SECRET-1"', "[publish].auth"),
        ('[publish]\nbasicAuth = "SECRET-1"', "[publish].basicAuth"),
        ('smtp_pass = "SECRET-1"', "smtp_pass"),
        ('[llm]\npwd = "SECRET-1"', "[llm].pwd"),
        ('github_pat = "SECRET-1"', "github_pat"),
        ('[asr.model]\napi_key = "SECRET-1"', "[asr].model.api_key"),
        ('[publish]\nslack_targets = [{token = "SECRET-1"}]', "[publish].slack_targets"),
        ('[output_dir]\ntoken = "SECRET-1"', "output_dir.token"),
        ('[speakers.Me]\npassword = "SECRET-1"', "[speakers].Me.password"),
        ('[llm.profiles.x.top_p]\nsecret = "SECRET-1"', "[llm.profiles.x].top_p.secret"),
    ],
)
def test_secret_under_any_name_is_rejected_without_its_value(tmp_path, text, place) -> None:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="environment") as caught:
        load_config(path, environ={})
    assert place in str(caught.value)
    assert "SECRET-1" not in str(caught.value)


@pytest.mark.parametrize(
    "place",
    [
        "llm.timeout",
        "llm.top_k",
        "llm.context_tokens",
        "llm.profiles.x.top_p",
        "llm.profiles.x.top_k",
        "capture.sample_rate",
        "capture.chunk_seconds",
        "publish.timeout",
    ],
)
def test_badly_typed_number_is_not_shown(tmp_path: Path, place: str) -> None:
    section, _, key = place.rpartition(".")
    path = tmp_path / "config.toml"
    for value in ('"S3CR"', '["S3CR"]', '{x = "S3CR"}'):
        path.write_text(f"[{section}]\n{key} = {value}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match=key) as caught:
            load_config(path, environ={})
        shown = "".join(traceback.format_exception(caught.value))
        assert "S3CR" not in shown
    if key in ("top_k", "sample_rate", "context_tokens"):
        path.write_text(f"[{section}]\n{key} = inf\n", encoding="utf-8")
        with pytest.raises(ConfigError, match=key):
            load_config(path, environ={})


def test_names_that_only_resemble_a_secret_are_typos(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    names = ["max_tokens", "max_completion_tokens", "path", "author", "passes", "pattern"]
    for value in ('"4096"', "[1, 2]", "4096"):
        path.write_text("[llm]\n" + "".join(f"{n} = {value}\n" for n in names), encoding="utf-8")
        assert len(load_config(path, environ={}).warnings) == len(names)


def test_unknown_settings_are_reported_and_ignored(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        'colour = "red-value"\n[asr]\nmodle = "x"\n[llm]\nmax_tokens = 5\nmodel_locked = true\n'
        '[publish]\nmy_token_env = "NAME"\n[llm.profiles.a]\ntopp = 1\n'
        '[speakers]\ntoken = "小林"\n',
        encoding="utf-8",
    )
    config = load_config(path, environ={})
    text = "\n".join(config.warnings)
    names = ["colour", "[asr].modle", "[llm].max_tokens", "[llm].model_locked"]
    names += ["[publish].my_token_env", "[llm.profiles.a].topp"]
    assert len(config.warnings) == len(names)
    assert all(f"unknown setting {name} in {path}" in text for name in names)
    assert "red-value" not in text
    assert config.speaker_map == {"token": "小林"}
    assert config.llm.model_locked is False


def test_documented_config_has_no_warnings(tmp_path: Path) -> None:
    root = Path(__file__).parent.parent
    assert load_config(root / "examples" / "config.example.toml", environ={}).warnings == ()
    blocks = []
    for document in ("README.md", "docs/local-setup.md"):
        text = (root / document).read_text(encoding="utf-8")
        blocks += re.findall(r"^ *```toml\n(.*?)```", text, re.DOTALL | re.MULTILINE)
    assert len(blocks) >= 3
    for block in blocks:
        path = tmp_path / "config.toml"
        path.write_text(textwrap.dedent(block), encoding="utf-8")
        assert load_config(path, environ={}).warnings == ()


def test_plain_http_to_another_host_is_a_warning(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[publish]\nurl = "http://192.0.2.1:5678/webhook/path-secret"\n'
        '[asr]\nserver_url = "http://127.1:8080/v1"\n[llm]\nbase_url = "https://llm.example/v1"\n',
        encoding="utf-8",
    )
    config = load_config(path, environ={})
    (warning,) = config.warnings
    assert "[publish].url" in warning and "http://192.0.2.1:5678" in warning
    assert "WireGuard" in warning and "path-secret" not in warning
    assert config.publish.url == "http://192.0.2.1:5678/webhook/path-secret"
    other = load_config(path, environ={}, overrides={"llm_base_url": "HTTP://llm.example/v1"})
    assert len(other.warnings) == 2


def test_command_shows_a_warning_once_and_keeps_stdout_clean(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[publish]\nurl = "http://192.0.2.1:5678/webhook/x"\n', encoding="utf-8")
    result = CliRunner().invoke(app, ["-c", str(path), "--json-events", "backends"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["llm"]
    assert result.stderr.count("Warning: [publish].url") == 1


@pytest.mark.parametrize(
    "place",
    ["llm.api_key_env", "diarization.hf_token_env", "publish.token_env", "publish.slack_token_env"],
)
def test_secret_in_place_of_a_variable_name_is_not_shown(tmp_path: Path, place: str) -> None:
    section, key = place.split(".")
    path = tmp_path / "config.toml"
    secrets = ["xoxb-1-2-fake", "sk-proj-fake", "hf_" + "a1B2" * 8, "ghp_" + "a1B2" * 8, "a b"]
    for value in [f'"{secret}"' for secret in secrets] + ["12345"]:
        path.write_text(f"[{section}]\n{key} = {value}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="name of an environment variable") as caught:
            load_config(path, environ={})
        assert f"[{section}].{key}" in str(caught.value)
        assert value.strip('"') not in str(caught.value)
    for value in ("MY_TOKEN", "hf_token", "_x1", ""):
        path.write_text(f'[{section}]\n{key} = "{value}"\n', encoding="utf-8")
        assert getattr(getattr(load_config(path, environ={}), section), key) == value


def test_missing_slack_token_names_only_a_usual_variable() -> None:
    settings = PublishSettings(kind="slack", slack_targets=("C0123ABC",))
    with pytest.raises(MeetscribeError, match=r"in \$SLACK_BOT_TOKEN "):
        check_publish_config(AppConfig(publish=settings))
    settings.slack_token_env = "xoxb-1-2-fake"  # A library caller's config is not checked.
    with pytest.raises(MeetscribeError, match=r"\[publish\]\.slack_token_env") as caught:
        check_publish_config(AppConfig(publish=settings))
    assert "xoxb-1" not in str(caught.value)
