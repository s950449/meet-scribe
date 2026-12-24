"""TOML config, environment secrets, and CLI overrides.

Precedence, from lowest to highest: built-in defaults, the TOML file,
selected environment variables, then CLI overrides. API keys and Hugging Face
tokens are never read from the TOML file.
"""

from __future__ import annotations

import os
import platform
import re
import tomllib
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from meetscribe import files
from meetscribe.errors import ConfigError
from meetscribe.net import display_url, is_loopback
from meetscribe.programs import expand_home

DEFAULT_ASR_MODEL = "MediaTek-Research/Breeze-ASR-25"
DEFAULT_FALLBACK_MODEL = "openai/whisper-large-v3-turbo"
LLAMA_SERVER_BASE_URL = "http://127.0.0.1:8080/v1"
OMLX_BASE_URL = "http://127.0.0.1:8000/v1"
LLAMA_SERVER_MODEL = "gemma-4-12b-it"
LLAMA_SERVER_FALLBACK = "qwen3.5-9b"
# oMLX advertises the model directory's leaf name on GET /v1/models.
OMLX_MODEL = "gemma-4-12B-it-4bit"
OMLX_FALLBACK = "Qwen3.5-9B-MLX-4bit"
DEFAULT_LLM_BASE_URL = LLAMA_SERVER_BASE_URL
DEFAULT_LLM_MODEL = LLAMA_SERVER_MODEL
DEFAULT_LLM_FALLBACK_MODEL = LLAMA_SERVER_FALLBACK
# Sent only when OPENAI_API_KEY is unset. llama-server does not check it.
DUMMY_API_KEY = "llama-server"
_SECRET_NAME = re.compile(
    r"token|secret|passw|passphrase|credential|authorization|bearer|(key|pwd)$"
)
_SECRET_WORDS = frozenset({"auth", "oauth", "pass", "pwd", "pat"})  # "path" is not one.
# max_tokens, max_completion_tokens, context_tokens: a length, not a secret.
_TOKEN_COUNT = re.compile(r"(max|min|num|n|context|reserve|input|output|completion)\w*tokens?")

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Tokens that would pass for a name. Slack's contain hyphens.
_TOKEN_VALUE = re.compile(r"(hf|sk|pk|gh[a-z]|github_pat)_\w{16,}")


@dataclass
class AsrSettings:
    backend: str = "auto"
    model: str = DEFAULT_ASR_MODEL
    fallback_model: str = DEFAULT_FALLBACK_MODEL
    language: str = "zh"
    device: str = "auto"
    openvino_device: str = "auto"
    model_dir: str = ""
    whisper_cpp_bin: str = ""
    server_url: str = ""


@dataclass
class DiarizationSettings:
    backend: str = "auto"
    hf_token_env: str = "HF_TOKEN"


@dataclass(frozen=True, slots=True)
class SamplingProfile:
    temperature: float
    top_p: float
    top_k: int
    min_p: float = 0.0
    presence_penalty: float | None = None


def llm_provider_for(system: str, machine: str) -> str:
    """Apple Silicon uses oMLX. Every other machine uses llama-server."""

    if system == "Darwin" and machine.lower() in {"arm64", "aarch64"}:
        return "omlx"
    return "llama-server"


REMOTE_PROVIDER = "openai-compatible"
LOCAL_PROVIDERS = frozenset({"omlx", "llama-server"})
_REMOTE_ALIASES = frozenset({REMOTE_PROVIDER, "openai", "remote", "cloud"})


def normalize_llm_provider(provider: str) -> str:
    name = provider.strip().lower()
    if name in LOCAL_PROVIDERS:
        return name
    if name in _REMOTE_ALIASES:
        return REMOTE_PROVIDER
    raise ConfigError("llm provider must be 'omlx', 'llama-server', or 'openai-compatible'")


def is_local_provider(provider: str) -> bool:
    """Local servers accept llama.cpp extras (top_k, min_p, chat_template_kwargs)."""

    return provider in LOCAL_PROVIDERS


def provider_defaults(provider: str) -> tuple[str, str, str]:
    """Return ``(base_url, model, fallback_model)`` for a known provider."""

    name = normalize_llm_provider(provider)
    if name == "omlx":
        return OMLX_BASE_URL, OMLX_MODEL, OMLX_FALLBACK
    if name == REMOTE_PROVIDER:
        # A hosted API has no sensible default; base_url and model must be set.
        return "", "", ""
    return LLAMA_SERVER_BASE_URL, LLAMA_SERVER_MODEL, LLAMA_SERVER_FALLBACK


def _provider_for_url(base_url: str) -> str | None:
    normalized = base_url.strip().rstrip("/")
    if normalized == OMLX_BASE_URL:
        return "omlx"
    if normalized == LLAMA_SERVER_BASE_URL:
        return "llama-server"
    return None


def _current_provider() -> str:
    return llm_provider_for(platform.system(), platform.machine())


def default_sampling_profiles() -> dict[str, SamplingProfile]:
    """Unsloth card values for the GGUF aliases and the MLX folder names."""

    gemma = SamplingProfile(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0, presence_penalty=None)
    qwen = SamplingProfile(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5)
    return {
        "gemma-4-12b-it": gemma,
        "gemma-4-12B-it-4bit": gemma,
        "mlx-community/gemma-4-12B-it-4bit": gemma,
        "qwen3.5-9b": qwen,
        "Qwen3.5-9B-MLX-4bit": qwen,
        "mlx-community/Qwen3.5-9B-MLX-4bit": qwen,
    }


@dataclass
class LlmSettings:
    provider: str = field(default_factory=_current_provider)
    base_url: str = field(default_factory=lambda: provider_defaults(_current_provider())[0])
    api_key_env: str = "OPENAI_API_KEY"
    model: str = field(default_factory=lambda: provider_defaults(_current_provider())[1])
    fallback_model: str = field(default_factory=lambda: provider_defaults(_current_provider())[2])
    base_url_explicit: bool = False
    polish: bool = True
    polish_mode: str = "llm"
    # Practical KV-cache size for an iGPU. Both suggested models natively
    # support 256K; raise this together with llama-server -c when memory allows.
    context_tokens: int = 16384
    # Room for the JSON completion. Not sent to the server.
    reserve_tokens: int = 2048
    # Seconds per chat request. Local servers may load the model on the first
    # request (Gemma 4 12B on an Arc iGPU: ~90 s), so this is generous.
    timeout: float = 600.0
    # None means "use the matched profile". A value set in TOML or on the CLI overrides it.
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    profiles: dict[str, SamplingProfile] = field(default_factory=default_sampling_profiles)
    # Set when --llm-model (or MEETSCRIBE_LLM_MODEL) names the model explicitly.
    model_locked: bool = False
    # Set when TOML, the environment, or the CLI names a model. Unlike
    # model_locked, a TOML model still lets GET /v1/models choose the id.
    model_explicit: bool = False


@dataclass
class CaptureSettings:
    backend: str = "auto"
    sample_rate: int = 48_000
    mic_device: str = ""
    system_device: str = ""
    chunk_seconds: float = 5.0


PUBLISH_KINDS = ("webhook", "slack")


@dataclass
class PublishSettings:
    # "webhook": POST JSON to url (e.g. n8n). "slack": call the Slack Web API directly.
    kind: str = "webhook"
    # Webhook that receives the finished note. Empty disables the webhook kind.
    url: str = ""
    # Publish automatically at the end of `run`.
    auto: bool = False
    # Environment variable holding the shared secret sent as X-Meetscribe-Token.
    token_env: str = "MEETSCRIBE_PUBLISH_TOKEN"
    # Slack channel IDs (C…) or user IDs (U…, sent as a direct message).
    slack_targets: tuple[str, ...] = ()
    # Environment variable holding the bot token (xoxb-…).
    slack_token_env: str = "SLACK_BOT_TOKEN"
    timeout: float = 30.0


@dataclass
class AppConfig:
    asr: AsrSettings = field(default_factory=AsrSettings)
    diarization: DiarizationSettings = field(default_factory=DiarizationSettings)
    llm: LlmSettings = field(default_factory=LlmSettings)
    capture: CaptureSettings = field(default_factory=CaptureSettings)
    publish: PublishSettings = field(default_factory=PublishSettings)
    speaker_map: dict[str, str] = field(default_factory=dict)
    output_dir: Path = field(default_factory=Path.cwd)
    # File named by --config or MEETSCRIBE_CONFIG, for hints that repeat the command.
    config_path: Path | None = None
    # Problems in the settings that do not stop a run. The caller shows them.
    warnings: tuple[str, ...] = ()

    def api_key(self, environ: Mapping[str, str] | None = None) -> str | None:
        env = os.environ if environ is None else environ
        value = env.get(self.llm.api_key_env, "").strip()
        return value or None

    def resolved_api_key(self, environ: Mapping[str, str] | None = None) -> str:
        """Key for the OpenAI client. llama-server accepts the dummy value."""

        return self.api_key(environ) or DUMMY_API_KEY

    def hf_token(self, environ: Mapping[str, str] | None = None) -> str | None:
        env = os.environ if environ is None else environ
        value = env.get(self.diarization.hf_token_env, "").strip()
        return value or None

    def publish_token(self, environ: Mapping[str, str] | None = None) -> str | None:
        env = os.environ if environ is None else environ
        value = env.get(self.publish.token_env, "").strip()
        return value or None

    def slack_token(self, environ: Mapping[str, str] | None = None) -> str | None:
        env = os.environ if environ is None else environ
        value = env.get(self.publish.slack_token_env, "").strip()
        return value or None


def default_config_path(
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    env = os.environ if environ is None else environ
    home_dir = Path.home() if home is None else home
    xdg = env.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return expand_home(xdg, "XDG_CONFIG_HOME") / "meetscribe" / "config.toml"
    return home_dir / ".config" / "meetscribe" / "config.toml"


def locate_config_file(
    explicit: Path | None,
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> tuple[Path | None, bool]:
    """Return ``(path, required)``.

    An explicit ``--config`` or ``MEETSCRIBE_CONFIG`` path is required to exist.
    The XDG default is optional.
    """

    env = os.environ if environ is None else environ
    if explicit is not None:
        return expand_home(explicit, "--config"), True
    configured = env.get("MEETSCRIBE_CONFIG", "").strip()
    if configured:
        return expand_home(configured, "MEETSCRIBE_CONFIG"), True
    return default_config_path(environ=env, home=home), False


def load_config(
    path: Path | None = None,
    *,
    overrides: Mapping[str, object] | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> AppConfig:
    env = os.environ if environ is None else environ
    config = AppConfig()
    unknown: list[str] = []
    file_path, required = locate_config_file(path, environ=env, home=home)
    if file_path is not None and files.is_file(file_path):
        data = _read_toml(file_path)
        unknown = _unknown_settings(data)
        config = _merge_toml(config, data)
    elif file_path is not None and required:
        raise ConfigError(f"Config file not found: {file_path}")

    config = _apply_env(config, env)
    if overrides:
        config = apply_overrides(config, overrides)
    warnings = [f"Ignored unknown setting {name} in {file_path}" for name in unknown]
    return replace(
        config,
        config_path=file_path if required else None,
        warnings=(*warnings, *_plain_http(config)),
    )


def apply_overrides(config: AppConfig, overrides: Mapping[str, object]) -> AppConfig:
    asr = config.asr
    diar = config.diarization
    llm = config.llm
    capture = config.capture
    publish = config.publish
    speaker_map = dict(config.speaker_map)
    output_dir = config.output_dir

    if "asr_backend" in overrides and overrides["asr_backend"] is not None:
        asr = replace(asr, backend=str(overrides["asr_backend"]))
    if "asr_model" in overrides and overrides["asr_model"] is not None:
        asr = replace(asr, model=str(overrides["asr_model"]))
    if "asr_fallback_model" in overrides and overrides["asr_fallback_model"] is not None:
        asr = replace(asr, fallback_model=str(overrides["asr_fallback_model"]))
    if "asr_device" in overrides and overrides["asr_device"] is not None:
        asr = replace(asr, device=str(overrides["asr_device"]))
    if "language" in overrides and overrides["language"] is not None:
        asr = replace(asr, language=str(overrides["language"]))
    if "openvino_device" in overrides and overrides["openvino_device"] is not None:
        asr = replace(asr, openvino_device=str(overrides["openvino_device"]))
    if "model_dir" in overrides and overrides["model_dir"] is not None:
        asr = replace(asr, model_dir=str(overrides["model_dir"]))
    if "whisper_cpp_bin" in overrides and overrides["whisper_cpp_bin"] is not None:
        asr = replace(asr, whisper_cpp_bin=str(overrides["whisper_cpp_bin"]))
    if "asr_server_url" in overrides and overrides["asr_server_url"] is not None:
        asr = replace(asr, server_url=str(overrides["asr_server_url"]))
    if "diarization_backend" in overrides and overrides["diarization_backend"] is not None:
        diar = replace(diar, backend=str(overrides["diarization_backend"]))
    if "llm_provider" in overrides and overrides["llm_provider"] is not None:
        llm = _apply_provider(
            llm,
            str(overrides["llm_provider"]),
            keep_base_url="llm_base_url" in overrides or llm.base_url_explicit,
            keep_model="llm_model" in overrides or llm.model_explicit,
            keep_fallback=llm.model_explicit,
        )
    if "llm_base_url" in overrides and overrides["llm_base_url"] is not None:
        llm = replace(llm, base_url=str(overrides["llm_base_url"]), base_url_explicit=True)
    if "llm_model" in overrides and overrides["llm_model"] is not None:
        llm = replace(
            llm,
            model=str(overrides["llm_model"]),
            model_locked=True,
            model_explicit=True,
        )
    if overrides.get("polish_mode") is not None:
        llm = replace(llm, polish_mode=_polish_mode(overrides["polish_mode"]))
    if "llm_polish" in overrides and overrides["llm_polish"] is not None:
        llm = replace(llm, polish=bool(overrides["llm_polish"]))
    if "context_tokens" in overrides and overrides["context_tokens"] is not None:
        llm = replace(llm, context_tokens=_as_int(overrides["context_tokens"], "context_tokens"))
    if "reserve_tokens" in overrides and overrides["reserve_tokens"] is not None:
        llm = replace(llm, reserve_tokens=_as_int(overrides["reserve_tokens"], "reserve_tokens"))
    if "temperature" in overrides and overrides["temperature"] is not None:
        llm = replace(llm, temperature=_as_float(overrides["temperature"], "temperature"))
    if "top_p" in overrides and overrides["top_p"] is not None:
        llm = replace(llm, top_p=_as_float(overrides["top_p"], "top_p"))
    if "top_k" in overrides and overrides["top_k"] is not None:
        llm = replace(llm, top_k=_as_int(overrides["top_k"], "top_k"))
    if "min_p" in overrides and overrides["min_p"] is not None:
        llm = replace(llm, min_p=_as_float(overrides["min_p"], "min_p"))
    if "presence_penalty" in overrides and overrides["presence_penalty"] is not None:
        llm = replace(
            llm,
            presence_penalty=_as_float(overrides["presence_penalty"], "presence_penalty"),
        )
    if "llm_base_url" in overrides and overrides.get("llm_base_url") is not None:
        llm = _align_provider_with_url(
            llm,
            provider_explicit=(
                "llm_provider" in overrides and overrides.get("llm_provider") is not None
            ),
            model_explicit=llm.model_explicit,
            fallback_explicit=False,
        )
    if "capture_backend" in overrides and overrides["capture_backend"] is not None:
        capture = replace(capture, backend=str(overrides["capture_backend"]))
    if "mic_device" in overrides and overrides["mic_device"] is not None:
        capture = replace(capture, mic_device=str(overrides["mic_device"]))
    if "system_device" in overrides and overrides["system_device"] is not None:
        capture = replace(capture, system_device=str(overrides["system_device"]))
    if "chunk_seconds" in overrides and overrides["chunk_seconds"] is not None:
        capture = replace(
            capture,
            chunk_seconds=_as_float(overrides["chunk_seconds"], "chunk_seconds"),
        )
    if "sample_rate" in overrides and overrides["sample_rate"] is not None:
        capture = replace(capture, sample_rate=_as_int(overrides["sample_rate"], "sample_rate"))
    if "output_dir" in overrides and overrides["output_dir"] is not None:
        output_dir = expand_home(str(overrides["output_dir"]), "output_dir")
    if "speaker_map" in overrides and overrides["speaker_map"] is not None:
        incoming = overrides["speaker_map"]
        if not isinstance(incoming, Mapping):
            raise ConfigError("speaker_map override must be a mapping")
        for key, value in incoming.items():
            speaker_map[str(key)] = str(value)
    if "publish_url" in overrides and overrides["publish_url"] is not None:
        publish = replace(publish, url=str(overrides["publish_url"]))

    return AppConfig(
        asr=asr,
        diarization=diar,
        llm=llm,
        capture=capture,
        publish=publish,
        speaker_map=speaker_map,
        output_dir=output_dir,
    )


def parse_speaker_map(items: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ConfigError(f"Speaker mapping must look like id=name, got {item!r}")
        speaker_id, name = item.split("=", 1)
        speaker_id = speaker_id.strip()
        name = name.strip()
        if not speaker_id or not name:
            raise ConfigError(f"Speaker mapping must look like id=name, got {item!r}")
        mapping[speaker_id] = name
    return mapping


def language_hint(language: str) -> str | None:
    """Whisper language code. ``auto`` leaves detection to the model."""

    if language.strip().lower() in {"", "auto", "detect"}:
        return None
    return language.strip()


def _read_toml(path: Path) -> dict[str, object]:
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Config root must be a table: {path}")
    return data


def _merge_toml(config: AppConfig, data: Mapping[str, object]) -> AppConfig:
    asr = config.asr
    diar = config.diarization
    llm = config.llm
    capture = config.capture
    publish = config.publish
    speaker_map = dict(config.speaker_map)
    output_dir = config.output_dir

    if "output_dir" in data:
        output_dir = expand_home(str(data["output_dir"]), "output_dir")

    asr_table = _table(data.get("asr"), "asr")
    if "backend" in asr_table:
        asr = replace(asr, backend=str(asr_table["backend"]))
    if "model" in asr_table:
        asr = replace(asr, model=str(asr_table["model"]))
    if "fallback_model" in asr_table:
        asr = replace(asr, fallback_model=str(asr_table["fallback_model"]))
    if "language" in asr_table:
        asr = replace(asr, language=str(asr_table["language"]))
    if "device" in asr_table:
        asr = replace(asr, device=str(asr_table["device"]))
    if "openvino_device" in asr_table:
        asr = replace(asr, openvino_device=str(asr_table["openvino_device"]))
    if "model_dir" in asr_table:
        asr = replace(asr, model_dir=str(asr_table["model_dir"]))
    if "whisper_cpp_bin" in asr_table:
        asr = replace(asr, whisper_cpp_bin=str(asr_table["whisper_cpp_bin"]))
    if "server_url" in asr_table:
        asr = replace(asr, server_url=str(asr_table["server_url"]))

    diar_table = _table(data.get("diarization"), "diarization")
    if "backend" in diar_table:
        diar = replace(diar, backend=str(diar_table["backend"]))
    if "hf_token_env" in diar_table:
        diar = replace(diar, hf_token_env=_env_name(diar_table, "diarization", "hf_token_env"))

    llm_table = _table(data.get("llm"), "llm")
    if "provider" in llm_table:
        llm = _apply_provider(
            llm,
            str(llm_table["provider"]),
            keep_base_url="base_url" in llm_table or llm.base_url_explicit,
            keep_model="model" in llm_table or llm.model_explicit,
            keep_fallback="fallback_model" in llm_table,
        )
    if "base_url" in llm_table:
        llm = replace(llm, base_url=str(llm_table["base_url"]), base_url_explicit=True)
    if "api_key_env" in llm_table:
        llm = replace(llm, api_key_env=_env_name(llm_table, "llm", "api_key_env"))
    if "model" in llm_table:
        llm = replace(llm, model=str(llm_table["model"]), model_explicit=True)
    if "fallback_model" in llm_table:
        llm = replace(llm, fallback_model=str(llm_table["fallback_model"]))
    if "polish_mode" in llm_table:
        llm = replace(llm, polish_mode=_polish_mode(llm_table["polish_mode"]))
    if "polish" in llm_table:
        polish = llm_table["polish"]
        if not isinstance(polish, bool):
            raise ConfigError("[llm].polish must be a boolean")
        llm = replace(llm, polish=polish)
    if "context_tokens" in llm_table:
        llm = replace(llm, context_tokens=_as_int(llm_table["context_tokens"], "context_tokens"))
    if "reserve_tokens" in llm_table:
        llm = replace(llm, reserve_tokens=_as_int(llm_table["reserve_tokens"], "reserve_tokens"))
    if "timeout" in llm_table:
        llm = replace(llm, timeout=_as_float(llm_table["timeout"], "timeout"))
    if "temperature" in llm_table:
        llm = replace(llm, temperature=_as_float(llm_table["temperature"], "temperature"))
    if "top_p" in llm_table:
        llm = replace(llm, top_p=_as_float(llm_table["top_p"], "top_p"))
    if "top_k" in llm_table:
        llm = replace(llm, top_k=_as_int(llm_table["top_k"], "top_k"))
    if "min_p" in llm_table:
        llm = replace(llm, min_p=_as_float(llm_table["min_p"], "min_p"))
    if "presence_penalty" in llm_table:
        llm = replace(
            llm,
            presence_penalty=_as_float(llm_table["presence_penalty"], "presence_penalty"),
        )
    profiles = _merge_profile_table(llm.profiles, _table(llm_table.get("profiles"), "llm.profiles"))
    llm = replace(llm, profiles=profiles)
    if "base_url" in llm_table and "provider" not in llm_table:
        llm = _align_provider_with_url(
            llm,
            provider_explicit=False,
            model_explicit="model" in llm_table or llm.model_explicit,
            fallback_explicit="fallback_model" in llm_table,
        )

    capture_table = _table(data.get("capture"), "capture")
    if "backend" in capture_table:
        capture = replace(capture, backend=str(capture_table["backend"]))
    if "sample_rate" in capture_table:
        capture = replace(
            capture,
            sample_rate=_as_int(capture_table["sample_rate"], "sample_rate"),
        )
    if "mic_device" in capture_table:
        capture = replace(capture, mic_device=str(capture_table["mic_device"]))
    if "system_device" in capture_table:
        capture = replace(capture, system_device=str(capture_table["system_device"]))
    if "chunk_seconds" in capture_table:
        capture = replace(
            capture,
            chunk_seconds=_as_float(capture_table["chunk_seconds"], "chunk_seconds"),
        )

    publish_table = _table(data.get("publish"), "publish")
    if "url" in publish_table:
        publish = replace(publish, url=str(publish_table["url"]))
    if "auto" in publish_table:
        auto = publish_table["auto"]
        if not isinstance(auto, bool):
            raise ConfigError("[publish].auto must be a boolean")
        publish = replace(publish, auto=auto)
    if "token_env" in publish_table:
        publish = replace(publish, token_env=_env_name(publish_table, "publish", "token_env"))
    if "timeout" in publish_table:
        publish = replace(publish, timeout=_as_float(publish_table["timeout"], "timeout"))
    if "kind" in publish_table:
        kind = str(publish_table["kind"]).strip().lower()
        if kind not in PUBLISH_KINDS:
            raise ConfigError(f"[publish].kind must be one of {', '.join(PUBLISH_KINDS)}")
        publish = replace(publish, kind=kind)
    if "slack_targets" in publish_table:
        targets = publish_table["slack_targets"]
        if not isinstance(targets, list) or not all(isinstance(t, str) for t in targets):
            raise ConfigError("[publish].slack_targets must be a list of strings")
        publish = replace(publish, slack_targets=tuple(targets))
    if "slack_token_env" in publish_table:
        publish = replace(
            publish, slack_token_env=_env_name(publish_table, "publish", "slack_token_env")
        )

    speakers = _table(data.get("speakers"), "speakers")
    for key, value in speakers.items():
        speaker_map[str(key)] = str(value)

    return AppConfig(
        asr=asr,
        diarization=diar,
        llm=llm,
        capture=capture,
        publish=publish,
        speaker_map=speaker_map,
        output_dir=output_dir,
    )


def _apply_env(config: AppConfig, env: Mapping[str, str]) -> AppConfig:
    overrides: dict[str, object] = {}
    if env.get("MEETSCRIBE_ASR_BACKEND"):
        overrides["asr_backend"] = env["MEETSCRIBE_ASR_BACKEND"]
    if env.get("MEETSCRIBE_ASR_MODEL"):
        overrides["asr_model"] = env["MEETSCRIBE_ASR_MODEL"]
    if env.get("MEETSCRIBE_DIARIZATION"):
        overrides["diarization_backend"] = env["MEETSCRIBE_DIARIZATION"]
    if env.get("OPENAI_BASE_URL"):
        overrides["llm_base_url"] = env["OPENAI_BASE_URL"]
    if env.get("MEETSCRIBE_LLM_MODEL"):
        overrides["llm_model"] = env["MEETSCRIBE_LLM_MODEL"]
    if env.get("MEETSCRIBE_MODEL_DIR"):
        overrides["model_dir"] = env["MEETSCRIBE_MODEL_DIR"]
    if env.get("MEETSCRIBE_WHISPER_CPP"):
        overrides["whisper_cpp_bin"] = env["MEETSCRIBE_WHISPER_CPP"]
    if env.get("MEETSCRIBE_PUBLISH_URL"):
        overrides["publish_url"] = env["MEETSCRIBE_PUBLISH_URL"]
    if env.get("MEETSCRIBE_ASR_URL"):
        overrides["asr_server_url"] = env["MEETSCRIBE_ASR_URL"]
    if env.get("MEETSCRIBE_OPENVINO_DEVICE"):
        overrides["openvino_device"] = env["MEETSCRIBE_OPENVINO_DEVICE"]
    if env.get("MEETSCRIBE_MIC_DEVICE"):
        overrides["mic_device"] = env["MEETSCRIBE_MIC_DEVICE"]
    if env.get("MEETSCRIBE_SYSTEM_DEVICE"):
        overrides["system_device"] = env["MEETSCRIBE_SYSTEM_DEVICE"]
    if not overrides:
        return config
    return apply_overrides(config, overrides)


def _align_provider_with_url(
    settings: LlmSettings,
    *,
    provider_explicit: bool,
    model_explicit: bool,
    fallback_explicit: bool,
) -> LlmSettings:
    """A bare ``8080`` or ``8000`` base URL selects that server's provider.

    ``provider`` set in TOML or on the CLI wins. A custom port is left alone.
    """

    if provider_explicit:
        return settings
    implied = _provider_for_url(settings.base_url)
    if implied is None or implied == settings.provider:
        return settings
    return _apply_provider(
        settings,
        implied,
        keep_base_url=True,
        keep_model=model_explicit,
        keep_fallback=fallback_explicit,
    )


def _apply_provider(
    settings: LlmSettings,
    provider: str,
    *,
    keep_base_url: bool,
    keep_model: bool,
    keep_fallback: bool = False,
) -> LlmSettings:
    name = normalize_llm_provider(provider)
    base_url, model, fallback = provider_defaults(name)
    return replace(
        settings,
        provider=name,
        base_url=settings.base_url if keep_base_url else base_url,
        model=settings.model if keep_model else model,
        model_explicit=settings.model_explicit if keep_model else False,
        fallback_model=settings.fallback_model if keep_fallback else fallback,
    )


def _as_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ConfigError(f"{field_name} must be a number")
    try:
        return int(value)
    except (ValueError, OverflowError):  # Their text shows the value, which may be a secret.
        raise ConfigError(f"{field_name} must be a whole number") from None


def _as_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ConfigError(f"{field_name} must be a number")
    try:
        return float(value)
    except (ValueError, OverflowError):
        raise ConfigError(f"{field_name} must be a number") from None


def _merge_profile_table(
    current: dict[str, SamplingProfile],
    table: Mapping[str, object],
) -> dict[str, SamplingProfile]:
    from meetscribe.llm.profiles import profile_from_table

    merged = dict(current)
    for name, raw in table.items():
        if not isinstance(raw, Mapping):
            raise ConfigError(f"[llm.profiles.{name}] must be a table")
        merged[str(name)] = profile_from_table(raw, merged.get(str(name)))
    return merged


def _table(value: object, section: str) -> Mapping[str, object]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"[{section}] must be a table")
    return value


def _env_name(table: Mapping[str, object], section: str, key: str) -> str:
    """The value may be the secret itself, pasted by mistake, so the error leaves it out."""

    value = table[key]
    if value == "":
        return ""
    if (
        not isinstance(value, str)
        or not _ENV_NAME.fullmatch(value)
        or _TOKEN_VALUE.fullmatch(value)
    ):
        raise ConfigError(
            f"[{section}].{key} must be the name of an environment variable, not the secret "
            "itself. If you put a real secret there, remove it from the file."
        )
    return value


def _names(settings: type, *internal: str) -> frozenset[str]:
    return frozenset(item.name for item in fields(settings)) - set(internal)


_KNOWN_KEYS = {
    "asr": _names(AsrSettings),
    "diarization": _names(DiarizationSettings),
    "llm": _names(LlmSettings, "base_url_explicit", "model_locked", "model_explicit"),
    "capture": _names(CaptureSettings),
    "publish": _names(PublishSettings),
}
_PROFILE_KEYS = _names(SamplingProfile)


def _unknown_settings(data: Mapping[str, object]) -> list[str]:
    """Name the settings that do not exist. Raises ConfigError for those that hold a secret."""

    unknown: dict[str, object] = {}
    tables: dict[str, object] = {}  # Under settings that take a single value.

    def check(section: str, table: object, known: Collection[str] | None) -> None:
        if not isinstance(table, Mapping):  # _table or _merge_profile_table refuses it later.
            return
        for key, value in table.items():
            place = f"[{section}].{key}" if section else str(key)
            if known is not None and key not in known:
                unknown[place] = value
            elif _holds_table(value):
                tables[place] = value

    top = {key: value for key, value in data.items() if key not in (*_KNOWN_KEYS, "speakers")}
    check("", top, ("output_dir",))
    check("speakers", data.get("speakers"), None)  # Any name can be a speaker's.
    for section, known in _KNOWN_KEYS.items():
        table = data.get(section)
        if section == "llm" and isinstance(table, Mapping):
            profiles = table.get("profiles")
            table = {key: value for key, value in table.items() if key != "profiles"}
            for name, profile in profiles.items() if isinstance(profiles, Mapping) else ():
                check(f"llm.profiles.{name}", profile, _PROFILE_KEYS)
        check(section, table, known)
    secrets = [
        place for key, value in (unknown | tables).items() for place in _secret_places(key, value)
    ]
    if secrets:
        raise ConfigError(
            f"Do not put secrets in config.toml: {', '.join(secrets)}. Set them in the "
            "environment, for example as OPENAI_API_KEY, HF_TOKEN, or SLACK_BOT_TOKEN."
        )
    if tables:
        raise ConfigError(f"A table is not allowed here: {', '.join(tables)}")
    return list(unknown)


def _holds_table(value: object) -> bool:
    return isinstance(value, Mapping) or (
        isinstance(value, list) and any(isinstance(item, Mapping) for item in value)
    )


def _is_secret_name(name: str) -> bool:
    words = re.findall(r"[a-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).lower())
    key = "".join(words)
    if key.endswith("env") or _TOKEN_COUNT.fullmatch(key):
        return False
    return bool(_SECRET_NAME.search(key)) or not _SECRET_WORDS.isdisjoint(words)


def _secret_places(place: str, value: object, inside: bool = False) -> Iterator[str]:
    """Settings whose own name, or the table around them, sounds like a secret."""

    secret = inside or _is_secret_name(place.rpartition(".")[2])
    if isinstance(value, Mapping):
        for name, item in value.items():
            yield from _secret_places(f"{place}.{name}", item, secret)
    elif isinstance(value, list) and _holds_table(value):
        for item in value:
            yield from _secret_places(place, item, secret)
    elif secret and not isinstance(value, int | float):  # max_tokens = 4096 is only a typo.
        yield place


def _plain_http(config: AppConfig) -> list[str]:
    """Warn about servers that get transcripts or audio over an unencrypted connection."""

    urls = {"[asr].server_url": config.asr.server_url, "[llm].base_url": config.llm.base_url}
    if config.publish.kind == "webhook":
        urls["[publish].url"] = config.publish.url
    return [
        f"{name} sends meeting content to {display_url(url)} without encryption. "
        "Use https unless the network itself is encrypted, as with WireGuard."
        for name, url in urls.items()
        if url.strip().lower().startswith("http://") and not is_loopback(url.strip())
    ]


def _polish_mode(value: object) -> str:
    if value not in ("llm", "agent", "none"):
        raise ConfigError("polish_mode must be llm, agent, or none")
    return str(value)
