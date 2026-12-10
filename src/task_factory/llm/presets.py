"""Provider presets and endpoint security helpers for Coding Task Factory."""

from __future__ import annotations

import ipaddress
import urllib.parse
from dataclasses import dataclass
from typing import Literal

from task_factory.errors import ConfigurationError

ProtocolType = Literal["openai_compatible", "gemini", "mock"]
AuthMode = Literal["bearer_env", "header_x_goog_api_key", "none"]
CostPolicy = Literal["free-only", "local", "paid-allowed", "unknown"]

SUPPORTED_PROTOCOLS: tuple[ProtocolType, ...] = ("openai_compatible", "gemini", "mock")
SUPPORTED_AUTH_MODES: tuple[AuthMode, ...] = ("bearer_env", "header_x_goog_api_key", "none")
SUPPORTED_COST_POLICIES: tuple[CostPolicy, ...] = (
    "free-only",
    "local",
    "paid-allowed",
    "unknown",
)
_LOCAL_HOSTNAMES: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


@dataclass(frozen=True, slots=True)
class ProviderPreset:
    """Reusable endpoint and authentication preset for an LLM provider."""

    provider_id: str
    display_name: str
    protocol: ProtocolType
    default_base_url: str | None
    default_auth_mode: AuthMode
    default_api_key_env_vars: tuple[str, ...]
    models_endpoint_supported: bool
    requires_https: bool
    is_local: bool
    default_cost_policy: CostPolicy
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        """Serialize preset to a JSON-safe dictionary."""
        return {
            "provider_id": self.provider_id,
            "display_name": self.display_name,
            "protocol": self.protocol,
            "default_base_url": self.default_base_url,
            "default_auth_mode": self.default_auth_mode,
            "default_api_key_env_vars": list(self.default_api_key_env_vars),
            "models_endpoint_supported": self.models_endpoint_supported,
            "requires_https": self.requires_https,
            "is_local": self.is_local,
            "default_cost_policy": self.default_cost_policy,
            "notes": self.notes,
        }


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "openai": ProviderPreset(
        provider_id="openai",
        display_name="OpenAI",
        protocol="openai_compatible",
        default_base_url="https://api.openai.com/v1",
        default_auth_mode="bearer_env",
        default_api_key_env_vars=("OPENAI_API_KEY", "CTF_LLM_API_KEY"),
        models_endpoint_supported=True,
        requires_https=True,
        is_local=False,
        default_cost_policy="paid-allowed",
        notes="Official OpenAI Chat Completions and /models API.",
    ),
    "openrouter": ProviderPreset(
        provider_id="openrouter",
        display_name="OpenRouter",
        protocol="openai_compatible",
        default_base_url="https://openrouter.ai/api/v1",
        default_auth_mode="bearer_env",
        default_api_key_env_vars=("OPENROUTER_API_KEY", "CTF_LLM_API_KEY"),
        models_endpoint_supported=True,
        requires_https=True,
        is_local=False,
        default_cost_policy="free-only",
        notes="OpenAI-compatible router exposing /models pricing and supported_parameters.",
    ),
    "huggingface": ProviderPreset(
        provider_id="huggingface",
        display_name="Hugging Face Inference Providers",
        protocol="openai_compatible",
        default_base_url="https://router.huggingface.co/v1",
        default_auth_mode="bearer_env",
        default_api_key_env_vars=("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "CTF_LLM_API_KEY"),
        models_endpoint_supported=True,
        requires_https=True,
        is_local=False,
        default_cost_policy="unknown",
        notes=(
            "OpenAI-compatible router. Model availability on HF does not guarantee "
            "free hosted inference."
        ),
    ),
    "groq": ProviderPreset(
        provider_id="groq",
        display_name="Groq",
        protocol="openai_compatible",
        default_base_url="https://api.groq.com/openai/v1",
        default_auth_mode="bearer_env",
        default_api_key_env_vars=("GROQ_API_KEY", "CTF_LLM_API_KEY"),
        models_endpoint_supported=True,
        requires_https=True,
        is_local=False,
        default_cost_policy="unknown",
        notes="OpenAI-compatible Groq Cloud API.",
    ),
    "together": ProviderPreset(
        provider_id="together",
        display_name="Together AI",
        protocol="openai_compatible",
        default_base_url="https://api.together.xyz/v1",
        default_auth_mode="bearer_env",
        default_api_key_env_vars=("TOGETHER_API_KEY", "CTF_LLM_API_KEY"),
        models_endpoint_supported=True,
        requires_https=True,
        is_local=False,
        default_cost_policy="unknown",
        notes="OpenAI-compatible Together Inference API.",
    ),
    "cerebras": ProviderPreset(
        provider_id="cerebras",
        display_name="Cerebras",
        protocol="openai_compatible",
        default_base_url="https://api.cerebras.ai/v1",
        default_auth_mode="bearer_env",
        default_api_key_env_vars=("CEREBRAS_API_KEY", "CTF_LLM_API_KEY"),
        models_endpoint_supported=True,
        requires_https=True,
        is_local=False,
        default_cost_policy="unknown",
        notes="OpenAI-compatible Cerebras Cloud API.",
    ),
    "ollama": ProviderPreset(
        provider_id="ollama",
        display_name="Ollama (Local)",
        protocol="openai_compatible",
        default_base_url="http://localhost:11434/v1",
        default_auth_mode="none",
        default_api_key_env_vars=(),
        models_endpoint_supported=True,
        requires_https=False,
        is_local=True,
        default_cost_policy="local",
        notes="Local Ollama OpenAI-compatible server; no API key required on loopback.",
    ),
    "lmstudio": ProviderPreset(
        provider_id="lmstudio",
        display_name="LM Studio (Local)",
        protocol="openai_compatible",
        default_base_url="http://localhost:1234/v1",
        default_auth_mode="none",
        default_api_key_env_vars=(),
        models_endpoint_supported=True,
        requires_https=False,
        is_local=True,
        default_cost_policy="local",
        notes="Local LM Studio OpenAI-compatible server; no API key required on loopback.",
    ),
    "gemini": ProviderPreset(
        provider_id="gemini",
        display_name="Google Gemini",
        protocol="gemini",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        default_auth_mode="header_x_goog_api_key",
        default_api_key_env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY", "CTF_LLM_API_KEY"),
        models_endpoint_supported=True,
        requires_https=True,
        is_local=False,
        default_cost_policy="unknown",
        notes="Native Google Gemini v1beta API (different protocol from OpenAI-compatible).",
    ),
    "custom": ProviderPreset(
        provider_id="custom",
        display_name="Custom OpenAI-Compatible Endpoint",
        protocol="openai_compatible",
        default_base_url=None,
        default_auth_mode="bearer_env",
        default_api_key_env_vars=("CTF_LLM_API_KEY",),
        models_endpoint_supported=True,
        requires_https=True,
        is_local=False,
        default_cost_policy="unknown",
        notes=(
            "Arbitrary custom OpenAI-compatible endpoint. Non-compatible protocols require "
            "a dedicated Python adapter."
        ),
    ),
    "mock": ProviderPreset(
        provider_id="mock",
        display_name="Deterministic Mock Provider",
        protocol="mock",
        default_base_url=None,
        default_auth_mode="none",
        default_api_key_env_vars=(),
        models_endpoint_supported=False,
        requires_https=False,
        is_local=True,
        default_cost_policy="local",
        notes="Offline deterministic provider reserved strictly for unit testing.",
    ),
}


def get_provider_preset(provider_id: str) -> ProviderPreset | None:
    """Return the matching ProviderPreset for a normalized provider identifier, if known."""
    normalized = provider_id.strip().lower()
    if not normalized:
        return None
    return PROVIDER_PRESETS.get(normalized)


def list_provider_presets() -> tuple[ProviderPreset, ...]:
    """Return all registered provider presets in deterministic order."""
    return tuple(PROVIDER_PRESETS.values())


def is_local_hostname(hostname: str | None) -> bool:
    """Return True only when the parsed host resolves strictly to local loopback."""
    if not hostname:
        return False
    cleaned = hostname.strip().lower().strip("[]")
    if cleaned in _LOCAL_HOSTNAMES:
        return True
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    return addr.is_loopback


def normalize_base_url(base_url: str | None) -> str | None:
    """Normalize an optional base URL by trimming whitespace and trailing slashes."""
    if base_url is None:
        return None
    cleaned = base_url.strip()
    if not cleaned:
        return None
    return cleaned.rstrip("/")


def validate_endpoint_url(
    base_url: str | None,
    *,
    allow_local_http: bool = True,
    context: str = "api_base_url",
) -> str | None:
    """Validate endpoint transport security (HTTPS for remote, loopback HTTP if allowed)."""
    normalized = normalize_base_url(base_url)
    if normalized is None:
        return None

    parsed = urllib.parse.urlsplit(normalized)
    scheme = parsed.scheme.lower()
    if scheme not in {"https", "http"}:
        raise ConfigurationError(
            f"{context} must use https:// (or loopback http:// when local), got scheme '{parsed.scheme}'."
        )
    if not parsed.netloc or not parsed.hostname:
        raise ConfigurationError(f"{context} must include a valid hostname.")
    if parsed.username is not None or parsed.password is not None:
        raise ConfigurationError(
            f"{context} must never embed userinfo or API credentials in the URL."
        )
    if parsed.query or parsed.fragment:
        raise ConfigurationError(
            f"{context} must be a base endpoint URL without query strings or fragments."
        )

    is_local = is_local_hostname(parsed.hostname)
    if scheme == "http" and (not allow_local_http or not is_local):
        raise ConfigurationError(
            f"{context} uses insecure http:// for non-local host '{parsed.hostname}'. "
            "HTTPS is required for all remote endpoints."
        )
    return normalized


def resolve_protocol(provider_id: str, explicit_protocol: str | None = None) -> ProtocolType:
    """Resolve the API protocol from an explicit override or known provider preset."""
    if explicit_protocol is not None and explicit_protocol.strip():
        proto = explicit_protocol.strip().lower()
        if proto not in SUPPORTED_PROTOCOLS:
            supported = ", ".join(SUPPORTED_PROTOCOLS)
            raise ConfigurationError(
                f"Unsupported LLM API protocol '{explicit_protocol}'. "
                f"Supported protocols are: {supported}. Arbitrary incompatible API protocols "
                "require adding a dedicated adapter."
            )
        return proto  # type: ignore[return-value]

    preset = get_provider_preset(provider_id)
    if preset is not None:
        return preset.protocol
    # Unknown custom provider names default to openai_compatible unless configured otherwise.
    return "openai_compatible"
