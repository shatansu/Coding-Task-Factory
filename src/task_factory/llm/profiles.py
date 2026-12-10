"""TOML-based model profile registry and separate active-selection state management."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import os
from pathlib import Path
import re
import tempfile
import tomllib
from typing import Any, Literal

from task_factory.errors import ConfigurationError
from task_factory.llm.presets import (
    SUPPORTED_AUTH_MODES,
    SUPPORTED_COST_POLICIES,
    SUPPORTED_PROTOCOLS,
    AuthMode,
    CostPolicy,
    ProtocolType,
    get_provider_preset,
    is_local_hostname,
    resolve_protocol,
    validate_endpoint_url,
)

StructuredOutputMode = Literal["auto", "native_json", "prompt_json", "text"]
SUPPORTED_STRUCTURED_OUTPUT_MODES: tuple[StructuredOutputMode, ...] = (
    "auto",
    "native_json",
    "prompt_json",
    "text",
)

PROFILE_REGISTRY_SCHEMA_VERSION = "1.0"
_PROFILE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RAW_TOKEN_IN_ENV_NAME_RE = re.compile(
    r"^(?:sk-|AIza|hf_[A-Za-z0-9]{8,}$|gsk_[A-Za-z0-9]{8,}$|csk-|or-|xai-)"
)
_FORBIDDEN_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "x-goog-api-key",
        "api-key",
        "cookie",
        "set-cookie",
        "x-auth-token",
    }
)
_SECRET_VALUE_RE = re.compile(
    r"(sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{12,}|hf_[A-Za-z0-9]{10,}|gsk_[A-Za-z0-9]{10,})"
)


def atomic_write_text(path: Path, content: str) -> Path:
    """Write text atomically using a temporary sibling file and os.replace."""
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{resolved.name}.",
        suffix=".tmp",
        dir=str(resolved.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, resolved)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return resolved


def validate_profile_name(name: str) -> str:
    """Validate and normalize a profile registry identifier."""
    normalized = name.strip().lower()
    if not normalized or not _PROFILE_NAME_RE.match(normalized):
        raise ConfigurationError(
            f"Invalid LLM profile name {name!r}. Use 1-64 lowercase chars matching [a-z0-9._-], "
            "starting with a letter or digit."
        )
    return normalized


def validate_api_key_env_name(env_name: str | None, *, auth_mode: AuthMode) -> str | None:
    """Ensure api_key_env holds only an environment variable name, never an actual credential."""
    if env_name is None or not env_name.strip():
        if auth_mode != "none":
            return None
        return None

    candidate = env_name.strip()
    if _RAW_TOKEN_IN_ENV_NAME_RE.search(candidate) or _SECRET_VALUE_RE.search(candidate):
        raise ConfigurationError(
            "api_key_env appears to contain an actual secret or API token. "
            "Store only the environment variable NAME (e.g., OPENROUTER_API_KEY) in TOML profiles."
        )
    if not _ENV_VAR_NAME_RE.match(candidate):
        raise ConfigurationError(
            f"Invalid api_key_env {candidate!r}. Expected a valid environment variable name "
            "such as OPENROUTER_API_KEY or GEMINI_API_KEY (never an actual key value)."
        )
    return candidate


def validate_custom_headers(headers: dict[str, Any] | None) -> dict[str, str]:
    """Validate optional non-secret HTTP headers."""
    if not headers:
        return {}
    cleaned: dict[str, str] = {}
    for raw_key, raw_val in headers.items():
        key = str(raw_key).strip()
        if not key:
            raise ConfigurationError("Custom header names must be non-empty.")
        if key.lower() in _FORBIDDEN_HEADER_NAMES:
            raise ConfigurationError(
                f"Custom header '{key}' is disallowed in TOML profiles because it may hold secrets."
            )
        if "\n" in key or "\r" in key:
            raise ConfigurationError(f"Custom header name {key!r} contains invalid newline characters.")
        val = str(raw_val).strip()
        if "\n" in val or "\r" in val:
            raise ConfigurationError(f"Custom header '{key}' contains invalid newline characters.")
        if _SECRET_VALUE_RE.search(val) or "bearer " in val.lower():
            raise ConfigurationError(
                f"Custom header '{key}' appears to embed a secret or Bearer token. "
                "Do not store credentials in TOML profile headers."
            )
        cleaned[key] = val
    return dict(sorted(cleaned.items()))


def _toml_quote(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\b", "\\b")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\f", "\\f")
        .replace("\r", "\\r")
    )
    return f'"{escaped}"'


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigurationError(f"Cannot serialize non-finite float to TOML: {value!r}")
        return repr(value)
    if isinstance(value, str):
        return _toml_quote(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise ConfigurationError(f"Unsupported value type for TOML serialization: {type(value).__name__}")


@dataclass(frozen=True)
class LLMProfile:
    """Declarative, credential-free configuration profile for an LLM endpoint & model."""

    name: str
    provider_id: str
    model: str
    protocol: ProtocolType | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    auth_mode: AuthMode | None = None
    custom_headers: dict[str, str] = field(default_factory=dict)
    temperature: float = 0.2
    max_output_tokens: int = 2048
    context_window_limit: int | None = None
    timeout_seconds: int = 60
    max_retries: int = 2
    retry_backoff_seconds: float = 1.5
    max_requests: int = 24
    max_total_tokens: int = 250_000
    structured_output_mode: StructuredOutputMode = "auto"
    supports_structured_output: bool | None = None
    cost_policy: CostPolicy | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        normalized_name = validate_profile_name(self.name)
        object.__setattr__(self, "name", normalized_name)

        normalized_provider = self.provider_id.strip().lower()
        if not normalized_provider:
            raise ConfigurationError("Profile provider_id must be non-empty.")
        object.__setattr__(self, "provider_id", normalized_provider)

        preset = get_provider_preset(normalized_provider)
        resolved_protocol = resolve_protocol(
            normalized_provider,
            self.protocol if self.protocol is not None else None,
        )
        if resolved_protocol not in SUPPORTED_PROTOCOLS:
            raise ConfigurationError(f"Unsupported protocol: {resolved_protocol!r}")
        object.__setattr__(self, "protocol", resolved_protocol)

        cleaned_model = self.model.strip()
        if not cleaned_model:
            raise ConfigurationError(f"Profile '{normalized_name}' requires a non-empty model ID.")
        object.__setattr__(self, "model", cleaned_model)

        candidate_url = self.base_url
        if (candidate_url is None or not candidate_url.strip()) and preset is not None:
            candidate_url = preset.default_base_url
        validated_url = validate_endpoint_url(
            candidate_url,
            allow_local_http=True,
            context=f"profile '{normalized_name}' base_url",
        )
        object.__setattr__(self, "base_url", validated_url)

        resolved_auth = self.auth_mode
        if resolved_auth is None:
            if resolved_protocol == "gemini":
                resolved_auth = "header_x_goog_api_key"
            elif preset is not None:
                resolved_auth = preset.default_auth_mode
            else:
                resolved_auth = "bearer_env"
        if resolved_auth not in SUPPORTED_AUTH_MODES:
            raise ConfigurationError(
                f"Profile '{normalized_name}' has invalid auth_mode {resolved_auth!r}."
            )
        if resolved_protocol == "mock":
            resolved_auth = "none"
        object.__setattr__(self, "auth_mode", resolved_auth)

        default_env = (
            preset.default_api_key_env_vars[0]
            if preset is not None and preset.default_api_key_env_vars
            else None
        )
        candidate_env = self.api_key_env
        if (candidate_env is None or not candidate_env.strip()) and resolved_auth != "none":
            if default_env is not None:
                candidate_env = default_env
            else:
                slug = re.sub(r"[^A-Za-z0-9]+", "_", normalized_provider).strip("_").upper() or "CUSTOM"
                candidate_env = f"{slug}_API_KEY"
        validated_env = validate_api_key_env_name(candidate_env, auth_mode=resolved_auth)
        object.__setattr__(self, "api_key_env", validated_env)

        cleaned_headers = validate_custom_headers(self.custom_headers)
        object.__setattr__(self, "custom_headers", cleaned_headers)

        temp = float(self.temperature)
        if not math.isfinite(temp) or not (0.0 <= temp <= 2.0):
            raise ConfigurationError(
                f"Profile '{normalized_name}' temperature must be between 0.0 and 2.0."
            )
        object.__setattr__(self, "temperature", temp)

        if self.max_output_tokens <= 0:
            raise ConfigurationError(
                f"Profile '{normalized_name}' max_output_tokens must be positive."
            )
        if self.context_window_limit is not None and self.context_window_limit <= 0:
            raise ConfigurationError(
                f"Profile '{normalized_name}' context_window_limit must be positive when set."
            )
        if self.timeout_seconds <= 0:
            raise ConfigurationError(
                f"Profile '{normalized_name}' timeout_seconds must be positive."
            )
        if self.max_retries < 0:
            raise ConfigurationError(
                f"Profile '{normalized_name}' max_retries must be non-negative."
            )
        backoff = float(self.retry_backoff_seconds)
        if not math.isfinite(backoff) or backoff < 0.0:
            raise ConfigurationError(
                f"Profile '{normalized_name}' retry_backoff_seconds must be non-negative."
            )
        object.__setattr__(self, "retry_backoff_seconds", backoff)
        if self.max_requests <= 0 or self.max_total_tokens <= 0:
            raise ConfigurationError(
                f"Profile '{normalized_name}' budgets max_requests and max_total_tokens must be positive."
            )

        if self.structured_output_mode not in SUPPORTED_STRUCTURED_OUTPUT_MODES:
            raise ConfigurationError(
                f"Profile '{normalized_name}' invalid structured_output_mode "
                f"{self.structured_output_mode!r}."
            )

        resolved_cost = self.cost_policy
        if resolved_cost is None:
            if preset is not None:
                resolved_cost = preset.default_cost_policy
            else:
                resolved_cost = "unknown"
        if resolved_cost not in SUPPORTED_COST_POLICIES:
            raise ConfigurationError(
                f"Profile '{normalized_name}' invalid cost_policy {resolved_cost!r}."
            )
        object.__setattr__(self, "cost_policy", resolved_cost)

    @property
    def is_local_endpoint(self) -> bool:
        if self.protocol == "mock":
            return True
        if not self.base_url:
            preset = get_provider_preset(self.provider_id)
            return preset.is_local if preset is not None else False
        import urllib.parse

        parsed = urllib.parse.urlsplit(self.base_url)
        return is_local_hostname(parsed.hostname)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "provider_id": self.provider_id,
            "protocol": self.protocol,
            "base_url": self.base_url,
            "model": self.model,
            "api_key_env": self.api_key_env,
            "auth_mode": self.auth_mode,
            "custom_headers": dict(self.custom_headers),
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "context_window_limit": self.context_window_limit,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "retry_backoff_seconds": self.retry_backoff_seconds,
            "max_requests": self.max_requests,
            "max_total_tokens": self.max_total_tokens,
            "structured_output_mode": self.structured_output_mode,
            "supports_structured_output": self.supports_structured_output,
            "cost_policy": self.cost_policy,
            "is_local_endpoint": self.is_local_endpoint,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> LLMProfile:
        return cls(
            name=name,
            provider_id=str(data.get("provider_id", "custom")),
            protocol=data.get("protocol"),
            base_url=data.get("base_url"),
            model=str(data.get("model", "")),
            api_key_env=data.get("api_key_env"),
            auth_mode=data.get("auth_mode"),
            custom_headers=dict(data.get("custom_headers", {}) or {}),
            temperature=float(data.get("temperature", 0.2)),
            max_output_tokens=int(data.get("max_output_tokens", 2048)),
            context_window_limit=(
                int(data["context_window_limit"])
                if data.get("context_window_limit") is not None
                else None
            ),
            timeout_seconds=int(data.get("timeout_seconds", 60)),
            max_retries=int(data.get("max_retries", 2)),
            retry_backoff_seconds=float(data.get("retry_backoff_seconds", 1.5)),
            max_requests=int(data.get("max_requests", 24)),
            max_total_tokens=int(data.get("max_total_tokens", 250_000)),
            structured_output_mode=data.get("structured_output_mode", "auto"),
            supports_structured_output=data.get("supports_structured_output"),
            cost_policy=data.get("cost_policy"),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class LLMSelectionState:
    """Separately persisted active profile and explicit fallback chain selection."""

    active_profile: str | None = None
    fallback_enabled: bool = False
    fallback_profiles: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.active_profile is not None and self.active_profile.strip():
            object.__setattr__(self, "active_profile", validate_profile_name(self.active_profile))
        else:
            object.__setattr__(self, "active_profile", None)

        seen: list[str] = []
        for raw_name in self.fallback_profiles:
            norm = validate_profile_name(raw_name)
            if norm != self.active_profile and norm not in seen:
                seen.append(norm)
        object.__setattr__(self, "fallback_profiles", tuple(seen))

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_profile": self.active_profile,
            "fallback_enabled": self.fallback_enabled,
            "fallback_profiles": list(self.fallback_profiles),
        }


def default_profiles_path(root: Path | None = None) -> Path:
    base = root if root is not None else Path.cwd()
    return (base / "config" / "llm_profiles.toml").resolve()


def default_state_path(profiles_path: Path) -> Path:
    return (profiles_path.resolve().parent / "llm_state.toml").resolve()


class LLMProfileRegistry:
    """Manages TOML model profiles (`config/llm_profiles.toml`) and active state (`llm_state.toml`)."""

    def __init__(
        self,
        *,
        profiles_path: Path | None = None,
        state_path: Path | None = None,
    ) -> None:
        self.profiles_path = (profiles_path or default_profiles_path()).resolve()
        self.state_path = (state_path or default_state_path(self.profiles_path)).resolve()

    def load_profiles(self) -> dict[str, LLMProfile]:
        """Load all validated profiles from the TOML registry file."""
        if not self.profiles_path.exists():
            return {}
        try:
            raw_text = self.profiles_path.read_text(encoding="utf-8")
            parsed = tomllib.loads(raw_text)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigurationError(
                f"Failed to parse LLM profiles registry at {self.profiles_path}: {exc}"
            ) from exc

        profiles_table = parsed.get("profiles", {})
        if profiles_table is None:
            return {}
        if not isinstance(profiles_table, dict):
            raise ConfigurationError(
                f"Invalid [profiles] table in {self.profiles_path}; expected a TOML table."
            )

        loaded: dict[str, LLMProfile] = {}
        for name in sorted(profiles_table):
            entry = profiles_table[name]
            if not isinstance(entry, dict):
                raise ConfigurationError(
                    f"Profile entry [profiles.{name}] in {self.profiles_path} must be a TOML table."
                )
            profile = LLMProfile.from_dict(name, entry)
            loaded[profile.name] = profile
        return loaded

    def save_profiles(self, profiles: dict[str, LLMProfile]) -> Path:
        """Persist profiles atomically to config/llm_profiles.toml (never writing API secrets)."""
        lines: list[str] = [
            "# Coding Task Factory LLM model profile registry.",
            "# Stores non-secret provider, endpoint, budget, and capability settings.",
            "# NEVER store actual API keys or tokens in this file.",
            f"schema_version = {_toml_value(PROFILE_REGISTRY_SCHEMA_VERSION)}",
            "",
        ]
        for name in sorted(profiles):
            profile = profiles[name]
            lines.append(f"[profiles.{profile.name}]")
            lines.append(f"provider_id = {_toml_value(profile.provider_id)}")
            lines.append(f"protocol = {_toml_value(profile.protocol)}")
            if profile.base_url is not None:
                lines.append(f"base_url = {_toml_value(profile.base_url)}")
            lines.append(f"model = {_toml_value(profile.model)}")
            if profile.api_key_env is not None:
                lines.append(f"api_key_env = {_toml_value(profile.api_key_env)}")
            lines.append(f"auth_mode = {_toml_value(profile.auth_mode)}")
            lines.append(f"temperature = {_toml_value(profile.temperature)}")
            lines.append(f"max_output_tokens = {_toml_value(profile.max_output_tokens)}")
            if profile.context_window_limit is not None:
                lines.append(
                    f"context_window_limit = {_toml_value(profile.context_window_limit)}"
                )
            lines.append(f"timeout_seconds = {_toml_value(profile.timeout_seconds)}")
            lines.append(f"max_retries = {_toml_value(profile.max_retries)}")
            lines.append(f"retry_backoff_seconds = {_toml_value(profile.retry_backoff_seconds)}")
            lines.append(f"max_requests = {_toml_value(profile.max_requests)}")
            lines.append(f"max_total_tokens = {_toml_value(profile.max_total_tokens)}")
            lines.append(
                f"structured_output_mode = {_toml_value(profile.structured_output_mode)}"
            )
            if profile.supports_structured_output is not None:
                lines.append(
                    "supports_structured_output = "
                    + _toml_value(profile.supports_structured_output)
                )
            lines.append(f"cost_policy = {_toml_value(profile.cost_policy)}")
            if profile.notes:
                lines.append(f"notes = {_toml_value(profile.notes)}")
            if profile.custom_headers:
                lines.append(f"[profiles.{profile.name}.custom_headers]")
                for hdr_key, hdr_val in sorted(profile.custom_headers.items()):
                    lines.append(f"{_toml_quote(hdr_key)} = {_toml_value(hdr_val)}")
            lines.append("")

        serialized = "\n".join(lines)
        # Validate round-trip TOML before writing to disk.
        tomllib.loads(serialized)
        return atomic_write_text(self.profiles_path, serialized)

    def load_state(self) -> LLMSelectionState:
        """Load active profile and fallback configuration separately from model definitions."""
        if not self.state_path.exists():
            return LLMSelectionState()
        try:
            raw_text = self.state_path.read_text(encoding="utf-8")
            parsed = tomllib.loads(raw_text)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigurationError(
                f"Failed to parse LLM selection state at {self.state_path}: {exc}"
            ) from exc

        selection = parsed.get("selection", parsed)
        if not isinstance(selection, dict):
            raise ConfigurationError(f"Invalid selection state format in {self.state_path}.")
        active_raw = selection.get("active_profile")
        if active_raw == "":
            active_raw = None
        fallback_enabled = bool(selection.get("fallback_enabled", False))
        fallback_raw = selection.get("fallback_profiles", [])
        if fallback_raw is None:
            fallback_raw = []
        if not isinstance(fallback_raw, list):
            raise ConfigurationError(
                f"fallback_profiles in {self.state_path} must be an array of profile names."
            )
        return LLMSelectionState(
            active_profile=str(active_raw) if active_raw is not None else None,
            fallback_enabled=fallback_enabled,
            fallback_profiles=tuple(str(item) for item in fallback_raw),
        )

    def save_state(self, state: LLMSelectionState) -> Path:
        """Persist active profile and fallback state atomically to config/llm_state.toml."""
        lines: list[str] = [
            "# Coding Task Factory active LLM selection state.",
            "# Kept separate from model-specific profile definitions in llm_profiles.toml.",
            f"schema_version = {_toml_value(PROFILE_REGISTRY_SCHEMA_VERSION)}",
            "",
            "[selection]",
        ]
        if state.active_profile is not None:
            lines.append(f"active_profile = {_toml_value(state.active_profile)}")
        lines.append(f"fallback_enabled = {_toml_value(state.fallback_enabled)}")
        lines.append(f"fallback_profiles = {_toml_value(list(state.fallback_profiles))}")
        lines.append("")

        serialized = "\n".join(lines)
        tomllib.loads(serialized)
        return atomic_write_text(self.state_path, serialized)

    def list_profiles(self) -> list[LLMProfile]:
        profiles = self.load_profiles()
        return [profiles[name] for name in sorted(profiles)]

    def get_profile(self, name: str) -> LLMProfile:
        normalized = validate_profile_name(name)
        profiles = self.load_profiles()
        if normalized not in profiles:
            available = ", ".join(sorted(profiles)) or "(none)"
            raise ConfigurationError(
                f"LLM profile '{normalized}' was not found in {self.profiles_path}. "
                f"Available profiles: {available}."
            )
        return profiles[normalized]

    def get_active_profile(self) -> LLMProfile | None:
        state = self.load_state()
        if state.active_profile is None:
            return None
        profiles = self.load_profiles()
        if state.active_profile not in profiles:
            raise ConfigurationError(
                f"Active LLM profile '{state.active_profile}' in {self.state_path} "
                f"does not exist in {self.profiles_path}.",
                hint=f"Run 'task-factory llm use <profile>' or add '{state.active_profile}'.",
            )
        return profiles[state.active_profile]

    def add_profile(
        self,
        profile: LLMProfile,
        *,
        activate: bool = False,
        overwrite: bool = False,
    ) -> LLMProfile:
        profiles = self.load_profiles()
        if profile.name in profiles and not overwrite:
            raise ConfigurationError(
                f"LLM profile '{profile.name}' already exists in {self.profiles_path}. "
                "Use 'task-factory llm update' to modify it."
            )
        profiles[profile.name] = profile
        self.save_profiles(profiles)
        if activate:
            self.use_profile(profile.name)
        return profile

    def update_profile(self, name: str, **updates: Any) -> LLMProfile:
        profiles = self.load_profiles()
        normalized = validate_profile_name(name)
        if normalized not in profiles:
            raise ConfigurationError(
                f"Cannot update unknown LLM profile '{normalized}'."
            )
        existing = profiles[normalized]
        filtered = {key: val for key, val in updates.items() if val is not None}
        if "custom_headers" in filtered and filtered["custom_headers"] is None:
            filtered["custom_headers"] = existing.custom_headers
        updated = replace(existing, **filtered)
        profiles[updated.name] = updated
        self.save_profiles(profiles)
        return updated

    def remove_profile(self, name: str) -> LLMProfile:
        profiles = self.load_profiles()
        normalized = validate_profile_name(name)
        if normalized not in profiles:
            raise ConfigurationError(f"Cannot remove unknown LLM profile '{normalized}'.")
        removed = profiles.pop(normalized)
        self.save_profiles(profiles)

        state = self.load_state()
        new_active = None if state.active_profile == normalized else state.active_profile
        new_fallbacks = tuple(item for item in state.fallback_profiles if item != normalized)
        if new_active != state.active_profile or new_fallbacks != state.fallback_profiles:
            self.save_state(
                LLMSelectionState(
                    active_profile=new_active,
                    fallback_enabled=state.fallback_enabled,
                    fallback_profiles=new_fallbacks,
                )
            )
        return removed

    def use_profile(self, name: str) -> LLMProfile:
        profile = self.get_profile(name)
        current = self.load_state()
        self.save_state(
            LLMSelectionState(
                active_profile=profile.name,
                fallback_enabled=current.fallback_enabled,
                fallback_profiles=current.fallback_profiles,
            )
        )
        return profile

    def configure_fallback(
        self,
        *,
        enabled: bool,
        fallback_profiles: list[str] | tuple[str, ...] | None = None,
    ) -> LLMSelectionState:
        profiles = self.load_profiles()
        state = self.load_state()
        chosen = (
            tuple(fallback_profiles)
            if fallback_profiles is not None
            else state.fallback_profiles
        )
        validated: list[str] = []
        for item in chosen:
            norm = validate_profile_name(item)
            if norm not in profiles:
                raise ConfigurationError(
                    f"Fallback profile '{norm}' does not exist in {self.profiles_path}."
                )
            if norm != state.active_profile and norm not in validated:
                validated.append(norm)

        new_state = LLMSelectionState(
            active_profile=state.active_profile,
            fallback_enabled=enabled,
            fallback_profiles=tuple(validated),
        )
        self.save_state(new_state)
        return new_state

    def resolve_fallback_profiles(
        self,
        *,
        primary_name: str | None = None,
        override_profiles: tuple[str, ...] | None = None,
        allow_disabled: bool = False,
    ) -> list[LLMProfile]:
        """Resolve configured fallback profiles, validating existence and skipping primary."""
        state = self.load_state()
        if not allow_disabled and not state.fallback_enabled and override_profiles is None:
            return []
        names = override_profiles if override_profiles is not None else state.fallback_profiles
        if not names:
            return []
        profiles = self.load_profiles()
        primary_norm = validate_profile_name(primary_name) if primary_name else state.active_profile
        resolved: list[LLMProfile] = []
        for item in names:
            norm = validate_profile_name(item)
            if norm == primary_norm:
                continue
            if norm not in profiles:
                raise ConfigurationError(
                    f"Configured fallback profile '{norm}' was not found in {self.profiles_path}."
                )
            if profiles[norm] not in resolved:
                resolved.append(profiles[norm])
        return resolved
