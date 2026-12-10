"""Typed configuration models, validation, and environment/TOML loaders."""

from __future__ import annotations

import math
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Literal

from task_factory.errors import ConfigurationError
from task_factory.llm.presets import (
    SUPPORTED_AUTH_MODES,
    SUPPORTED_COST_POLICIES,
    SUPPORTED_PROTOCOLS,
    AuthMode,
    CostPolicy,
    ProtocolType,
    get_provider_preset,
    normalize_base_url,
    resolve_protocol,
    validate_endpoint_url,
)
from task_factory.llm.profiles import (
    LLMProfile,
    LLMProfileRegistry,
    SUPPORTED_STRUCTURED_OUTPUT_MODES,
    StructuredOutputMode,
    default_state_path,
    validate_api_key_env_name,
    validate_custom_headers,
    validate_profile_name,
)
from task_factory.logging import LogFormat
from task_factory.logging import redact_sensitive_data

ExecutionBackend = Literal["auto", "wsl", "native"]
WorkspaceStrategy = Literal["git_clone"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
LLMProviderName = str
LLMTransportMode = Literal["auto", "sdk", "http"]

DEFAULT_REPO_PATH = Path("../pallets click repo/click")
DEFAULT_BASE_COMMIT = "cf19179e8e2fd54c601378cec9e0d21bb12b6fb1"
DEFAULT_EXPECTED_VERSION = "8.5.1"

_SHA1_HEX_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_VERSION_RE = re.compile(r"^\d+(?:\.\d+){0,2}$")
_ENV_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def parse_version_tuple(version_str: str) -> tuple[int, int, int]:
    """Parse a semantic version string (major[.minor[.patch]]) into a 3-tuple."""
    cleaned = version_str.strip()
    if not cleaned or not _VERSION_RE.match(cleaned):
        raise ConfigurationError(
            f"Invalid semantic version string: {version_str!r}",
            code="CONFIG_INVALID_VERSION",
            details={"value": version_str},
            hint="Expected a numeric version like '0.25.0' or '3.13'.",
        )
    parts = [int(part) for part in cleaned.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _parse_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ConfigurationError(
        f"Invalid boolean value for {field_name}: {value!r}",
        code="CONFIG_INVALID_BOOL",
        details={"field": field_name, "value": value},
        hint="Use true/false, yes/no, 1/0, or on/off.",
    )


def _parse_positive_int(value: Any, *, field_name: str) -> int:
    return _parse_int_bound(value, field_name=field_name, minimum=1)


def _parse_non_negative_int(value: Any, *, field_name: str) -> int:
    return _parse_int_bound(value, field_name=field_name, minimum=0)


def _parse_int_bound(value: Any, *, field_name: str, minimum: int) -> int:
    if isinstance(value, bool):
        raise ConfigurationError(
            f"Expected integer for {field_name}, got boolean {value!r}.",
            code="CONFIG_INVALID_INT",
            details={"field": field_name, "value": value},
        )
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"Invalid integer value for {field_name}: {value!r}",
            code="CONFIG_INVALID_INT",
            details={"field": field_name, "value": value},
        ) from exc
    if parsed < minimum:
        raise ConfigurationError(
            f"{field_name} must be >= {minimum} (got {parsed}).",
            code="CONFIG_OUT_OF_RANGE",
            details={"field": field_name, "value": parsed},
        )
    return parsed


def _parse_float_bound(
    value: Any,
    *,
    field_name: str,
    minimum: float,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool):
        raise ConfigurationError(
            f"Expected float for {field_name}, got boolean {value!r}.",
            code="CONFIG_INVALID_FLOAT",
            details={"field": field_name, "value": value},
        )
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"Invalid float value for {field_name}: {value!r}",
            code="CONFIG_INVALID_FLOAT",
            details={"field": field_name, "value": value},
        ) from exc
    if not math.isfinite(parsed) or parsed < minimum or (maximum is not None and parsed > maximum):
        raise ConfigurationError(
            f"{field_name} out of range or non-finite (got {parsed}).",
            code="CONFIG_OUT_OF_RANGE",
            details={"field": field_name, "value": parsed},
        )
    return parsed


def _require_non_empty_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(
            f"{field_name} must be a non-empty string.",
            code="CONFIG_EMPTY_STRING",
            details={"field": field_name, "value": value},
        )
    return value.strip()


def _coerce_path(value: Any, *, field_name: str) -> Path:
    if isinstance(value, Path):
        text = str(value)
    elif isinstance(value, str):
        text = value.strip()
    else:
        raise ConfigurationError(
            f"{field_name} must be a filesystem path.",
            code="CONFIG_INVALID_PATH",
            details={"field": field_name, "value": value},
        )
    if not text:
        raise ConfigurationError(
            f"{field_name} must not be empty.",
            code="CONFIG_EMPTY_PATH",
            details={"field": field_name},
        )
    return Path(text)


def _parse_str_tuple(value: Any, *, field_name: str) -> tuple[str, ...]:
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        items = [_require_non_empty_str(item, field_name=field_name) for item in value]
    else:
        raise ConfigurationError(
            f"{field_name} must be a list of strings or a comma-separated string.",
            code="CONFIG_INVALID_LIST",
            details={"field": field_name, "value": value},
        )
    return tuple(dict.fromkeys(items))


def _parse_tools_tuple(value: Any, *, field_name: str) -> tuple[str, ...]:
    return _parse_str_tuple(value, field_name=field_name)


def _unquote_env_value(raw: str) -> str:
    stripped = raw.strip()
    if not stripped:
        return ""
    if (stripped.startswith('"') and stripped.endswith('"')) or (
        stripped.startswith("'") and stripped.endswith("'")
    ):
        if len(stripped) >= 2:
            inner = stripped[1:-1]
            if stripped.startswith('"'):
                return (
                    inner.replace('\\"', '"')
                    .replace("\\n", "\n")
                    .replace("\\t", "\t")
                )
            return inner
    # Unquoted value: strip trailing inline comment preceded by whitespace.
    if " #" in stripped:
        stripped = stripped.split(" #", 1)[0].rstrip()
    return stripped


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a `.env` file into key-value pairs without mutating `os.environ`."""
    if not path.exists():
        raise ConfigurationError(
            f"Environment file not found: {path}",
            code="CONFIG_ENV_FILE_MISSING",
            details={"path": str(path)},
        )
    if not path.is_file():
        raise ConfigurationError(
            f"Environment path is not a file: {path}",
            code="CONFIG_ENV_FILE_INVALID",
            details={"path": str(path)},
        )

    parsed: dict[str, str] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENV_LINE_RE.match(stripped)
        if not match:
            raise ConfigurationError(
                f"Malformed line {line_no} in env file {path}: {raw_line!r}",
                code="CONFIG_ENV_SYNTAX_ERROR",
                details={"path": str(path), "line": line_no},
                hint="Use KEY=VALUE syntax or prefix comments with '#'.",
            )
        key, raw_value = match.groups()
        parsed[key] = _unquote_env_value(raw_value)
    return parsed


@dataclass(frozen=True)
class RepositoryConfig:
    """Target repository identity and baseline invariants."""

    path: Path = DEFAULT_REPO_PATH
    expected_base_commit: str = DEFAULT_BASE_COMMIT
    expected_version: str | None = DEFAULT_EXPECTED_VERSION
    require_clean_worktree: bool = True
    test_runner: Literal["pytest"] = "pytest"
    preserve_repo_pytest_config: bool = True

    def __post_init__(self) -> None:
        path = _coerce_path(self.path, field_name="repository.path")
        object.__setattr__(self, "path", path)

        commit = _require_non_empty_str(
            self.expected_base_commit,
            field_name="repository.expected_base_commit",
        )
        if not _SHA1_HEX_RE.match(commit):
            raise ConfigurationError(
                f"repository.expected_base_commit must be a 40-char hex SHA-1 (got {commit!r}).",
                code="CONFIG_INVALID_COMMIT",
                details={"field": "repository.expected_base_commit", "value": commit},
            )
        object.__setattr__(self, "expected_base_commit", commit.lower())

        if self.expected_version is not None:
            cleaned_ver = self.expected_version.strip()
            object.__setattr__(self, "expected_version", cleaned_ver or None)

        object.__setattr__(
            self,
            "require_clean_worktree",
            _parse_bool(self.require_clean_worktree, field_name="repository.require_clean_worktree"),
        )
        if self.test_runner != "pytest":
            raise ConfigurationError(
                f"Unsupported repository.test_runner: {self.test_runner!r}",
                code="CONFIG_UNSUPPORTED_RUNNER",
                details={"field": "repository.test_runner", "value": self.test_runner},
                hint="Only 'pytest' is supported.",
            )
        object.__setattr__(
            self,
            "preserve_repo_pytest_config",
            _parse_bool(
                self.preserve_repo_pytest_config,
                field_name="repository.preserve_repo_pytest_config",
            ),
        )


@dataclass(frozen=True)
class RuntimeEnvironmentConfig:
    """Host and Linux/WSL runtime requirements for Docker and Harbor."""

    execution_backend: ExecutionBackend = "auto"
    wsl_distro: str = "Ubuntu"
    harbor_executable: str = "harbor"
    harbor_min_version: str = "0.25.0"
    harbor_max_version_exclusive: str = "0.26.0"
    python_min_version: str = "3.11.0"
    target_linux_python_version: str = "3.13"
    required_system_tools: tuple[str, ...] = ("less",)
    command_timeout_seconds: int = 120

    def __post_init__(self) -> None:
        if self.execution_backend not in ("auto", "wsl", "native"):
            raise ConfigurationError(
                f"Invalid environment.execution_backend: {self.execution_backend!r}",
                code="CONFIG_INVALID_BACKEND",
                details={"field": "environment.execution_backend"},
                hint="Choose one of: auto, wsl, native.",
            )
        object.__setattr__(
            self,
            "wsl_distro",
            _require_non_empty_str(self.wsl_distro, field_name="environment.wsl_distro"),
        )
        object.__setattr__(
            self,
            "harbor_executable",
            _require_non_empty_str(
                self.harbor_executable,
                field_name="environment.harbor_executable",
            ),
        )

        min_h = parse_version_tuple(self.harbor_min_version)
        max_h = parse_version_tuple(self.harbor_max_version_exclusive)
        if min_h >= max_h:
            raise ConfigurationError(
                "environment.harbor_min_version must be strictly lower than "
                "environment.harbor_max_version_exclusive.",
                code="CONFIG_INVALID_VERSION_RANGE",
                details={
                    "harbor_min_version": self.harbor_min_version,
                    "harbor_max_version_exclusive": self.harbor_max_version_exclusive,
                },
            )
        parse_version_tuple(self.python_min_version)
        parse_version_tuple(self.target_linux_python_version)

        object.__setattr__(
            self,
            "required_system_tools",
            _parse_tools_tuple(
                self.required_system_tools,
                field_name="environment.required_system_tools",
            ),
        )
        object.__setattr__(
            self,
            "command_timeout_seconds",
            _parse_positive_int(
                self.command_timeout_seconds,
                field_name="environment.command_timeout_seconds",
            ),
        )


@dataclass(frozen=True)
class WorkspaceConfig:
    """Configuration for isolated per-task temporary workspaces."""

    root_dir: Path = Path(".task-factory-workspaces")
    cleanup_on_exit: bool = True
    isolation_strategy: WorkspaceStrategy = "git_clone"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "root_dir",
            _coerce_path(self.root_dir, field_name="workspace.root_dir"),
        )
        object.__setattr__(
            self,
            "cleanup_on_exit",
            _parse_bool(self.cleanup_on_exit, field_name="workspace.cleanup_on_exit"),
        )
        if self.isolation_strategy != "git_clone":
            raise ConfigurationError(
                f"Unsupported workspace.isolation_strategy: {self.isolation_strategy!r}",
                code="CONFIG_INVALID_WORKSPACE_STRATEGY",
                details={"field": "workspace.isolation_strategy"},
                hint="Only 'git_clone' is supported.",
            )


@dataclass(frozen=True)
class LoggingConfig:
    """Structured logging settings."""

    level: LogLevel = "INFO"
    format: LogFormat = "console"
    file: Path | None = None

    def __post_init__(self) -> None:
        normalized_level = _require_non_empty_str(self.level, field_name="logging.level").upper()
        if normalized_level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise ConfigurationError(
                f"Unsupported logging.level: {self.level!r}",
                code="CONFIG_INVALID_LOG_LEVEL",
                details={"field": "logging.level"},
                hint="Choose one of: DEBUG, INFO, WARNING, ERROR.",
            )
        object.__setattr__(self, "level", normalized_level)

        normalized_format = _require_non_empty_str(self.format, field_name="logging.format").lower()
        if normalized_format not in ("console", "json"):
            raise ConfigurationError(
                f"Unsupported logging.format: {self.format!r}",
                code="CONFIG_INVALID_LOG_FORMAT",
                details={"field": "logging.format"},
                hint="Choose 'console' or 'json'.",
            )
        object.__setattr__(self, "format", normalized_format)

        if self.file is not None:
            if isinstance(self.file, str) and not self.file.strip():
                object.__setattr__(self, "file", None)
            else:
                object.__setattr__(self, "file", _coerce_path(self.file, field_name="logging.file"))


@dataclass(frozen=True)
class AnalyzerConfig:
    """Configuration for Phase 2 static repository intelligence analysis."""

    max_file_size_bytes: int = 1_048_576
    exclude_globs: tuple[str, ...] = ()
    max_doc_files: int = 100
    max_doc_excerpts_per_file: int = 10
    max_excerpt_chars: int = 400
    max_code_examples_per_file: int = 8
    use_isolated_workspace: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "max_file_size_bytes",
            _parse_positive_int(
                self.max_file_size_bytes,
                field_name="analyzer.max_file_size_bytes",
            ),
        )
        object.__setattr__(
            self,
            "exclude_globs",
            _parse_str_tuple(self.exclude_globs, field_name="analyzer.exclude_globs"),
        )
        object.__setattr__(
            self,
            "max_doc_files",
            _parse_positive_int(self.max_doc_files, field_name="analyzer.max_doc_files"),
        )
        object.__setattr__(
            self,
            "max_doc_excerpts_per_file",
            _parse_positive_int(
                self.max_doc_excerpts_per_file,
                field_name="analyzer.max_doc_excerpts_per_file",
            ),
        )
        object.__setattr__(
            self,
            "max_excerpt_chars",
            _parse_positive_int(
                self.max_excerpt_chars,
                field_name="analyzer.max_excerpt_chars",
            ),
        )
        object.__setattr__(
            self,
            "max_code_examples_per_file",
            _parse_positive_int(
                self.max_code_examples_per_file,
                field_name="analyzer.max_code_examples_per_file",
            ),
        )
        object.__setattr__(
            self,
            "use_isolated_workspace",
            _parse_bool(
                self.use_isolated_workspace,
                field_name="analyzer.use_isolated_workspace",
            ),
        )


@dataclass(frozen=True)
class LLMConfig:
    """Provider-independent LLM configuration supporting named TOML profiles and env overrides."""

    provider: LLMProviderName = "openai"
    protocol: ProtocolType | None = None
    model: str | None = None
    api_base_url: str | None = None
    api_key_env_var: str | None = None
    auth_mode: AuthMode | None = None
    custom_headers: dict[str, str] = field(default_factory=dict)
    timeout_seconds: int = 60
    max_retries: int = 2
    retry_backoff_seconds: float = 1.5
    max_requests: int = 24
    max_total_tokens: int = 250_000
    max_output_tokens: int = 2048
    context_window_limit: int | None = None
    temperature: float = 0.2
    transport: LLMTransportMode = "auto"
    structured_output_mode: StructuredOutputMode = "auto"
    cost_policy: CostPolicy | None = None
    allow_paid_consent: bool = False
    profile_name: str | None = None
    profiles_path: Path = Path("config/llm_profiles.toml")
    state_path: Path | None = None
    fallback_enabled: bool = False
    fallback_profiles: tuple[str, ...] = ()

    @property
    def resolved_protocol(self) -> ProtocolType:
        return resolve_protocol(self.provider, self.protocol)

    @property
    def resolved_auth_mode(self) -> AuthMode:
        if self.auth_mode is not None:
            return self.auth_mode
        if self.resolved_protocol == "mock":
            return "none"
        if self.resolved_protocol == "gemini":
            return "header_x_goog_api_key"
        preset = get_provider_preset(self.provider)
        return preset.default_auth_mode if preset is not None else "bearer_env"

    @property
    def resolved_cost_policy(self) -> CostPolicy:
        if self.cost_policy is not None:
            return self.cost_policy
        preset = get_provider_preset(self.provider)
        return preset.default_cost_policy if preset is not None else "unknown"

    def __post_init__(self) -> None:
        normalized_provider = _require_non_empty_str(
            self.provider, field_name="llm.provider"
        ).lower()
        if (
            normalized_provider not in ("openai", "gemini", "mock", "custom")
            and get_provider_preset(normalized_provider) is None
            and self.api_base_url is None
            and self.protocol is None
        ):
            raise ConfigurationError(
                (
                    f"Unsupported llm.provider {self.provider!r}: not a known preset and "
                    "no api_base_url or protocol was configured."
                ),
                code="CONFIG_INVALID_LLM_PROVIDER",
                details={"field": "llm.provider"},
                hint="Choose a preset provider or supply api_base_url/protocol for a custom compatible endpoint.",
            )
        object.__setattr__(self, "provider", normalized_provider)

        if self.protocol is not None:
            raw_proto = str(self.protocol).strip().lower()
            if not raw_proto:
                object.__setattr__(self, "protocol", None)
            elif raw_proto not in SUPPORTED_PROTOCOLS:
                raise ConfigurationError(
                    f"Unsupported llm.protocol: {self.protocol!r}",
                    code="CONFIG_INVALID_LLM_PROTOCOL",
                    details={"field": "llm.protocol"},
                    hint=f"Choose one of: {', '.join(SUPPORTED_PROTOCOLS)}.",
                )
            else:
                object.__setattr__(self, "protocol", raw_proto)

        for opt_attr in ("model", "api_base_url", "api_key_env_var", "profile_name"):
            val = getattr(self, opt_attr)
            if val is not None:
                cleaned = str(val).strip()
                object.__setattr__(self, opt_attr, cleaned or None)

        if self.profile_name is not None:
            object.__setattr__(self, "profile_name", validate_profile_name(self.profile_name))

        if self.api_base_url is not None:
            validated_url = validate_endpoint_url(
                self.api_base_url,
                allow_local_http=True,
                context="llm.api_base_url",
            )
            object.__setattr__(self, "api_base_url", validated_url)

        if self.auth_mode is not None:
            raw_auth = str(self.auth_mode).strip().lower()
            if not raw_auth:
                object.__setattr__(self, "auth_mode", None)
            elif raw_auth not in SUPPORTED_AUTH_MODES:
                raise ConfigurationError(
                    f"Unsupported llm.auth_mode: {self.auth_mode!r}",
                    code="CONFIG_INVALID_LLM_AUTH_MODE",
                    details={"field": "llm.auth_mode"},
                )
            else:
                object.__setattr__(self, "auth_mode", raw_auth)

        if self.api_key_env_var is not None:
            validate_api_key_env_name(
                self.api_key_env_var,
                auth_mode=self.resolved_auth_mode,
            )

        object.__setattr__(
            self,
            "custom_headers",
            validate_custom_headers(dict(self.custom_headers or {})),
        )

        object.__setattr__(
            self,
            "timeout_seconds",
            _parse_positive_int(self.timeout_seconds, field_name="llm.timeout_seconds"),
        )
        object.__setattr__(
            self,
            "max_retries",
            _parse_non_negative_int(self.max_retries, field_name="llm.max_retries"),
        )
        object.__setattr__(
            self,
            "retry_backoff_seconds",
            _parse_float_bound(
                self.retry_backoff_seconds,
                field_name="llm.retry_backoff_seconds",
                minimum=0.0,
            ),
        )
        object.__setattr__(
            self,
            "max_requests",
            _parse_positive_int(self.max_requests, field_name="llm.max_requests"),
        )
        object.__setattr__(
            self,
            "max_total_tokens",
            _parse_positive_int(self.max_total_tokens, field_name="llm.max_total_tokens"),
        )
        object.__setattr__(
            self,
            "max_output_tokens",
            _parse_positive_int(self.max_output_tokens, field_name="llm.max_output_tokens"),
        )
        if self.context_window_limit is not None:
            if isinstance(self.context_window_limit, str) and not self.context_window_limit.strip():
                object.__setattr__(self, "context_window_limit", None)
            else:
                object.__setattr__(
                    self,
                    "context_window_limit",
                    _parse_positive_int(
                        self.context_window_limit,
                        field_name="llm.context_window_limit",
                    ),
                )
        object.__setattr__(
            self,
            "temperature",
            _parse_float_bound(
                self.temperature,
                field_name="llm.temperature",
                minimum=0.0,
                maximum=2.0,
            ),
        )
        normalized_transport = _require_non_empty_str(
            self.transport, field_name="llm.transport"
        ).lower()
        if normalized_transport not in ("auto", "sdk", "http"):
            raise ConfigurationError(
                f"Unsupported llm.transport: {self.transport!r}",
                code="CONFIG_INVALID_LLM_TRANSPORT",
                details={"field": "llm.transport"},
                hint="Choose one of: auto, sdk, http.",
            )
        object.__setattr__(self, "transport", normalized_transport)

        normalized_mode = _require_non_empty_str(
            self.structured_output_mode, field_name="llm.structured_output_mode"
        ).lower()
        if normalized_mode not in SUPPORTED_STRUCTURED_OUTPUT_MODES:
            raise ConfigurationError(
                f"Unsupported llm.structured_output_mode: {self.structured_output_mode!r}",
                code="CONFIG_INVALID_STRUCTURED_OUTPUT_MODE",
                details={"field": "llm.structured_output_mode"},
            )
        object.__setattr__(self, "structured_output_mode", normalized_mode)

        if self.cost_policy is not None:
            raw_cost = str(self.cost_policy).strip().lower()
            if not raw_cost:
                object.__setattr__(self, "cost_policy", None)
            elif raw_cost not in SUPPORTED_COST_POLICIES:
                raise ConfigurationError(
                    f"Unsupported llm.cost_policy: {self.cost_policy!r}",
                    code="CONFIG_INVALID_COST_POLICY",
                    details={"field": "llm.cost_policy"},
                )
            else:
                object.__setattr__(self, "cost_policy", raw_cost)

        object.__setattr__(
            self,
            "allow_paid_consent",
            _parse_bool(self.allow_paid_consent, field_name="llm.allow_paid_consent"),
        )
        object.__setattr__(
            self,
            "profiles_path",
            _coerce_path(self.profiles_path, field_name="llm.profiles_path"),
        )
        if self.state_path is not None:
            if isinstance(self.state_path, str) and not self.state_path.strip():
                object.__setattr__(self, "state_path", None)
            else:
                object.__setattr__(
                    self,
                    "state_path",
                    _coerce_path(self.state_path, field_name="llm.state_path"),
                )
        object.__setattr__(
            self,
            "fallback_enabled",
            _parse_bool(self.fallback_enabled, field_name="llm.fallback_enabled"),
        )
        parsed_fallbacks = _parse_str_tuple(
            self.fallback_profiles, field_name="llm.fallback_profiles"
        )
        object.__setattr__(
            self,
            "fallback_profiles",
            tuple(validate_profile_name(item) for item in parsed_fallbacks),
        )


@dataclass(frozen=True)
class ScoringWeightsConfig:
    """Configurable weighted scoring factors for candidate ranking (must sum to 1.0)."""

    novelty: float = 0.25
    feasibility: float = 0.20
    testability: float = 0.20
    practical_usefulness: float = 0.15
    repository_relevance: float = 0.10
    evaluation_difficulty: float = 0.10

    def __post_init__(self) -> None:
        total = 0.0
        for field_name in (
            "novelty",
            "feasibility",
            "testability",
            "practical_usefulness",
            "repository_relevance",
            "evaluation_difficulty",
        ):
            val = _parse_float_bound(
                getattr(self, field_name),
                field_name=f"discovery.weights.{field_name}",
                minimum=0.0,
                maximum=1.0,
            )
            object.__setattr__(self, field_name, val)
            total += val
        if abs(total - 1.0) > 1e-6:
            raise ConfigurationError(
                f"discovery.weights must sum to 1.0 (got {total:.4f}).",
                code="CONFIG_INVALID_WEIGHTS",
                details={"sum": total},
            )


@dataclass(frozen=True)
class DiscoveryConfig:
    """Configuration for Phase 3 Feature Discovery Engine."""

    profile_path: Path = Path("artifacts/analysis/repository_profile.json")
    allow_partial_profile: bool = False
    candidate_pool_size: int = 20
    selected_count: int = 5
    min_quality_score: float = 65.0
    min_novelty_confidence: float = 65.0
    max_regeneration_rounds: int = 2
    context_char_budget: int = 12_000
    max_source_excerpts_per_query: int = 6
    max_lines_per_excerpt: int = 60
    enable_llm_semantic_checks: bool = True
    upstream_snapshot_path: Path | None = None
    upstream_remote_url: str | None = None
    upstream_ref: str | None = None
    weights: ScoringWeightsConfig = field(default_factory=ScoringWeightsConfig)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "profile_path",
            _coerce_path(self.profile_path, field_name="discovery.profile_path"),
        )
        object.__setattr__(
            self,
            "allow_partial_profile",
            _parse_bool(self.allow_partial_profile, field_name="discovery.allow_partial_profile"),
        )
        object.__setattr__(
            self,
            "candidate_pool_size",
            _parse_positive_int(self.candidate_pool_size, field_name="discovery.candidate_pool_size"),
        )
        object.__setattr__(
            self,
            "selected_count",
            _parse_positive_int(self.selected_count, field_name="discovery.selected_count"),
        )
        object.__setattr__(
            self,
            "min_quality_score",
            _parse_float_bound(
                self.min_quality_score,
                field_name="discovery.min_quality_score",
                minimum=0.0,
                maximum=100.0,
            ),
        )
        object.__setattr__(
            self,
            "min_novelty_confidence",
            _parse_float_bound(
                self.min_novelty_confidence,
                field_name="discovery.min_novelty_confidence",
                minimum=0.0,
                maximum=100.0,
            ),
        )
        object.__setattr__(
            self,
            "max_regeneration_rounds",
            _parse_non_negative_int(
                self.max_regeneration_rounds,
                field_name="discovery.max_regeneration_rounds",
            ),
        )
        object.__setattr__(
            self,
            "context_char_budget",
            _parse_positive_int(self.context_char_budget, field_name="discovery.context_char_budget"),
        )
        object.__setattr__(
            self,
            "max_source_excerpts_per_query",
            _parse_positive_int(
                self.max_source_excerpts_per_query,
                field_name="discovery.max_source_excerpts_per_query",
            ),
        )
        object.__setattr__(
            self,
            "max_lines_per_excerpt",
            _parse_positive_int(
                self.max_lines_per_excerpt,
                field_name="discovery.max_lines_per_excerpt",
            ),
        )
        object.__setattr__(
            self,
            "enable_llm_semantic_checks",
            _parse_bool(
                self.enable_llm_semantic_checks,
                field_name="discovery.enable_llm_semantic_checks",
            ),
        )
        if self.upstream_snapshot_path is not None:
            if isinstance(self.upstream_snapshot_path, str) and not self.upstream_snapshot_path.strip():
                object.__setattr__(self, "upstream_snapshot_path", None)
            else:
                object.__setattr__(
                    self,
                    "upstream_snapshot_path",
                    _coerce_path(
                        self.upstream_snapshot_path,
                        field_name="discovery.upstream_snapshot_path",
                    ),
                )
        for opt_str in ("upstream_remote_url", "upstream_ref"):
            raw = getattr(self, opt_str)
            if raw is not None:
                cleaned = str(raw).strip()
                object.__setattr__(self, opt_str, cleaned or None)

        if isinstance(self.weights, Mapping):
            allowed_w = {
                "novelty",
                "feasibility",
                "testability",
                "practical_usefulness",
                "repository_relevance",
                "evaluation_difficulty",
            }
            unknown_w = set(self.weights.keys()) - allowed_w
            if unknown_w:
                raise ConfigurationError(
                    f"Unknown keys in section 'discovery.weights': {sorted(unknown_w)}",
                    code="CONFIG_UNKNOWN_KEYS",
                    details={"section": "discovery.weights", "unknown_keys": sorted(unknown_w)},
                )
            object.__setattr__(self, "weights", ScoringWeightsConfig(**dict(self.weights)))
        elif not isinstance(self.weights, ScoringWeightsConfig):
            raise ConfigurationError(
                "discovery.weights must be a ScoringWeightsConfig or mapping.",
                code="CONFIG_INVALID_SECTION",
            )


@dataclass(frozen=True)
class FactoryConfig:
    """Top-level typed configuration for Coding Task Factory."""

    repository: RepositoryConfig = field(default_factory=RepositoryConfig)
    environment: RuntimeEnvironmentConfig = field(default_factory=RuntimeEnvironmentConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    analyzer: AnalyzerConfig = field(default_factory=AnalyzerConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    artifacts_dir: Path = Path("artifacts")
    env_file: Path | None = None
    config_source: str = "defaults"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "artifacts_dir",
            _coerce_path(self.artifacts_dir, field_name="artifacts_dir"),
        )
        if self.env_file is not None:
            if isinstance(self.env_file, str) and not self.env_file.strip():
                object.__setattr__(self, "env_file", None)
            else:
                object.__setattr__(
                    self,
                    "env_file",
                    _coerce_path(self.env_file, field_name="env_file"),
                )

    def resolve_paths(self, base_dir: Path | None = None) -> FactoryConfig:
        """Resolve all relative paths consistently against `base_dir` (default: CWD)."""
        anchor = (base_dir or Path.cwd()).expanduser().resolve()

        def _resolve(p: Path) -> Path:
            expanded = p.expanduser()
            return expanded.resolve() if expanded.is_absolute() else (anchor / expanded).resolve()

        resolved_log_file = _resolve(self.logging.file) if self.logging.file else None
        resolved_upstream_snap = (
            _resolve(self.discovery.upstream_snapshot_path)
            if self.discovery.upstream_snapshot_path
            else None
        )
        return FactoryConfig(
            repository=RepositoryConfig(
                path=_resolve(self.repository.path),
                expected_base_commit=self.repository.expected_base_commit,
                expected_version=self.repository.expected_version,
                require_clean_worktree=self.repository.require_clean_worktree,
                test_runner=self.repository.test_runner,
                preserve_repo_pytest_config=self.repository.preserve_repo_pytest_config,
            ),
            environment=self.environment,
            workspace=WorkspaceConfig(
                root_dir=_resolve(self.workspace.root_dir),
                cleanup_on_exit=self.workspace.cleanup_on_exit,
                isolation_strategy=self.workspace.isolation_strategy,
            ),
            logging=LoggingConfig(
                level=self.logging.level,
                format=self.logging.format,
                file=resolved_log_file,
            ),
            analyzer=self.analyzer,
            llm=LLMConfig(
                provider=self.llm.provider,
                protocol=self.llm.protocol,
                model=self.llm.model,
                api_base_url=self.llm.api_base_url,
                api_key_env_var=self.llm.api_key_env_var,
                auth_mode=self.llm.auth_mode,
                custom_headers=self.llm.custom_headers,
                timeout_seconds=self.llm.timeout_seconds,
                max_retries=self.llm.max_retries,
                retry_backoff_seconds=self.llm.retry_backoff_seconds,
                max_requests=self.llm.max_requests,
                max_total_tokens=self.llm.max_total_tokens,
                max_output_tokens=self.llm.max_output_tokens,
                context_window_limit=self.llm.context_window_limit,
                temperature=self.llm.temperature,
                transport=self.llm.transport,
                structured_output_mode=self.llm.structured_output_mode,
                cost_policy=self.llm.cost_policy,
                allow_paid_consent=self.llm.allow_paid_consent,
                profile_name=self.llm.profile_name,
                profiles_path=_resolve(self.llm.profiles_path),
                state_path=_resolve(self.llm.state_path) if self.llm.state_path else None,
                fallback_enabled=self.llm.fallback_enabled,
                fallback_profiles=self.llm.fallback_profiles,
            ),
            discovery=DiscoveryConfig(
                profile_path=_resolve(self.discovery.profile_path),
                allow_partial_profile=self.discovery.allow_partial_profile,
                candidate_pool_size=self.discovery.candidate_pool_size,
                selected_count=self.discovery.selected_count,
                min_quality_score=self.discovery.min_quality_score,
                min_novelty_confidence=self.discovery.min_novelty_confidence,
                max_regeneration_rounds=self.discovery.max_regeneration_rounds,
                context_char_budget=self.discovery.context_char_budget,
                max_source_excerpts_per_query=self.discovery.max_source_excerpts_per_query,
                max_lines_per_excerpt=self.discovery.max_lines_per_excerpt,
                enable_llm_semantic_checks=self.discovery.enable_llm_semantic_checks,
                upstream_snapshot_path=resolved_upstream_snap,
                upstream_remote_url=self.discovery.upstream_remote_url,
                upstream_ref=self.discovery.upstream_ref,
                weights=self.discovery.weights,
            ),
            artifacts_dir=_resolve(self.artifacts_dir),
            env_file=_resolve(self.env_file) if self.env_file else None,
            config_source=self.config_source,
        )

    def to_dict(self, *, redact_secrets: bool = True) -> dict[str, Any]:
        """Serialize the config to a JSON-compatible dictionary."""
        raw = asdict(self)
        serializable = _normalize_for_json(raw)
        if redact_secrets:
            return redact_sensitive_data(serializable)
        return serializable

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, source: str = "dict") -> FactoryConfig:
        """Construct and validate `FactoryConfig` from a nested mapping."""
        if not isinstance(data, Mapping):
            raise ConfigurationError(
                "Configuration payload must be a mapping.",
                code="CONFIG_INVALID_STRUCTURE",
            )

        known_top_keys = {
            "repository",
            "environment",
            "workspace",
            "logging",
            "analyzer",
            "llm",
            "discovery",
            "artifacts_dir",
            "env_file",
            "config_source",
        }
        unknown = set(data.keys()) - known_top_keys
        if unknown:
            raise ConfigurationError(
                f"Unknown top-level configuration keys: {sorted(unknown)}",
                code="CONFIG_UNKNOWN_KEYS",
                details={"unknown_keys": sorted(unknown)},
            )

        repo_data = _expect_section(data, "repository", allowed_keys={
            "path",
            "expected_base_commit",
            "expected_version",
            "require_clean_worktree",
            "test_runner",
            "preserve_repo_pytest_config",
        })
        env_data = _expect_section(data, "environment", allowed_keys={
            "execution_backend",
            "wsl_distro",
            "harbor_executable",
            "harbor_min_version",
            "harbor_max_version_exclusive",
            "python_min_version",
            "target_linux_python_version",
            "required_system_tools",
            "command_timeout_seconds",
        })
        ws_data = _expect_section(data, "workspace", allowed_keys={
            "root_dir",
            "cleanup_on_exit",
            "isolation_strategy",
        })
        log_data = _expect_section(data, "logging", allowed_keys={
            "level",
            "format",
            "file",
        })
        analyzer_data = _expect_section(data, "analyzer", allowed_keys={
            "max_file_size_bytes",
            "exclude_globs",
            "max_doc_files",
            "max_doc_excerpts_per_file",
            "max_excerpt_chars",
            "max_code_examples_per_file",
            "use_isolated_workspace",
        })
        llm_data = _expect_section(data, "llm", allowed_keys={
            "provider",
            "protocol",
            "model",
            "api_base_url",
            "api_key_env_var",
            "auth_mode",
            "custom_headers",
            "timeout_seconds",
            "max_retries",
            "retry_backoff_seconds",
            "max_requests",
            "max_total_tokens",
            "max_output_tokens",
            "context_window_limit",
            "temperature",
            "transport",
            "structured_output_mode",
            "cost_policy",
            "allow_paid_consent",
            "profile_name",
            "profiles_path",
            "state_path",
            "fallback_enabled",
            "fallback_profiles",
        })
        discovery_data = _expect_section(data, "discovery", allowed_keys={
            "profile_path",
            "allow_partial_profile",
            "candidate_pool_size",
            "selected_count",
            "min_quality_score",
            "min_novelty_confidence",
            "max_regeneration_rounds",
            "context_char_budget",
            "max_source_excerpts_per_query",
            "max_lines_per_excerpt",
            "enable_llm_semantic_checks",
            "upstream_snapshot_path",
            "upstream_remote_url",
            "upstream_ref",
            "weights",
        })

        return cls(
            repository=RepositoryConfig(**repo_data),
            environment=RuntimeEnvironmentConfig(**env_data),
            workspace=WorkspaceConfig(**ws_data),
            logging=LoggingConfig(**log_data),
            analyzer=AnalyzerConfig(**analyzer_data),
            llm=LLMConfig(**llm_data),
            discovery=DiscoveryConfig(**discovery_data),
            artifacts_dir=data.get("artifacts_dir", Path("artifacts")),
            env_file=data.get("env_file"),
            config_source=str(data.get("config_source", source)),
        )

    @classmethod
    def from_toml(cls, path: Path) -> FactoryConfig:
        """Load and validate configuration from a TOML file."""
        if not path.exists():
            raise ConfigurationError(
                f"Configuration file not found: {path}",
                code="CONFIG_FILE_MISSING",
                details={"path": str(path)},
            )
        if not path.is_file():
            raise ConfigurationError(
                f"Configuration path is not a file: {path}",
                code="CONFIG_FILE_INVALID",
                details={"path": str(path)},
            )
        try:
            with path.open("rb") as fh:
                parsed = tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigurationError(
                f"Failed to parse TOML configuration {path}: {exc}",
                code="CONFIG_TOML_PARSE_ERROR",
                details={"path": str(path)},
            ) from exc

        return cls.from_dict(parsed, source=f"toml:{path}")


def _expect_section(
    data: Mapping[str, Any],
    key: str,
    *,
    allowed_keys: set[str] | None = None,
) -> dict[str, Any]:
    section = data.get(key, {})
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        raise ConfigurationError(
            f"Section '{key}' must be a mapping.",
            code="CONFIG_INVALID_SECTION",
            details={"section": key},
        )
    if allowed_keys is not None:
        unknown = set(section.keys()) - allowed_keys
        if unknown:
            raise ConfigurationError(
                f"Unknown keys in section '{key}': {sorted(unknown)}",
                code="CONFIG_UNKNOWN_KEYS",
                details={"section": key, "unknown_keys": sorted(unknown)},
            )
    return dict(section)


def _normalize_for_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _normalize_for_json(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_normalize_for_json(item) for item in value]
    if isinstance(value, list):
        return [_normalize_for_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _deep_merge(base: dict[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in patch.items():
        if isinstance(val, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _env_to_nested_dict(env_map: Mapping[str, str]) -> dict[str, Any]:
    nested: dict[str, Any] = {
        "repository": {},
        "environment": {},
        "workspace": {},
        "logging": {},
        "analyzer": {},
        "llm": {},
        "discovery": {},
    }

    mapping: dict[str, tuple[str | None, str]] = {
        "CTF_REPO_PATH": ("repository", "path"),
        "CTF_EXPECTED_BASE_COMMIT": ("repository", "expected_base_commit"),
        "CTF_EXPECTED_VERSION": ("repository", "expected_version"),
        "CTF_REQUIRE_CLEAN_WORKTREE": ("repository", "require_clean_worktree"),
        "CTF_PRESERVE_REPO_PYTEST_CONFIG": ("repository", "preserve_repo_pytest_config"),
        "CTF_EXECUTION_BACKEND": ("environment", "execution_backend"),
        "CTF_WSL_DISTRO": ("environment", "wsl_distro"),
        "CTF_HARBOR_BIN": ("environment", "harbor_executable"),
        "CTF_HARBOR_MIN_VERSION": ("environment", "harbor_min_version"),
        "CTF_HARBOR_MAX_VERSION_EXCLUSIVE": ("environment", "harbor_max_version_exclusive"),
        "CTF_PYTHON_MIN_VERSION": ("environment", "python_min_version"),
        "CTF_TARGET_LINUX_PYTHON_VERSION": ("environment", "target_linux_python_version"),
        "CTF_REQUIRED_SYSTEM_TOOLS": ("environment", "required_system_tools"),
        "CTF_COMMAND_TIMEOUT_SECONDS": ("environment", "command_timeout_seconds"),
        "CTF_WORKSPACE_ROOT": ("workspace", "root_dir"),
        "CTF_WORKSPACE_CLEANUP": ("workspace", "cleanup_on_exit"),
        "CTF_WORKSPACE_STRATEGY": ("workspace", "isolation_strategy"),
        "CTF_LOG_LEVEL": ("logging", "level"),
        "CTF_LOG_FORMAT": ("logging", "format"),
        "CTF_LOG_FILE": ("logging", "file"),
        "CTF_ANALYZER_MAX_FILE_SIZE_BYTES": ("analyzer", "max_file_size_bytes"),
        "CTF_ANALYZER_EXCLUDE_GLOBS": ("analyzer", "exclude_globs"),
        "CTF_ANALYZER_MAX_DOC_FILES": ("analyzer", "max_doc_files"),
        "CTF_ANALYZER_MAX_DOC_EXCERPTS_PER_FILE": ("analyzer", "max_doc_excerpts_per_file"),
        "CTF_ANALYZER_MAX_EXCERPT_CHARS": ("analyzer", "max_excerpt_chars"),
        "CTF_ANALYZER_MAX_CODE_EXAMPLES_PER_FILE": ("analyzer", "max_code_examples_per_file"),
        "CTF_ANALYZER_USE_ISOLATED_WORKSPACE": ("analyzer", "use_isolated_workspace"),
        "CTF_LLM_PROVIDER": ("llm", "provider"),
        "CTF_LLM_PROTOCOL": ("llm", "protocol"),
        "CTF_LLM_PROFILE": ("llm", "profile_name"),
        "CTF_LLM_PROFILES_PATH": ("llm", "profiles_path"),
        "CTF_LLM_STATE_PATH": ("llm", "state_path"),
        "CTF_LLM_MODEL": ("llm", "model"),
        "CTF_LLM_BASE_URL": ("llm", "api_base_url"),
        "OPENAI_BASE_URL": ("llm", "api_base_url"),
        "CTF_LLM_API_KEY_ENV_VAR": ("llm", "api_key_env_var"),
        "CTF_LLM_AUTH_MODE": ("llm", "auth_mode"),
        "CTF_LLM_TIMEOUT_SECONDS": ("llm", "timeout_seconds"),
        "CTF_LLM_MAX_RETRIES": ("llm", "max_retries"),
        "CTF_LLM_RETRY_BACKOFF_SECONDS": ("llm", "retry_backoff_seconds"),
        "CTF_LLM_MAX_REQUESTS": ("llm", "max_requests"),
        "CTF_LLM_MAX_TOTAL_TOKENS": ("llm", "max_total_tokens"),
        "CTF_LLM_MAX_OUTPUT_TOKENS": ("llm", "max_output_tokens"),
        "CTF_LLM_CONTEXT_WINDOW_LIMIT": ("llm", "context_window_limit"),
        "CTF_LLM_TEMPERATURE": ("llm", "temperature"),
        "CTF_LLM_TRANSPORT": ("llm", "transport"),
        "CTF_LLM_STRUCTURED_OUTPUT_MODE": ("llm", "structured_output_mode"),
        "CTF_LLM_COST_POLICY": ("llm", "cost_policy"),
        "CTF_LLM_ALLOW_PAID_CONSENT": ("llm", "allow_paid_consent"),
        "CTF_LLM_FALLBACK_ENABLED": ("llm", "fallback_enabled"),
        "CTF_LLM_FALLBACK_PROFILES": ("llm", "fallback_profiles"),
        "CTF_DISCOVERY_PROFILE_PATH": ("discovery", "profile_path"),
        "CTF_DISCOVERY_ALLOW_PARTIAL_PROFILE": ("discovery", "allow_partial_profile"),
        "CTF_DISCOVERY_CANDIDATE_POOL_SIZE": ("discovery", "candidate_pool_size"),
        "CTF_DISCOVERY_SELECTED_COUNT": ("discovery", "selected_count"),
        "CTF_DISCOVERY_MIN_QUALITY_SCORE": ("discovery", "min_quality_score"),
        "CTF_DISCOVERY_MIN_NOVELTY_CONFIDENCE": ("discovery", "min_novelty_confidence"),
        "CTF_DISCOVERY_MAX_REGENERATION_ROUNDS": ("discovery", "max_regeneration_rounds"),
        "CTF_DISCOVERY_CONTEXT_CHAR_BUDGET": ("discovery", "context_char_budget"),
        "CTF_DISCOVERY_MAX_SOURCE_EXCERPTS_PER_QUERY": (
            "discovery",
            "max_source_excerpts_per_query",
        ),
        "CTF_DISCOVERY_MAX_LINES_PER_EXCERPT": ("discovery", "max_lines_per_excerpt"),
        "CTF_DISCOVERY_ENABLE_LLM_SEMANTIC_CHECKS": ("discovery", "enable_llm_semantic_checks"),
        "CTF_DISCOVERY_UPSTREAM_SNAPSHOT_PATH": ("discovery", "upstream_snapshot_path"),
        "CTF_DISCOVERY_UPSTREAM_REMOTE_URL": ("discovery", "upstream_remote_url"),
        "CTF_DISCOVERY_UPSTREAM_REF": ("discovery", "upstream_ref"),
        "CTF_ARTIFACTS_DIR": (None, "artifacts_dir"),
    }

    for env_key, (section, target_key) in mapping.items():
        if env_key not in env_map:
            continue
        raw_val = env_map[env_key]
        if raw_val == "" and env_key in {
            "CTF_EXPECTED_VERSION",
            "CTF_LOG_FILE",
            "CTF_DISCOVERY_UPSTREAM_SNAPSHOT_PATH",
            "CTF_DISCOVERY_UPSTREAM_REMOTE_URL",
            "CTF_DISCOVERY_UPSTREAM_REF",
        }:
            parsed_val: Any = None
        elif raw_val == "":
            continue
        else:
            parsed_val = raw_val

        if section is None:
            nested[target_key] = parsed_val
        else:
            nested[section][target_key] = parsed_val

    return {k: v for k, v in nested.items() if v != {}}


def _profile_to_llm_dict(profile: LLMProfile) -> dict[str, Any]:
    return {
        "provider": profile.provider_id,
        "protocol": profile.protocol,
        "model": profile.model,
        "api_base_url": profile.base_url,
        "api_key_env_var": profile.api_key_env,
        "auth_mode": profile.auth_mode,
        "custom_headers": dict(profile.custom_headers),
        "timeout_seconds": profile.timeout_seconds,
        "max_retries": profile.max_retries,
        "retry_backoff_seconds": profile.retry_backoff_seconds,
        "max_requests": profile.max_requests,
        "max_total_tokens": profile.max_total_tokens,
        "max_output_tokens": profile.max_output_tokens,
        "context_window_limit": profile.context_window_limit,
        "temperature": profile.temperature,
        "structured_output_mode": profile.structured_output_mode,
        "cost_policy": profile.cost_policy,
        "profile_name": profile.name,
    }


def load_config(
    *,
    config_path: Path | None = None,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    base_dir: Path | None = None,
    resolve_paths: bool = True,
) -> FactoryConfig:
    """Load configuration with precedence: overrides > env > .env > TOML > active profile > defaults."""
    sources: list[str] = ["defaults"]
    data: dict[str, Any] = {}
    effective_base = base_dir

    raw_toml_llm: dict[str, Any] = {}
    if config_path is not None:
        toml_cfg = FactoryConfig.from_toml(config_path)
        data = _deep_merge(data, toml_cfg.to_dict(redact_secrets=False))
        with config_path.open("rb") as fh:
            raw_toml = tomllib.load(fh)
        if isinstance(raw_toml.get("llm"), Mapping):
            raw_toml_llm = dict(raw_toml["llm"])
        sources.append(f"toml:{config_path}")
        if effective_base is None:
            effective_base = config_path.resolve().parent

    resolved_env_file = env_file
    if resolved_env_file is None:
        candidate = Path.cwd() / ".env"
        if candidate.is_file():
            resolved_env_file = candidate

    dotenv_patch: dict[str, Any] = {}
    if resolved_env_file is not None:
        data["env_file"] = resolved_env_file
        dotenv_values = parse_env_file(resolved_env_file)
        dotenv_patch = _env_to_nested_dict(dotenv_values)
        if dotenv_patch:
            data = _deep_merge(data, dotenv_patch)
        sources.append(f"env_file:{resolved_env_file}")

    process_env = dict(os.environ if environ is None else environ)
    proc_env_patch = _env_to_nested_dict(process_env)
    if proc_env_patch:
        data = _deep_merge(data, proc_env_patch)
        if any(k.startswith("CTF_") for k in process_env):
            sources.append("env")

    if overrides:
        data = _deep_merge(data, overrides)
        sources.append("cli_overrides")

    llm_section = data.get("llm", {}) if isinstance(data.get("llm"), Mapping) else {}
    anchor = (effective_base or Path.cwd()).expanduser().resolve()
    raw_profiles_path = llm_section.get("profiles_path") or Path("config/llm_profiles.toml")
    profiles_path = _coerce_path(raw_profiles_path, field_name="llm.profiles_path")
    if not profiles_path.is_absolute():
        profiles_path = (anchor / profiles_path).resolve()

    raw_state_path = llm_section.get("state_path")
    if raw_state_path:
        state_path = _coerce_path(raw_state_path, field_name="llm.state_path")
        if not state_path.is_absolute():
            state_path = (anchor / state_path).resolve()
    else:
        state_path = default_state_path(profiles_path)

    registry = LLMProfileRegistry(profiles_path=profiles_path, state_path=state_path)
    state = registry.load_state()

    merged_llm: dict[str, Any] = {}
    applied_profiles: list[str] = []

    if state.active_profile:
        active_prof = registry.get_active_profile()
        if active_prof is not None:
            merged_llm = _profile_to_llm_dict(active_prof)
            merged_llm["fallback_enabled"] = state.fallback_enabled
            if state.fallback_profiles:
                merged_llm["fallback_profiles"] = list(state.fallback_profiles)
            applied_profiles.append(active_prof.name)
    elif state.fallback_enabled or state.fallback_profiles:
        merged_llm["fallback_enabled"] = state.fallback_enabled
        if state.fallback_profiles:
            merged_llm["fallback_profiles"] = list(state.fallback_profiles)

    def _merge_llm_layer(current: dict[str, Any], layer: Mapping[str, Any]) -> dict[str, Any]:
        if not layer:
            return current
        updated = dict(current)
        prof_name = layer.get("profile_name")
        if prof_name is not None and str(prof_name).strip():
            prof = registry.get_profile(str(prof_name))
            updated = _deep_merge(updated, _profile_to_llm_dict(prof))
            if prof.name not in applied_profiles:
                applied_profiles.append(prof.name)
        cleaned = {k: v for k, v in layer.items() if k != "profile_name"}
        if (
            "provider" in cleaned
            and str(cleaned["provider"]).lower() != str(updated.get("provider", "")).lower()
        ):
            if "protocol" not in cleaned:
                updated["protocol"] = None
            if "api_base_url" not in cleaned:
                updated["api_base_url"] = None
            if "api_key_env_var" not in cleaned:
                updated["api_key_env_var"] = None
            if "auth_mode" not in cleaned:
                updated["auth_mode"] = None
            if "cost_policy" not in cleaned:
                updated["cost_policy"] = None
            if not (prof_name is not None and str(prof_name).strip()):
                updated["profile_name"] = None
        return _deep_merge(updated, cleaned)

    merged_llm = _merge_llm_layer(merged_llm, raw_toml_llm)
    if isinstance(dotenv_patch.get("llm"), Mapping):
        merged_llm = _merge_llm_layer(merged_llm, dotenv_patch["llm"])
    if isinstance(proc_env_patch.get("llm"), Mapping):
        merged_llm = _merge_llm_layer(merged_llm, proc_env_patch["llm"])
    if isinstance((overrides or {}).get("llm"), Mapping):
        merged_llm = _merge_llm_layer(merged_llm, (overrides or {})["llm"])

    if merged_llm:
        data["llm"] = merged_llm
    if applied_profiles:
        sources.insert(1, f"llm_profile:{applied_profiles[-1]}")

    data["config_source"] = " -> ".join(sources)
    cfg = FactoryConfig.from_dict(data, source=data["config_source"])
    if resolve_paths:
        return cfg.resolve_paths(base_dir=effective_base)
    return cfg
