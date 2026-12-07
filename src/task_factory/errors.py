"""Structured error hierarchy for the Coding Task Factory."""

from __future__ import annotations

from typing import Any


class TaskFactoryError(Exception):
    """Base exception for all Coding Task Factory domain and runtime failures."""

    default_code = "TASK_FACTORY_ERROR"
    exit_code = 1

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.details: dict[str, Any] = dict(details) if details else {}
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        """Serialize the error into a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "error_type": type(self).__name__,
            "code": self.code,
            "message": self.message,
        }
        if self.details:
            payload["details"] = self.details
        if self.hint:
            payload["hint"] = self.hint
        return payload

    def __str__(self) -> str:
        base = f"[{self.code}] {self.message}"
        if self.hint:
            return f"{base} (Hint: {self.hint})"
        return base


class ConfigurationError(TaskFactoryError):
    """Raised when configuration files, env vars, or typed models are invalid."""

    default_code = "CONFIG_ERROR"
    exit_code = 2


class RepositoryVerificationError(TaskFactoryError):
    """Raised when the target repository fails baseline verification."""

    default_code = "REPO_VERIFICATION_ERROR"
    exit_code = 3


class EnvironmentVerificationError(TaskFactoryError):
    """Raised when required toolchain checks (Python, Git, Docker, Harbor) fail."""

    default_code = "ENV_VERIFICATION_ERROR"
    exit_code = 4


class CommandExecutionError(TaskFactoryError):
    """Raised when a local or WSL subprocess command fails or times out."""

    default_code = "COMMAND_EXECUTION_ERROR"
    exit_code = 5

    def __init__(
        self,
        message: str,
        *,
        command: tuple[str, ...] | list[str] = (),
        returncode: int | None = None,
        stdout: str = "",
        stderr: str = "",
        timed_out: bool = False,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        hint: str | None = None,
    ) -> None:
        merged_details: dict[str, Any] = {
            "command": list(command),
            "returncode": returncode,
            "timed_out": timed_out,
        }
        if stderr:
            merged_details["stderr_preview"] = stderr.strip()[:500]
        if details:
            merged_details.update(details)

        super().__init__(
            message,
            code=code or ("COMMAND_TIMEOUT" if timed_out else self.default_code),
            details=merged_details,
            hint=hint,
        )
        self.command = tuple(command)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out


class WorkspaceError(TaskFactoryError):
    """Raised when isolated temporary workspace creation or cleanup fails."""

    default_code = "WORKSPACE_ERROR"
    exit_code = 6


class AnalysisError(TaskFactoryError):
    """Raised when static repository analysis fails."""

    default_code = "ANALYSIS_ERROR"
    exit_code = 7


class LLMProviderError(TaskFactoryError):
    """Raised when an LLM provider request, budget, auth, or parsing step fails."""

    default_code = "LLM_PROVIDER_ERROR"
    exit_code = 8

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        category: str = "provider_error",
        status_code: int | None = None,
        retryable: bool = False,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        hint: str | None = None,
    ) -> None:
        merged: dict[str, Any] = {
            "provider": provider,
            "category": category,
            "retryable": retryable,
        }
        if status_code is not None:
            merged["status_code"] = status_code
        if details:
            merged.update(details)
        super().__init__(
            message,
            code=code or self.default_code,
            details=merged,
            hint=hint,
        )
        self.provider = provider
        self.category = category
        self.status_code = status_code
        self.retryable = retryable


class DiscoveryError(TaskFactoryError):
    """Raised when Phase 3 feature discovery validation or orchestration fails."""

    default_code = "DISCOVERY_ERROR"
    exit_code = 9
