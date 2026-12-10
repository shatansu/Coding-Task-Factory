"""Factory helpers for resolving LLM credentials and instantiating providers safely."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import os
from pathlib import Path
from typing import Any

from task_factory.config import LLMConfig, parse_env_file
from task_factory.errors import LLMProviderError
from task_factory.llm.base import LLMProvider
from task_factory.llm.gemini_provider import DEFAULT_GEMINI_MODEL, GeminiProvider
from task_factory.llm.mock_provider import MockLLMProvider
from task_factory.llm.models import LLMBudgetTracker
from task_factory.llm.openai_provider import DEFAULT_OPENAI_MODEL, OpenAIProvider

_DEFAULT_KEY_ENV_VARS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY", "CTF_LLM_API_KEY"),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "CTF_LLM_API_KEY"),
}


def resolve_candidate_env_vars(config: LLMConfig) -> tuple[str, ...]:
    """Return ordered environment variable names checked for provider credentials."""
    if config.api_key_env_var:
        return (config.api_key_env_var,)
    return _DEFAULT_KEY_ENV_VARS.get(config.provider, ())


def resolve_api_key(
    config: LLMConfig,
    *,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
) -> tuple[str | None, str | None]:
    """Resolve an API key value and the env variable name that supplied it without persisting secrets."""
    source_env: Mapping[str, str] = env if env is not None else os.environ
    candidates = resolve_candidate_env_vars(config)

    for var_name in candidates:
        value = source_env.get(var_name, "").strip()
        if value:
            return value, var_name

    if env_file is not None and env_file.is_file():
        file_values = parse_env_file(env_file)
        for var_name in candidates:
            value = file_values.get(var_name, "").strip()
            if value:
                return value, var_name

    return None, candidates[0] if candidates else None


def inspect_llm_configuration(
    config: LLMConfig,
    *,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
) -> dict[str, Any]:
    """Return a non-secret status summary of the configured LLM provider and credential presence."""
    candidates = resolve_candidate_env_vars(config)
    api_key, matched_var = resolve_api_key(config, env=env, env_file=env_file)
    default_model = (
        config.model
        or (DEFAULT_OPENAI_MODEL if config.provider == "openai" else DEFAULT_GEMINI_MODEL)
    )
    return {
        "provider": config.provider,
        "model": default_model,
        "transport": config.transport,
        "api_base_url": config.api_base_url,
        "credential_env_candidates": list(candidates),
        "credential_configured": bool(api_key),
        "credential_source_env_var": matched_var if api_key else None,
        "max_requests": config.max_requests,
        "max_total_tokens": config.max_total_tokens,
        "max_output_tokens": config.max_output_tokens,
    }


def create_llm_provider(
    config: LLMConfig,
    *,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
    budget: LLMBudgetTracker | None = None,
    allow_mock: bool = False,
    mock_responses: dict[str, Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> LLMProvider:
    """Instantiate a concrete LLM provider from configuration without storing secrets."""
    shared_budget = budget or LLMBudgetTracker(
        max_requests=config.max_requests,
        max_total_tokens=config.max_total_tokens,
    )

    if config.provider == "mock":
        if not allow_mock:
            raise LLMProviderError(
                "MockLLMProvider cannot be used unless explicitly permitted for testing.",
                provider="mock",
                category="configuration_error",
                retryable=False,
                hint="Configure CTF_LLM_PROVIDER=openai or CTF_LLM_PROVIDER=gemini with real credentials.",
            )
        return MockLLMProvider(
            responses_by_purpose=mock_responses,
            model=config.model or "mock-deterministic-v1",
            max_retries=config.max_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
            default_max_output_tokens=config.max_output_tokens,
            budget=shared_budget,
            sleep_fn=sleep_fn,
        )

    api_key, _matched_var = resolve_api_key(config, env=env, env_file=env_file)
    candidates = resolve_candidate_env_vars(config)
    if not api_key:
        expected = ", ".join(candidates) if candidates else "provider API key env var"
        raise LLMProviderError(
            f"Missing API key for LLM provider '{config.provider}'. Expected one of: {expected}.",
            provider=config.provider,
            category="authentication_error",
            retryable=False,
            details={"provider": config.provider, "checked_env_vars": list(candidates)},
            hint=(
                f"Set {candidates[0]} in your environment or .env file and retry. "
                "The factory will never silently substitute a mock provider."
            ),
        )

    if config.provider == "openai":
        return OpenAIProvider(
            api_key=api_key,
            model=config.model or DEFAULT_OPENAI_MODEL,
            api_base_url=config.api_base_url,
            timeout_seconds=config.timeout_seconds,
            max_retries=config.max_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
            default_temperature=config.temperature,
            default_max_output_tokens=config.max_output_tokens,
            transport=config.transport,
            budget=shared_budget,
            sleep_fn=sleep_fn,
        )

    if config.provider == "gemini":
        return GeminiProvider(
            api_key=api_key,
            model=config.model or DEFAULT_GEMINI_MODEL,
            api_base_url=config.api_base_url,
            timeout_seconds=config.timeout_seconds,
            max_retries=config.max_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
            default_temperature=config.temperature,
            default_max_output_tokens=config.max_output_tokens,
            transport=config.transport,
            budget=shared_budget,
            sleep_fn=sleep_fn,
        )

    raise LLMProviderError(
        f"Unsupported LLM provider: {config.provider!r}.",
        provider=str(config.provider),
        category="configuration_error",
        retryable=False,
    )
