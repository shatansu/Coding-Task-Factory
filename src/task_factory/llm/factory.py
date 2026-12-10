"""Factory helpers for resolving credentials, policies, fallback chains, and LLM providers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any
import urllib.parse

from task_factory.errors import LLMProviderError
from task_factory.llm.base import LLMProvider
from task_factory.llm.fallback import FallbackLLMProvider
from task_factory.llm.gemini_provider import DEFAULT_GEMINI_MODEL, GeminiProvider
from task_factory.llm.mock_provider import MockLLMProvider
from task_factory.llm.model_catalog import (
    DiscoveredModel,
    ModelCatalogResult,
    list_provider_models,
)
from task_factory.llm.models import LLMBudgetTracker
from task_factory.llm.openai_provider import DEFAULT_OPENAI_MODEL, OpenAIProvider
from task_factory.llm.policy import enforce_cost_policy
from task_factory.llm.presets import (
    AuthMode,
    get_provider_preset,
    is_local_hostname,
    resolve_protocol,
    validate_endpoint_url,
)
from task_factory.llm.profiles import LLMProfile, LLMProfileRegistry

if TYPE_CHECKING:
    from task_factory.config import LLMConfig


def llm_config_from_profile(
    profile: LLMProfile,
    *,
    profiles_path: Path | None = None,
    state_path: Path | None = None,
    allow_paid_consent: bool = False,
    fallback_enabled: bool = False,
    fallback_profiles: tuple[str, ...] = (),
) -> LLMConfig:
    """Convert an `LLMProfile` into a typed `LLMConfig`."""
    from task_factory.config import LLMConfig

    return LLMConfig(
        provider=profile.provider_id,
        protocol=profile.protocol,
        model=profile.model,
        api_base_url=profile.base_url,
        api_key_env_var=profile.api_key_env,
        auth_mode=profile.auth_mode,
        custom_headers=dict(profile.custom_headers),
        timeout_seconds=profile.timeout_seconds,
        max_retries=profile.max_retries,
        retry_backoff_seconds=profile.retry_backoff_seconds,
        max_requests=profile.max_requests,
        max_total_tokens=profile.max_total_tokens,
        max_output_tokens=profile.max_output_tokens,
        context_window_limit=profile.context_window_limit,
        temperature=profile.temperature,
        structured_output_mode=profile.structured_output_mode,
        cost_policy=profile.cost_policy,
        allow_paid_consent=allow_paid_consent,
        profile_name=profile.name,
        profiles_path=profiles_path or Path("config/llm_profiles.toml"),
        state_path=state_path,
        fallback_enabled=fallback_enabled,
        fallback_profiles=fallback_profiles,
    )


def resolve_candidate_env_vars(config: LLMConfig) -> tuple[str, ...]:
    """Return ordered environment variable names scoped strictly to this provider."""
    if config.resolved_auth_mode == "none" or config.resolved_protocol == "mock":
        return ()
    if config.api_key_env_var:
        return (config.api_key_env_var,)
    preset = get_provider_preset(config.provider)
    if preset is not None and preset.default_api_key_env_vars:
        return preset.default_api_key_env_vars
    return ()


def resolve_api_key(
    config: LLMConfig,
    *,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
) -> tuple[str | None, str | None]:
    """Resolve an API key value and the env variable name that supplied it without persisting secrets."""
    if config.resolved_auth_mode == "none" or config.resolved_protocol == "mock":
        return None, None

    source_env: Mapping[str, str] = env if env is not None else os.environ
    candidates = resolve_candidate_env_vars(config)

    for var_name in candidates:
        value = source_env.get(var_name, "").strip()
        if value:
            return value, var_name

    if env_file is not None and env_file.is_file():
        from task_factory.config import parse_env_file

        file_values = parse_env_file(env_file)
        for var_name in candidates:
            value = file_values.get(var_name, "").strip()
            if value:
                return value, var_name

    return None, candidates[0] if candidates else None


def resolve_effective_base_url(config: LLMConfig) -> str | None:
    """Resolve and validate the endpoint base URL from config or provider preset."""
    preset = get_provider_preset(config.provider)
    candidate = config.api_base_url
    if candidate is None and preset is not None:
        candidate = preset.default_base_url
    return validate_endpoint_url(
        candidate,
        allow_local_http=True,
        context=f"{config.provider} api_base_url",
    )


def resolve_effective_model(config: LLMConfig) -> str | None:
    """Return configured model or legacy provider default when using built-in direct providers."""
    if config.model:
        return config.model
    proto = config.resolved_protocol
    if proto == "mock":
        return "mock-deterministic-v1"
    if proto == "gemini":
        return DEFAULT_GEMINI_MODEL
    if config.provider == "openai":
        return DEFAULT_OPENAI_MODEL
    return None


def _is_local_config(config: LLMConfig, base_url: str | None) -> bool:
    if config.resolved_protocol == "mock":
        return True
    if base_url:
        return is_local_hostname(urllib.parse.urlsplit(base_url).hostname)
    preset = get_provider_preset(config.provider)
    return preset.is_local if preset is not None else False


def inspect_llm_configuration(
    config: LLMConfig,
    *,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
) -> dict[str, Any]:
    """Return a non-secret status summary of the configured LLM provider and credential presence."""
    candidates = resolve_candidate_env_vars(config)
    api_key, matched_var = resolve_api_key(config, env=env, env_file=env_file)
    auth_mode = config.resolved_auth_mode
    effective_base_url = resolve_effective_base_url(config)
    effective_model = resolve_effective_model(config)
    return {
        "provider": config.provider,
        "provider_id": config.provider,
        "protocol": config.resolved_protocol,
        "profile_name": config.profile_name,
        "model": effective_model,
        "transport": config.transport,
        "api_base_url": effective_base_url,
        "auth_mode": auth_mode,
        "cost_policy": config.resolved_cost_policy,
        "structured_output_mode": config.structured_output_mode,
        "is_local_endpoint": _is_local_config(config, effective_base_url),
        "credential_env_candidates": list(candidates),
        "credential_configured": True if auth_mode == "none" else bool(api_key),
        "credential_required": auth_mode != "none",
        "credential_source_env_var": matched_var if api_key else None,
        "fallback_enabled": config.fallback_enabled,
        "fallback_profiles": list(config.fallback_profiles),
        "max_requests": config.max_requests,
        "max_total_tokens": config.max_total_tokens,
        "max_output_tokens": config.max_output_tokens,
    }


def _resolve_catalog_entry_cached(
    *,
    provider_id: str,
    protocol: str,
    base_url: str | None,
    api_key: str | None,
    auth_mode: AuthMode,
    custom_headers: dict[str, str],
    timeout_seconds: int,
    model: str,
    urlopen_fn: Callable[..., Any] | None,
    catalog_cache: dict[tuple[str, str, str], ModelCatalogResult | None],
) -> DiscoveredModel | None:
    cache_key = (provider_id, protocol, base_url or "")
    if cache_key not in catalog_cache:
        try:
            catalog_cache[cache_key] = list_provider_models(
                provider_id=provider_id,
                protocol=protocol,
                base_url=base_url,
                api_key=api_key,
                auth_mode=auth_mode,
                custom_headers=custom_headers,
                timeout_seconds=min(20, timeout_seconds),
                urlopen_fn=urlopen_fn,
            )
        except LLMProviderError as exc:
            if exc.category in ("authentication_error", "redirect_blocked"):
                raise
            catalog_cache[cache_key] = None

    cached = catalog_cache.get(cache_key)
    if cached is None or not cached.models_endpoint_supported:
        return None
    return cached.find_model(model)


def create_single_llm_provider(
    config: LLMConfig,
    *,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
    budget: LLMBudgetTracker | None = None,
    allow_mock: bool = False,
    mock_responses: dict[str, Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
    enforce_policy: bool = True,
    catalog: ModelCatalogResult | None = None,
    catalog_entry: DiscoveredModel | None = None,
    catalog_cache: dict[tuple[str, str, str], ModelCatalogResult | None] | None = None,
) -> LLMProvider:
    """Instantiate a single concrete LLM provider enforcing isolated auth, catalog pricing, and bounds."""
    shared_budget = budget or LLMBudgetTracker(
        max_requests=config.max_requests,
        max_total_tokens=config.max_total_tokens,
    )
    protocol = resolve_protocol(config.provider, config.protocol)

    if protocol == "mock":
        if not allow_mock:
            raise LLMProviderError(
                "MockLLMProvider cannot be used unless explicitly permitted for testing.",
                provider=config.provider,
                category="configuration_error",
                retryable=False,
                hint="Configure an OpenAI-compatible or Gemini provider/profile with valid settings.",
            )
        return MockLLMProvider(
            responses_by_purpose=mock_responses,
            model=config.model or "mock-deterministic-v1",
            max_retries=config.max_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
            default_max_output_tokens=config.max_output_tokens,
            context_window_limit=config.context_window_limit,
            budget=shared_budget,
            sleep_fn=sleep_fn,
        )

    effective_base_url = resolve_effective_base_url(config)
    effective_model = resolve_effective_model(config)
    if not effective_model:
        raise LLMProviderError(
            f"Provider '{config.provider}' requires an explicit model identifier.",
            provider=config.provider,
            category="configuration_error",
            retryable=False,
            hint="Pass --model or configure a model in the active LLM profile.",
        )

    auth_mode = config.resolved_auth_mode
    api_key, _matched_var = resolve_api_key(config, env=env, env_file=env_file)
    candidates = resolve_candidate_env_vars(config)
    if auth_mode != "none" and not api_key:
        if candidates:
            expected = ", ".join(candidates)
            msg = f"Missing API key for LLM provider '{config.provider}'. Expected one of: {expected}."
            hint = (
                f"Set {candidates[0]} in your environment or .env file and retry. "
                "Credentials are isolated per provider and never shared across providers."
            )
        else:
            msg = (
                f"Provider '{config.provider}' has no configured provider-specific credential "
                "environment variable (--api-key-env / CTF_LLM_API_KEY_ENV_VAR)."
            )
            hint = (
                "Specify an explicit provider-specific environment variable via --api-key-env "
                "or CTF_LLM_API_KEY_ENV_VAR; generic keys are never reused automatically."
            )
        raise LLMProviderError(
            msg,
            provider=config.provider,
            category="authentication_error",
            retryable=False,
            details={"provider": config.provider, "checked_env_vars": list(candidates)},
            hint=hint,
        )

    is_local = _is_local_config(config, effective_base_url)
    cost_policy = config.resolved_cost_policy
    if enforce_policy:
        resolved_entry = catalog_entry or (catalog.find_model(effective_model) if catalog else None)
        if (
            resolved_entry is None
            and not is_local
            and cost_policy == "free-only"
            and not config.allow_paid_consent
        ):
            cache = catalog_cache if catalog_cache is not None else {}
            resolved_entry = _resolve_catalog_entry_cached(
                provider_id=config.provider,
                protocol=protocol,
                base_url=effective_base_url,
                api_key=api_key,
                auth_mode=auth_mode,
                custom_headers=config.custom_headers,
                timeout_seconds=config.timeout_seconds,
                model=effective_model,
                urlopen_fn=urlopen_fn,
                catalog_cache=cache,
            )
        enforce_cost_policy(
            provider_id=config.provider,
            model=effective_model,
            is_local_endpoint=is_local,
            profile_cost_policy=cost_policy,
            enforced_policy=cost_policy,
            allow_paid_consent=config.allow_paid_consent,
            catalog_entry=resolved_entry,
        )

    if protocol == "openai_compatible":
        return OpenAIProvider(
            api_key=api_key,
            model=effective_model,
            api_base_url=effective_base_url,
            timeout_seconds=config.timeout_seconds,
            max_retries=config.max_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
            default_temperature=config.temperature,
            default_max_output_tokens=config.max_output_tokens,
            context_window_limit=config.context_window_limit,
            transport=config.transport,
            budget=shared_budget,
            sleep_fn=sleep_fn,
            urlopen_fn=urlopen_fn,
            provider_id=config.provider,
            protocol="openai_compatible",
            profile_name=config.profile_name,
            cost_policy=cost_policy,
            auth_mode=auth_mode,
            custom_headers=config.custom_headers,
            structured_output_mode=config.structured_output_mode,
            allow_local_http=True,
        )

    if protocol == "gemini":
        assert api_key is not None
        return GeminiProvider(
            api_key=api_key,
            model=effective_model,
            api_base_url=effective_base_url,
            timeout_seconds=config.timeout_seconds,
            max_retries=config.max_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
            default_temperature=config.temperature,
            default_max_output_tokens=config.max_output_tokens,
            context_window_limit=config.context_window_limit,
            transport=config.transport,
            budget=shared_budget,
            sleep_fn=sleep_fn,
            urlopen_fn=urlopen_fn,
            provider_id=config.provider,
            protocol="gemini",
            profile_name=config.profile_name,
            cost_policy=cost_policy,
            custom_headers=config.custom_headers,
            structured_output_mode=config.structured_output_mode,
            allow_local_http=True,
        )

    raise LLMProviderError(
        f"Unsupported LLM protocol: {protocol!r}.",
        provider=config.provider,
        category="configuration_error",
        retryable=False,
    )


def _assert_distinct_provider_credentials(
    configs: list[LLMConfig],
    *,
    env: Mapping[str, str] | None,
    env_file: Path | None,
) -> None:
    """Reject distinct providers that resolve to the same API credential or env var."""
    seen_env_vars: dict[str, str] = {}
    seen_secrets: dict[str, str] = {}
    for cfg in configs:
        if cfg.resolved_auth_mode == "none" or cfg.resolved_protocol == "mock":
            continue
        api_key, matched_var = resolve_api_key(cfg, env=env, env_file=env_file)
        if matched_var:
            prev_pid = seen_env_vars.get(matched_var)
            if prev_pid is not None and prev_pid != cfg.provider:
                raise LLMProviderError(
                    (
                        f"Credential isolation violation: providers '{prev_pid}' and '{cfg.provider}' "
                        f"must not share environment variable '{matched_var}'."
                    ),
                    provider=cfg.provider,
                    category="configuration_error",
                    retryable=False,
                    hint="Assign distinct provider-specific API key environment variables to each provider profile.",
                )
            seen_env_vars[matched_var] = cfg.provider
        if api_key:
            prev_secret_pid = seen_secrets.get(api_key)
            if prev_secret_pid is not None and prev_secret_pid != cfg.provider:
                raise LLMProviderError(
                    (
                        f"Credential isolation violation: providers '{prev_secret_pid}' and '{cfg.provider}' "
                        "resolved identical API credentials."
                    ),
                    provider=cfg.provider,
                    category="configuration_error",
                    retryable=False,
                    hint="Use separate provider-specific credentials for distinct providers.",
                )
            seen_secrets[api_key] = cfg.provider


def create_llm_provider(
    config: LLMConfig,
    *,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
    budget: LLMBudgetTracker | None = None,
    allow_mock: bool = False,
    mock_responses: dict[str, Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
    catalog: ModelCatalogResult | None = None,
) -> LLMProvider:
    """Instantiate primary LLM provider plus optional explicit shared-budget fallback chain."""
    shared_budget = budget or LLMBudgetTracker(
        max_requests=config.max_requests,
        max_total_tokens=config.max_total_tokens,
    )
    catalog_cache: dict[tuple[str, str, str], ModelCatalogResult | None] = {}
    primary = create_single_llm_provider(
        config,
        env=env,
        env_file=env_file,
        budget=shared_budget,
        allow_mock=allow_mock,
        mock_responses=mock_responses,
        sleep_fn=sleep_fn,
        urlopen_fn=urlopen_fn,
        enforce_policy=True,
        catalog=catalog,
        catalog_cache=catalog_cache,
    )

    if (
        not config.fallback_enabled
        or not config.fallback_profiles
        or config.resolved_protocol == "mock"
    ):
        return primary

    registry = LLMProfileRegistry(
        profiles_path=config.profiles_path,
        state_path=config.state_path,
    )
    fallback_profiles = registry.resolve_fallback_profiles(
        primary_name=config.profile_name,
        override_profiles=config.fallback_profiles,
        allow_disabled=True,
    )
    if not fallback_profiles:
        return primary

    fb_configs: list[LLMConfig] = [
        llm_config_from_profile(
            fb_profile,
            profiles_path=config.profiles_path,
            state_path=config.state_path,
            allow_paid_consent=config.allow_paid_consent,
        )
        for fb_profile in fallback_profiles
    ]
    _assert_distinct_provider_credentials(
        [config, *fb_configs],
        env=env,
        env_file=env_file,
    )

    providers: list[LLMProvider] = [primary]
    for fb_cfg in fb_configs:
        fb_provider = create_single_llm_provider(
            fb_cfg,
            env=env,
            env_file=env_file,
            budget=shared_budget,
            allow_mock=allow_mock,
            sleep_fn=sleep_fn,
            urlopen_fn=urlopen_fn,
            enforce_policy=False,
            catalog_cache=catalog_cache,
        )
        providers.append(fb_provider)

    if len(providers) == 1:
        return primary

    def _verify_fallback_pricing(candidate: LLMProvider) -> DiscoveredModel | None:
        return _resolve_catalog_entry_cached(
            provider_id=candidate.provider_id,
            protocol=candidate.protocol or "openai_compatible",
            base_url=getattr(candidate, "api_base_url", None),
            api_key=getattr(candidate, "_api_key", None),
            auth_mode=getattr(candidate, "auth_mode", "bearer_env"),
            custom_headers=getattr(candidate, "custom_headers", {}),
            timeout_seconds=candidate.timeout_seconds,
            model=candidate.default_model,
            urlopen_fn=getattr(candidate, "_urlopen_fn", None) or urlopen_fn,
            catalog_cache=catalog_cache,
        )

    return FallbackLLMProvider(
        providers,
        budget=shared_budget,
        enforced_policy=config.resolved_cost_policy,
        allow_paid_consent=config.allow_paid_consent,
        pricing_verifier=_verify_fallback_pricing,
    )

