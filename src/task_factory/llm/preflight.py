"""Lightweight LLM endpoint connectivity, model availability, and JSON preflight check."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import time
from typing import Any, Literal

from task_factory.errors import LLMProviderError
from task_factory.llm.base import LLMProvider
from task_factory.llm.model_catalog import (
    DiscoveredModel,
    ModelCatalogResult,
    list_provider_models,
)
from task_factory.llm.models import LLMBudgetTracker, LLMMessage, LLMRequest
from task_factory.llm.presets import AuthMode, CostPolicy, is_local_hostname
from task_factory.llm.policy import evaluate_cost_policy

PREFLIGHT_SUITABILITY_DISCLAIMER = (
    "Preflight checks verify endpoint reachability, authentication, and basic text/JSON format "
    "adherence only. Passing preflight does NOT prove coding benchmark task-generation suitability."
)


@dataclass(frozen=True)
class PreflightCheckResult:
    """Structured report returned by running LLM preflight checks."""

    ok: bool
    profile_name: str | None
    provider_id: str
    protocol: str
    model: str
    endpoint_url: str | None
    endpoint_accessible: bool
    authenticated: bool
    model_available: bool | Literal["unknown"]
    text_generation_ok: bool
    json_generation_ok: bool
    schema_validation_ok: bool
    prompt_json_fallback_used: bool
    adapted_parameters: tuple[str, ...]
    text_latency_ms: float | None
    json_latency_ms: float | None
    total_latency_ms: float
    token_usage: dict[str, Any]
    catalog_entry: dict[str, Any] | None
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    capability_disclaimer: str = PREFLIGHT_SUITABILITY_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "profile_name": self.profile_name,
            "provider_id": self.provider_id,
            "protocol": self.protocol,
            "model": self.model,
            "endpoint_url": self.endpoint_url,
            "endpoint_accessible": self.endpoint_accessible,
            "authenticated": self.authenticated,
            "model_available": self.model_available,
            "text_generation_ok": self.text_generation_ok,
            "json_generation_ok": self.json_generation_ok,
            "schema_validation_ok": self.schema_validation_ok,
            "prompt_json_fallback_used": self.prompt_json_fallback_used,
            "adapted_parameters": list(self.adapted_parameters),
            "text_latency_ms": (
                round(self.text_latency_ms, 2) if self.text_latency_ms is not None else None
            ),
            "json_latency_ms": (
                round(self.json_latency_ms, 2) if self.json_latency_ms is not None else None
            ),
            "total_latency_ms": round(self.total_latency_ms, 2),
            "token_usage": self.token_usage,
            "catalog_entry": self.catalog_entry,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "capability_disclaimer": self.capability_disclaimer,
        }


def run_llm_preflight(
    provider: LLMProvider,
    *,
    profile_name: str | None = None,
    api_key: str | None = None,
    auth_mode: AuthMode | None = None,
    custom_headers: dict[str, str] | None = None,
    cost_policy: CostPolicy = "unknown",
    allow_paid_consent: bool = False,
    check_catalog: bool = True,
    urlopen_fn: Callable[..., Any] | None = None,
) -> PreflightCheckResult:
    """Execute bounded preflight checks without silently accepting malformed JSON or paid escalations."""
    started = time.monotonic()
    provider_id = getattr(provider, "provider_id", provider.provider_name)
    protocol = getattr(provider, "protocol", None) or "unknown"
    model = provider.default_model
    endpoint_url = getattr(provider, "api_base_url", None)

    is_local = False
    if protocol == "mock" or provider_id == "mock":
        is_local = True
    elif endpoint_url:
        import urllib.parse

        is_local = is_local_hostname(urllib.parse.urlsplit(str(endpoint_url)).hostname)
    elif provider_id in ("ollama", "lmstudio"):
        is_local = True

    warnings: list[str] = []
    errors: list[str] = []
    catalog_entry: DiscoveredModel | None = None
    model_available: bool | Literal["unknown"] = "unknown"
    endpoint_accessible = protocol == "mock"
    authenticated = auth_mode == "none" or protocol == "mock" or bool(api_key)

    if check_catalog and protocol != "mock":
        try:
            catalog: ModelCatalogResult = list_provider_models(
                provider_id=provider_id,
                protocol=protocol,
                base_url=endpoint_url,
                api_key=api_key,
                auth_mode=auth_mode,
                custom_headers=custom_headers,
                timeout_seconds=min(20, provider.timeout_seconds),
                urlopen_fn=urlopen_fn,
            )
            endpoint_accessible = True
            authenticated = True
            if catalog.models_endpoint_supported:
                matched = catalog.find_model(model)
                if matched is not None:
                    catalog_entry = matched
                    model_available = True
                elif catalog.total_discovered > 0:
                    model_available = False
                    warnings.append(
                        f"Model '{model}' was not present in the {catalog.total_discovered} entries returned by /models."
                    )
            else:
                warnings.extend(catalog.warnings)
        except LLMProviderError as exc:
            if exc.category == "authentication_error":
                authenticated = False
                errors.append(exc.message)
                return PreflightCheckResult(
                    ok=False,
                    profile_name=profile_name or provider.profile_name,
                    provider_id=provider_id,
                    protocol=protocol,
                    model=model,
                    endpoint_url=endpoint_url,
                    endpoint_accessible=True,
                    authenticated=False,
                    model_available="unknown",
                    text_generation_ok=False,
                    json_generation_ok=False,
                    schema_validation_ok=False,
                    prompt_json_fallback_used=False,
                    adapted_parameters=(),
                    text_latency_ms=None,
                    json_latency_ms=None,
                    total_latency_ms=(time.monotonic() - started) * 1000.0,
                    token_usage=provider.budget.to_dict(),
                    catalog_entry=None,
                    warnings=tuple(warnings),
                    errors=tuple(errors),
                )
            warnings.append(f"Model catalog lookup could not verify availability: {exc.message}")

    policy_eval = evaluate_cost_policy(
        provider_id=provider_id,
        model=model,
        is_local_endpoint=is_local,
        profile_cost_policy=cost_policy,
        enforced_policy=cost_policy,
        allow_paid_consent=allow_paid_consent,
        catalog_entry=catalog_entry,
    )
    if not policy_eval.allowed:
        errors.append(policy_eval.reason)
        return PreflightCheckResult(
            ok=False,
            profile_name=profile_name or provider.profile_name,
            provider_id=provider_id,
            protocol=protocol,
            model=model,
            endpoint_url=endpoint_url,
            endpoint_accessible=endpoint_accessible,
            authenticated=authenticated,
            model_available=model_available,
            text_generation_ok=False,
            json_generation_ok=False,
            schema_validation_ok=False,
            prompt_json_fallback_used=False,
            adapted_parameters=(),
            text_latency_ms=None,
            json_latency_ms=None,
            total_latency_ms=(time.monotonic() - started) * 1000.0,
            token_usage=provider.budget.to_dict(),
            catalog_entry=catalog_entry.to_dict() if catalog_entry else None,
            warnings=tuple(warnings),
            errors=tuple(errors),
        )

    adapted: list[str] = []
    text_ok = False
    json_ok = False
    schema_ok = False
    text_latency_ms: float | None = None
    json_latency_ms: float | None = None

    # Test 1: Minimal text completion
    try:
        text_resp = provider.generate(
            LLMRequest(
                purpose="preflight:text",
                response_format="text",
                max_output_tokens=min(64, provider.default_max_output_tokens),
                messages=(
                    LLMMessage(
                        role="user",
                        content="Reply concisely with the single word READY.",
                    ),
                ),
            )
        )
        endpoint_accessible = True
        authenticated = True
        text_latency_ms = text_resp.latency_ms
        adapted.extend(text_resp.adapted_parameters)
        if text_resp.content.strip():
            text_ok = True
        else:
            errors.append("Text generation returned empty content.")
    except LLMProviderError as exc:
        if exc.category == "authentication_error":
            authenticated = False
        elif exc.category not in ("connection_error", "timeout"):
            endpoint_accessible = True
        errors.append(f"Text generation failed: {exc.message}")

    # Test 2: Strict structured JSON generation (with optional prompt-JSON parameter adaptation)
    if text_ok:
        try:
            json_resp = provider.generate(
                LLMRequest(
                    purpose="preflight:json",
                    response_format="json",
                    json_required_keys=("status", "ok"),
                    max_output_tokens=min(128, provider.default_max_output_tokens),
                    messages=(
                        LLMMessage(
                            role="system",
                            content="You return strict JSON matching the requested schema.",
                        ),
                        LLMMessage(
                            role="user",
                            content=(
                                'Return a JSON object with keys "status" (string "ok") and '
                                '"ok" (boolean true).'
                            ),
                        ),
                    ),
                )
            )
            json_latency_ms = json_resp.latency_ms
            adapted.extend(json_resp.adapted_parameters)
            if isinstance(json_resp.parsed_json, dict) and "status" in json_resp.parsed_json and "ok" in json_resp.parsed_json:
                json_ok = True
                schema_ok = True
            else:
                errors.append("JSON response did not satisfy required schema keys ('status', 'ok').")
        except LLMProviderError as exc:
            errors.append(f"JSON/schema generation failed: {exc.message}")

    unique_adapted = tuple(dict.fromkeys(adapted))
    prompt_json_used = "response_format->prompt_json" in unique_adapted
    if prompt_json_used:
        warnings.append(
            "Native response_format was omitted or unsupported; validated prompt-based JSON generation succeeded."
        )

    overall_ok = endpoint_accessible and authenticated and text_ok and json_ok and schema_ok and not errors
    return PreflightCheckResult(
        ok=overall_ok,
        profile_name=profile_name or provider.profile_name,
        provider_id=provider_id,
        protocol=protocol,
        model=model,
        endpoint_url=endpoint_url,
        endpoint_accessible=endpoint_accessible,
        authenticated=authenticated,
        model_available=model_available,
        text_generation_ok=text_ok,
        json_generation_ok=json_ok,
        schema_validation_ok=schema_ok,
        prompt_json_fallback_used=prompt_json_used,
        adapted_parameters=unique_adapted,
        text_latency_ms=text_latency_ms,
        json_latency_ms=json_latency_ms,
        total_latency_ms=(time.monotonic() - started) * 1000.0,
        token_usage=provider.budget.to_dict(),
        catalog_entry=catalog_entry.to_dict() if catalog_entry else None,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )
