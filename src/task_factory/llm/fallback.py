"""Explicit, shared-budget fallback wrapper with no silent paid-tier escalation."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from task_factory.errors import LLMProviderError
from task_factory.llm.base import LLMProvider, RawTransportResponse
from task_factory.llm.models import LLMBudgetTracker, LLMRequest, LLMResponse
from task_factory.llm.policy import enforce_cost_policy
from task_factory.llm.presets import CostPolicy, is_local_hostname
from task_factory.logging import get_logger, log_event

LOGGER = get_logger("task_factory.llm.fallback")

_FAILOVER_ELIGIBLE_CATEGORIES: frozenset[str] = frozenset(
    {
        "rate_limit",
        "timeout",
        "connection_error",
        "model_unavailable",
        "http_404",
        "http_408",
        "http_429",
        "http_500",
        "http_502",
        "http_503",
        "http_504",
    }
)


def is_failover_eligible(error: LLMProviderError) -> bool:
    """Return True only for availability or rate-limit failures eligible for explicit fallback."""
    if error.category in ("budget_exceeded", "cost_policy_blocked", "configuration_error"):
        return False
    if error.category in _FAILOVER_ELIGIBLE_CATEGORIES:
        return True
    if error.category.startswith("http_") and error.status_code is not None:
        return error.status_code in (404, 408, 429) or error.status_code >= 500
    if error.category == "provider_error" and error.status_code is not None:
        return error.status_code in (429,) or error.status_code >= 500
    return False


def _is_provider_local(provider: LLMProvider) -> bool:
    if getattr(provider, "protocol", None) == "mock" or provider.provider_id == "mock":
        return True
    base_url = getattr(provider, "api_base_url", None)
    if base_url:
        import urllib.parse

        return is_local_hostname(urllib.parse.urlsplit(str(base_url)).hostname)
    return provider.provider_id in ("ollama", "lmstudio")


class FallbackLLMProvider(LLMProvider):
    """Coordinates explicit failover across ordered providers sharing one budget tracker."""

    provider_name = "fallback"

    def __init__(
        self,
        providers: list[LLMProvider],
        *,
        budget: LLMBudgetTracker | None = None,
        enforced_policy: CostPolicy | None = None,
        allow_paid_consent: bool = False,
    ) -> None:
        if not providers:
            raise ValueError("FallbackLLMProvider requires at least one primary provider.")
        primary = providers[0]
        shared_budget = budget or primary.budget
        for item in providers:
            item.budget = shared_budget

        super().__init__(
            default_model=primary.default_model,
            timeout_seconds=primary.timeout_seconds,
            max_retries=primary.max_retries,
            retry_backoff_seconds=primary.retry_backoff_seconds,
            default_temperature=primary.default_temperature,
            default_max_output_tokens=primary.default_max_output_tokens,
            budget=shared_budget,
            provider_id=primary.provider_id,
            protocol=primary.protocol,
            profile_name=primary.profile_name,
            cost_policy=primary.cost_policy,
            structured_output_mode=primary.structured_output_mode,
        )
        self.providers = list(providers)
        self.enforced_policy: CostPolicy | None = (
            enforced_policy
            if enforced_policy is not None
            else (primary.cost_policy if primary.cost_policy in ("free-only", "local") else None)  # type: ignore[assignment]
        )
        self.allow_paid_consent = allow_paid_consent

    def _invoke_transport(
        self,
        request: LLMRequest,
        *,
        model: str,
        temperature: float,
    ) -> RawTransportResponse:
        raise AssertionError("FallbackLLMProvider overrides generate() directly.")

    def generate(self, request: LLMRequest) -> LLMResponse:
        tried: list[str] = []
        skipped: list[dict[str, str]] = []
        last_error: LLMProviderError | None = None

        for idx, candidate in enumerate(self.providers):
            label = (
                f"{candidate.profile_name or candidate.provider_id}:"
                f"{candidate.default_model}"
            )
            if idx > 0:
                if self.enforced_policy in ("free-only", "local"):
                    cand_policy: CostPolicy = (
                        candidate.cost_policy  # type: ignore[assignment]
                        if candidate.cost_policy in ("free-only", "local", "paid-allowed", "unknown")
                        else "unknown"
                    )
                    try:
                        enforce_cost_policy(
                            provider_id=candidate.provider_id,
                            model=candidate.default_model,
                            is_local_endpoint=_is_provider_local(candidate),
                            profile_cost_policy=cand_policy,
                            enforced_policy=self.enforced_policy,
                            allow_paid_consent=self.allow_paid_consent,
                            is_fallback=True,
                        )
                    except LLMProviderError as policy_exc:
                        skipped.append({"target": label, "reason": policy_exc.message})
                        log_event(
                            LOGGER,
                            30,
                            "llm.fallback.blocked_by_cost_policy",
                            "Skipped fallback target to prevent silent paid/non-local switch.",
                            target=label,
                            enforced_policy=self.enforced_policy,
                        )
                        continue

                # Ensure shared budget is still available before switching providers.
                self.budget.check_before_request(
                    provider=candidate.provider_id,
                    purpose=request.purpose,
                    estimated_input_tokens=request.estimated_input_tokens(),
                    reserved_output_tokens=(
                        request.max_output_tokens
                        if request.max_output_tokens is not None
                        else candidate.default_max_output_tokens
                    ),
                )

            tried.append(label)
            attempt_request = request if idx == 0 else replace(request, model=None)
            try:
                response = candidate.generate(attempt_request)
                return replace(
                    response,
                    fallback_used=(idx > 0),
                    fallback_chain_tried=tuple(tried),
                )
            except LLMProviderError as exc:
                last_error = exc
                if not is_failover_eligible(exc) or idx >= len(self.providers) - 1:
                    if skipped:
                        raise LLMProviderError(
                            exc.message
                            + f" (Fallback targets skipped by cost policy: {len(skipped)}.)",
                            provider=exc.provider,
                            category=exc.category,
                            status_code=exc.status_code,
                            retryable=False,
                            details={
                                **(exc.details or {}),
                                "fallback_chain_tried": tried,
                                "fallback_skipped": skipped,
                            },
                            hint=exc.hint,
                        ) from exc
                    raise
                log_event(
                    LOGGER,
                    30,
                    "llm.fallback.switching",
                    "Primary/previous provider hit eligible availability/rate-limit failure; failing over.",
                    failed_target=label,
                    category=exc.category,
                    status_code=exc.status_code,
                )

        if last_error is not None:
            raise LLMProviderError(
                last_error.message
                + (
                    f" All remaining fallback targets were blocked ({skipped[0]['reason']})."
                    if skipped
                    else ""
                ),
                provider=last_error.provider,
                category=last_error.category,
                status_code=last_error.status_code,
                retryable=False,
                details={
                    **(last_error.details or {}),
                    "fallback_chain_tried": tried,
                    "fallback_skipped": skipped,
                },
                hint=last_error.hint,
            ) from last_error

        raise LLMProviderError(
            "No eligible LLM providers succeeded.",
            provider=self.provider_id,
            category="provider_error",
            retryable=False,
        )
