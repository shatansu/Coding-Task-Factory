"""Explicit, shared-budget fallback wrapper with no silent paid-tier escalation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import inspect
from typing import Any

from task_factory.errors import LLMProviderError
from task_factory.llm.base import LLMProvider, RawTransportResponse
from task_factory.llm.model_catalog import DiscoveredModel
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
    if error.category in (
        "budget_exceeded",
        "cost_policy_blocked",
        "configuration_error",
        "context_window_exceeded",
        "unsupported_parameter",
        "redirect_blocked",
        "authentication_error",
    ):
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
        pricing_verifier: Callable[[LLMProvider], DiscoveredModel | None] | None = None,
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
            context_window_limit=primary.context_window_limit,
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
        self._pricing_verifier = pricing_verifier

    def _invoke_transport(
        self,
        request: LLMRequest,
        *,
        model: str,
        temperature: float,
    ) -> RawTransportResponse:
        raise AssertionError("FallbackLLMProvider overrides generate() directly.")

    def _invoke_candidate_generate(
        self,
        candidate: LLMProvider,
        request: LLMRequest,
    ) -> LLMResponse:
        sig = inspect.signature(candidate.generate)
        if "_record_logical_request" in sig.parameters:
            return candidate.generate(request, _record_logical_request=False)
        return candidate.generate(request)

    def generate(
        self,
        request: LLMRequest,
        *,
        _record_logical_request: bool = True,
    ) -> LLMResponse:
        tried: list[str] = []
        skipped: list[dict[str, str]] = []
        last_error: LLMProviderError | None = None
        last_context_error: LLMProviderError | None = None

        try:
            for idx, candidate in enumerate(self.providers):
                label = (
                    f"{candidate.profile_name or candidate.provider_id}:"
                    f"{candidate.default_model}"
                )
                attempt_request = request if idx == 0 else replace(request, model=None)

                if idx > 0:
                    if self.enforced_policy in ("free-only", "local"):
                        cand_local = _is_provider_local(candidate)
                        cand_policy: CostPolicy = (
                            candidate.cost_policy  # type: ignore[assignment]
                            if candidate.cost_policy in ("free-only", "local", "paid-allowed", "unknown")
                            else "unknown"
                        )
                        catalog_entry: DiscoveredModel | None = None
                        # Avoid querying remote endpoints at all when static profile already forbids fallback.
                        needs_catalog_verification = (
                            self.enforced_policy == "free-only"
                            and not cand_local
                            and cand_policy != "paid-allowed"
                            and self._pricing_verifier is not None
                        )
                        if needs_catalog_verification:
                            assert self._pricing_verifier is not None
                            catalog_entry = self._pricing_verifier(candidate)
                        try:
                            enforce_cost_policy(
                                provider_id=candidate.provider_id,
                                model=candidate.default_model,
                                is_local_endpoint=cand_local,
                                profile_cost_policy=cand_policy,
                                enforced_policy=self.enforced_policy,
                                allow_paid_consent=self.allow_paid_consent,
                                catalog_entry=catalog_entry,
                                is_fallback=True,
                            )
                        except LLMProviderError as policy_exc:
                            skipped.append({"target": label, "reason": policy_exc.message})
                            log_event(
                                LOGGER,
                                30,
                                "llm.fallback.blocked_by_cost_policy",
                                "Skipped fallback target to prevent silent paid/unverified/non-local switch.",
                                target=label,
                                enforced_policy=self.enforced_policy,
                            )
                            continue

                    # Enforce candidate context window BEFORE budget checks or transport.
                    try:
                        candidate.check_context_window(attempt_request)
                    except LLMProviderError as ctx_exc:
                        last_context_error = ctx_exc
                        skipped.append({"target": label, "reason": ctx_exc.message})
                        log_event(
                            LOGGER,
                            40,
                            "llm.fallback.context_window_exceeded",
                            "Skipped fallback target because request exceeds its context_window_limit.",
                            target=label,
                            context_window_limit=candidate.context_window_limit,
                        )
                        continue

                    # Ensure shared budget is still available before switching providers.
                    self.budget.check_before_request(
                        provider=candidate.provider_id,
                        purpose=request.purpose,
                        estimated_input_tokens=attempt_request.estimated_input_tokens(),
                        reserved_output_tokens=(
                            attempt_request.max_output_tokens
                            if attempt_request.max_output_tokens is not None
                            else candidate.default_max_output_tokens
                        ),
                    )

                tried.append(label)
                try:
                    response = self._invoke_candidate_generate(candidate, attempt_request)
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
                                + f" (Fallback targets skipped: {len(skipped)}.)",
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

            if last_context_error is not None:
                raise LLMProviderError(
                    last_context_error.message,
                    provider=last_context_error.provider,
                    category="context_window_exceeded",
                    retryable=False,
                    details={
                        **(last_context_error.details or {}),
                        "fallback_chain_tried": tried,
                        "fallback_skipped": skipped,
                    },
                    hint=last_context_error.hint,
                ) from (last_error or last_context_error)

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
        finally:
            if _record_logical_request:
                self.budget.finish_logical_request(purpose=request.purpose)
