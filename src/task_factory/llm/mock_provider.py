"""Deterministic scripted mock LLM provider for unit and pipeline testing."""

from __future__ import annotations

from collections.abc import Callable
import json
from typing import Any

from task_factory.errors import LLMProviderError
from task_factory.llm.base import LLMProvider, RawTransportResponse
from task_factory.llm.models import LLMBudgetTracker, LLMRequest, TokenUsage, estimate_token_count

MockStep = str | dict[str, Any] | list[Any] | Exception | Callable[[LLMRequest], Any]


class MockLLMProvider(LLMProvider):
    """Deterministic scripted LLM provider restricted strictly to testing scenarios."""

    provider_name = "mock"

    def __init__(
        self,
        *,
        responses_by_purpose: dict[str, list[MockStep] | MockStep] | None = None,
        fallback_handler: Callable[[LLMRequest], Any] | None = None,
        model: str = "mock-deterministic-v1",
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.0,
        default_max_output_tokens: int = 256,
        context_window_limit: int | None = None,
        budget: LLMBudgetTracker | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__(
            default_model=model,
            timeout_seconds=1,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
            default_temperature=0.0,
            default_max_output_tokens=default_max_output_tokens,
            context_window_limit=context_window_limit,
            budget=budget,
            sleep_fn=sleep_fn or (lambda _s: None),
        )
        self._queues: dict[str, list[MockStep]] = {}
        for key, value in (responses_by_purpose or {}).items():
            if isinstance(value, list) and not (
                value and all(isinstance(item, dict) for item in value) and key.endswith("_list")
            ):
                self._queues[key] = list(value)
            else:
                self._queues[key] = [value]
        self._fallback_handler = fallback_handler
        self.recorded_requests: list[LLMRequest] = []

    def _next_step(self, request: LLMRequest) -> MockStep:
        for lookup_key in (request.purpose, request.purpose.split(":")[0]):
            queue = self._queues.get(lookup_key)
            if queue:
                return queue.pop(0) if len(queue) > 1 else queue[0]
        if self._fallback_handler is not None:
            return self._fallback_handler(request)
        raise LLMProviderError(
            f"MockLLMProvider has no scripted response for purpose {request.purpose!r}.",
            provider=self.provider_name,
            category="mock_unconfigured",
            retryable=False,
        )

    def _invoke_transport(
        self,
        request: LLMRequest,
        *,
        model: str,
        temperature: float,
    ) -> RawTransportResponse:
        del temperature
        self.recorded_requests.append(request)
        outcome = self._next_step(request)
        if callable(outcome):
            outcome = outcome(request)
        if isinstance(outcome, Exception):
            raise outcome

        if isinstance(outcome, (dict, list)):
            content = json.dumps(outcome, indent=2)
        else:
            content = str(outcome)

        in_tokens = request.estimated_input_tokens()
        out_tokens = estimate_token_count(content)
        return RawTransportResponse(
            content=content,
            model=model,
            usage=TokenUsage.from_counts(
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                estimated=True,
            ),
            request_id=f"mock-{len(self.recorded_requests)}",
            finish_reason="stop",
            transport="mock",
        )
