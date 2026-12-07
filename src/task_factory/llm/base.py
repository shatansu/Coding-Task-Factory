"""Abstract provider interface, JSON extraction, retry control, and secret sanitization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import json
import re
import time
from typing import Any

from task_factory.errors import LLMProviderError
from task_factory.llm.models import LLMBudgetTracker, LLMRequest, LLMResponse, TokenUsage
from task_factory.logging import get_logger, log_event

LOGGER = get_logger("task_factory.llm")

_SECRET_TEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{12,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._-]{8,}"),
    re.compile(r"(?i)([?&](?:key|api_key|token|access_token)=)[^&\s]+"),
    re.compile(r"(?i)(x-goog-api-key:\s*)\S+"),
)


def sanitize_secret_text(text: str, *, secrets: Iterable[str] = ()) -> str:
    """Scrub API keys and bearer tokens from diagnostic messages and error strings."""
    cleaned = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "***REDACTED***")
    for pattern in _SECRET_TEXT_PATTERNS:
        if pattern.groups:
            cleaned = pattern.sub(r"\1***REDACTED***", cleaned)
        else:
            cleaned = pattern.sub("***REDACTED***", cleaned)
    return cleaned


def _strip_markdown_fences(text: str) -> str:
    stripped = text.strip()
    fence_match = re.match(
        r"^```(?:json)?\s*\n?(.*?)\n?```\s*$",
        stripped,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


def extract_json_payload(
    raw_text: str,
    *,
    required_keys: tuple[str, ...] = (),
    provider: str = "unknown",
    purpose: str = "",
) -> dict[str, Any] | list[Any]:
    """Parse and validate a strict JSON object or array from an LLM response."""
    if not raw_text or not raw_text.strip():
        raise LLMProviderError(
            "LLM returned an empty response when JSON was expected.",
            provider=provider,
            category="invalid_response",
            retryable=True,
            details={"purpose": purpose},
        )

    candidates = [raw_text.strip(), _strip_markdown_fences(raw_text)]
    parsed: Any = None
    last_error: Exception | None = None
    found = False

    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            found = True
            break
        except json.JSONDecodeError as exc:
            last_error = exc

    if not found:
        decoder = json.JSONDecoder()
        for source in candidates:
            for idx, ch in enumerate(source):
                if ch not in "{[":
                    continue
                try:
                    parsed, _ = decoder.raw_decode(source[idx:])
                    found = True
                    break
                except json.JSONDecodeError as exc:
                    last_error = exc
            if found:
                break

    if not found:
        snippet = sanitize_secret_text(raw_text.strip()[:240])
        raise LLMProviderError(
            f"LLM response could not be parsed as valid JSON: {last_error}",
            provider=provider,
            category="invalid_response",
            retryable=True,
            details={"purpose": purpose, "response_preview": snippet},
            hint="Ensure the model returns raw JSON matching the requested schema.",
        )

    if not isinstance(parsed, (dict, list)):
        raise LLMProviderError(
            f"Expected JSON object or array from LLM, got {type(parsed).__name__}.",
            provider=provider,
            category="invalid_response",
            retryable=True,
            details={"purpose": purpose},
        )

    if required_keys:
        if not isinstance(parsed, dict):
            raise LLMProviderError(
                "Expected a JSON object containing required keys, but received a JSON array.",
                provider=provider,
                category="invalid_response",
                retryable=True,
                details={"purpose": purpose, "required_keys": list(required_keys)},
            )
        missing = [key for key in required_keys if key not in parsed]
        if missing:
            raise LLMProviderError(
                f"LLM JSON response is missing required keys: {', '.join(missing)}.",
                provider=provider,
                category="invalid_response",
                retryable=True,
                details={
                    "purpose": purpose,
                    "missing_keys": missing,
                    "present_keys": sorted(str(k) for k in parsed.keys()),
                },
            )

    return parsed


@dataclass(frozen=True)
class RawTransportResponse:
    """Low-level response returned by a concrete provider transport implementation."""

    content: str
    model: str
    usage: TokenUsage
    request_id: str | None = None
    finish_reason: str | None = None
    transport: str = "unknown"


class LLMProvider(ABC):
    """Provider-independent interface enforcing budgets, retries, and response validation."""

    provider_name: str = "base"

    def __init__(
        self,
        *,
        default_model: str,
        timeout_seconds: int = 60,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.5,
        default_temperature: float = 0.2,
        budget: LLMBudgetTracker | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.default_model = default_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.default_temperature = default_temperature
        self.budget = budget or LLMBudgetTracker(max_requests=24, max_total_tokens=250_000)
        self._sleep_fn = sleep_fn or time.sleep

    def _compute_retry_delay(self, attempt: int, error: LLMProviderError) -> float:
        retry_after = error.details.get("retry_after_seconds")
        if isinstance(retry_after, (int, float)) and retry_after > 0:
            return min(float(retry_after), 60.0)
        return self.retry_backoff_seconds * (2 ** max(0, attempt - 1))

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a budgeted, retry-controlled request and validate JSON when required."""
        self.budget.check_before_request(
            provider=self.provider_name,
            purpose=request.purpose,
            estimated_input_tokens=request.estimated_input_tokens(),
        )
        model = request.model or self.default_model
        temperature = (
            request.temperature if request.temperature is not None else self.default_temperature
        )

        max_attempts = max(1, self.max_retries + 1)
        started = time.monotonic()
        last_error: LLMProviderError | None = None
        cumulative_usage = TokenUsage()

        for attempt in range(1, max_attempts + 1):
            try:
                raw = self._invoke_transport(request, model=model, temperature=temperature)
                cumulative_usage = TokenUsage.from_counts(
                    input_tokens=cumulative_usage.input_tokens + raw.usage.input_tokens,
                    output_tokens=cumulative_usage.output_tokens + raw.usage.output_tokens,
                    total_tokens=cumulative_usage.total_tokens + raw.usage.total_tokens,
                    estimated=raw.usage.estimated,
                )

                parsed_json: dict[str, Any] | list[Any] | None = None
                if request.response_format == "json":
                    parsed_json = extract_json_payload(
                        raw.content,
                        required_keys=request.json_required_keys,
                        provider=self.provider_name,
                        purpose=request.purpose,
                    )

                self.budget.record(purpose=request.purpose, usage=cumulative_usage)
                latency_ms = (time.monotonic() - started) * 1000.0
                log_event(
                    LOGGER,
                    20,
                    "llm.request.succeeded",
                    "LLM request completed.",
                    provider=self.provider_name,
                    model=raw.model,
                    purpose=request.purpose,
                    attempts=attempt,
                    latency_ms=round(latency_ms, 2),
                    total_tokens=cumulative_usage.total_tokens,
                    transport=raw.transport,
                )
                return LLMResponse(
                    content=raw.content,
                    parsed_json=parsed_json,
                    provider=self.provider_name,
                    model=raw.model,
                    usage=cumulative_usage,
                    latency_ms=latency_ms,
                    attempts=attempt,
                    request_id=raw.request_id,
                    raw_finish_reason=raw.finish_reason,
                    transport=raw.transport,
                )
            except LLMProviderError as exc:
                last_error = exc
                if not exc.retryable or attempt >= max_attempts:
                    if cumulative_usage.total_tokens > 0:
                        self.budget.record(purpose=request.purpose, usage=cumulative_usage)
                    log_event(
                        LOGGER,
                        40,
                        "llm.request.failed",
                        "LLM request failed.",
                        provider=self.provider_name,
                        model=model,
                        purpose=request.purpose,
                        attempts=attempt,
                        category=exc.category,
                        status_code=exc.status_code,
                        retryable=exc.retryable,
                    )
                    raise

                if (
                    self.budget.total_tokens + cumulative_usage.total_tokens
                    >= self.budget.max_total_tokens
                ):
                    self.budget.record(purpose=request.purpose, usage=cumulative_usage)
                    raise LLMProviderError(
                        "LLM token budget exhausted during retries.",
                        provider=self.provider_name,
                        category="budget_exceeded",
                        retryable=False,
                        details={
                            "purpose": request.purpose,
                            "total_tokens": self.budget.total_tokens,
                            "max_total_tokens": self.budget.max_total_tokens,
                        },
                    ) from exc

                delay = self._compute_retry_delay(attempt, exc)
                log_event(
                    LOGGER,
                    30,
                    "llm.request.retrying",
                    "Retrying transient LLM request failure.",
                    provider=self.provider_name,
                    model=model,
                    purpose=request.purpose,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    category=exc.category,
                    delay_seconds=round(delay, 2),
                )
                if delay > 0:
                    self._sleep_fn(delay)

        assert last_error is not None  # pragma: no cover - defensive fallback
        raise last_error

    @abstractmethod
    def _invoke_transport(
        self,
        request: LLMRequest,
        *,
        model: str,
        temperature: float,
    ) -> RawTransportResponse:
        """Send a single request via the provider's concrete SDK or HTTP transport."""
