"""Abstract provider interface, JSON extraction, retry control, and secret sanitization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
import inspect
import json
import re
import time
from typing import Any, Literal

from task_factory.errors import LLMProviderError
from task_factory.llm.models import (
    LLMBudgetTracker,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    TokenUsage,
    estimate_token_count,
)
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
class TransportParamOverrides:
    """Per-attempt parameter adaptations applied when a provider rejects optional parameters."""

    omit_temperature: bool = False
    token_limit_mode: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    send_response_format: bool = True


@dataclass(frozen=True)
class RawTransportResponse:
    """Low-level response returned by a concrete provider transport implementation."""

    content: str
    model: str
    usage: TokenUsage
    request_id: str | None = None
    finish_reason: str | None = None
    transport: str = "unknown"
    adapted_parameters: tuple[str, ...] = ()


def _inject_prompt_json_instruction(request: LLMRequest) -> LLMRequest:
    """Append explicit raw-JSON formatting guidance when native JSON mode is disabled."""
    keys_hint = (
        f" Include these top-level keys: {', '.join(request.json_required_keys)}."
        if request.json_required_keys
        else ""
    )
    instruction = (
        "\n\nOUTPUT FORMAT REQUIREMENT: Return ONLY a single valid JSON object or array "
        "with no markdown code fences or commentary." + keys_hint
    )
    msgs = list(request.messages)
    last = msgs[-1]
    if "OUTPUT FORMAT REQUIREMENT: Return ONLY a single valid JSON" not in last.content:
        msgs[-1] = LLMMessage(role=last.role, content=last.content + instruction)
    return replace(request, messages=tuple(msgs))


class LLMProvider(ABC):
    """Provider-independent interface enforcing strict reservations, retries, and validation."""

    provider_name: str = "base"

    def __init__(
        self,
        *,
        default_model: str,
        timeout_seconds: int = 60,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.5,
        default_temperature: float = 0.2,
        default_max_output_tokens: int = 2048,
        budget: LLMBudgetTracker | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        provider_id: str | None = None,
        protocol: str | None = None,
        profile_name: str | None = None,
        cost_policy: str | None = None,
        structured_output_mode: Literal["auto", "native_json", "prompt_json", "text"] = "auto",
        context_window_limit: int | None = None,
    ) -> None:
        self.default_model = default_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.default_temperature = default_temperature
        self.default_max_output_tokens = max(1, int(default_max_output_tokens))
        if context_window_limit is not None and int(context_window_limit) <= 0:
            raise ValueError("context_window_limit must be a positive integer when set.")
        self.context_window_limit: int | None = (
            int(context_window_limit) if context_window_limit is not None else None
        )
        self.budget = budget or LLMBudgetTracker(max_requests=24, max_total_tokens=250_000)
        self._sleep_fn = sleep_fn or time.sleep
        resolved_pid = (provider_id or self.provider_name).strip().lower()
        self.provider_id = resolved_pid
        self.provider_name = resolved_pid
        self.protocol = protocol or self._infer_default_protocol(resolved_pid)
        self.profile_name = profile_name
        self.cost_policy = cost_policy
        self.structured_output_mode = structured_output_mode

    @staticmethod
    def _infer_default_protocol(provider_id: str) -> str:
        if provider_id in ("gemini", "mock"):
            return provider_id
        return "openai_compatible"

    def _compute_retry_delay(self, attempt: int, error: LLMProviderError) -> float:
        retry_after = error.details.get("retry_after_seconds")
        if isinstance(retry_after, (int, float)) and retry_after > 0:
            return min(float(retry_after), 60.0)
        return self.retry_backoff_seconds * (2 ** max(0, attempt - 1))

    def _call_transport(
        self,
        request: LLMRequest,
        *,
        model: str,
        temperature: float,
        param_overrides: TransportParamOverrides,
    ) -> RawTransportResponse:
        sig = inspect.signature(self._invoke_transport)
        if "param_overrides" in sig.parameters:
            return self._invoke_transport(  # type: ignore[call-arg]
                request,
                model=model,
                temperature=temperature,
                param_overrides=param_overrides,
            )
        return self._invoke_transport(request, model=model, temperature=temperature)

    def check_context_window(
        self,
        request: LLMRequest,
        *,
        max_output_tokens: int | None = None,
    ) -> None:
        """Enforce configured context_window_limit BEFORE consuming budget or calling transport."""
        if self.context_window_limit is None:
            return
        out_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else (
                request.max_output_tokens
                if request.max_output_tokens is not None
                else self.default_max_output_tokens
            )
        )
        est_input = request.estimated_input_tokens()
        required = est_input + out_tokens
        if required > self.context_window_limit:
            raise LLMProviderError(
                (
                    f"Request estimated size ({required} tokens = {est_input} est. input + "
                    f"{out_tokens} max output) exceeds configured context_window_limit "
                    f"({self.context_window_limit}) for {self.provider_id}/{request.model or self.default_model}."
                ),
                provider=self.provider_id,
                category="context_window_exceeded",
                retryable=False,
                details={
                    "purpose": request.purpose,
                    "estimated_input_tokens": est_input,
                    "max_output_tokens": out_tokens,
                    "required_tokens": required,
                    "context_window_limit": self.context_window_limit,
                    "model": request.model or self.default_model,
                },
                hint="Reduce context budget, lower max_output_tokens, or choose a model with a larger context window.",
            )

    def _adapt_on_unsupported_param(
        self,
        *,
        error: LLMProviderError,
        request: LLMRequest,
        effective_mode: str,
        overrides: TransportParamOverrides,
        adapted: list[str],
    ) -> tuple[LLMRequest, TransportParamOverrides] | None:
        if not request.allow_param_adaptation:
            return None
        param = str(error.details.get("unsupported_parameter", "") or "")
        if param == "response_format":
            if effective_mode == "native_json" or not overrides.send_response_format:
                return None
            new_overrides = replace(overrides, send_response_format=False)
            adapted.append("response_format->prompt_json")
            new_request = (
                _inject_prompt_json_instruction(request)
                if request.response_format == "json"
                else request
            )
            return new_request, new_overrides
        if param == "temperature" and not overrides.omit_temperature:
            adapted.append("temperature->omitted")
            return request, replace(overrides, omit_temperature=True)
        if param == "max_tokens" and self.protocol != "gemini":
            if overrides.token_limit_mode == "max_tokens":
                adapted.append("max_tokens->max_completion_tokens")
                return request, replace(overrides, token_limit_mode="max_completion_tokens")
        # Never omit max_output_tokens limits; reject incompatible models instead.
        return None

    def generate(
        self,
        request: LLMRequest,
        *,
        _record_logical_request: bool = True,
    ) -> LLMResponse:
        """Execute a budgeted, context-checked, retry-controlled request preserving strict limits."""
        model = request.model or self.default_model
        temperature = (
            request.temperature if request.temperature is not None else self.default_temperature
        )
        effective_max_output = (
            request.max_output_tokens
            if request.max_output_tokens is not None
            else self.default_max_output_tokens
        )
        effective_request = (
            request
            if request.max_output_tokens is not None
            else replace(request, max_output_tokens=effective_max_output)
        )
        effective_mode = (
            effective_request.structured_output_mode
            if effective_request.structured_output_mode != "auto"
            else self.structured_output_mode
        )
        adapted: list[str] = []
        overrides = TransportParamOverrides()
        if effective_mode == "prompt_json" and effective_request.response_format == "json":
            overrides = replace(overrides, send_response_format=False)
            effective_request = _inject_prompt_json_instruction(effective_request)
            adapted.append("response_format->prompt_json")
        elif effective_mode == "text":
            overrides = replace(overrides, send_response_format=False)

        est_input = effective_request.estimated_input_tokens()

        max_attempts = max(1, self.max_retries + 1)
        started = time.monotonic()
        last_error: LLMProviderError | None = None
        cumulative_usage = TokenUsage()

        for attempt in range(1, max_attempts + 1):
            try:
                self.check_context_window(
                    effective_request,
                    max_output_tokens=effective_max_output,
                )
            except LLMProviderError:
                if _record_logical_request:
                    self.budget.finish_logical_request(purpose=effective_request.purpose)
                raise

            reserved_tokens = self.budget.reserve_attempt(
                provider=self.provider_id,
                purpose=effective_request.purpose,
                estimated_input_tokens=est_input,
                reserved_output_tokens=effective_max_output,
                is_retry=(attempt > 1),
                profile_name=self.profile_name,
                model=model,
            )
            reconciled = False
            try:
                raw = self._call_transport(
                    effective_request,
                    model=model,
                    temperature=temperature,
                    param_overrides=overrides,
                )
                est_output = estimate_token_count(raw.content) or effective_max_output
                attempt_usage = self.budget.reconcile_attempt(
                    purpose=effective_request.purpose,
                    reserved_tokens=reserved_tokens,
                    actual_usage=raw.usage,
                    fallback_input_tokens=est_input,
                    fallback_output_tokens=est_output,
                    failed=False,
                )
                reconciled = True

                cumulative_usage = TokenUsage.from_counts(
                    input_tokens=cumulative_usage.input_tokens + attempt_usage.input_tokens,
                    output_tokens=cumulative_usage.output_tokens + attempt_usage.output_tokens,
                    total_tokens=cumulative_usage.total_tokens + attempt_usage.total_tokens,
                    estimated=cumulative_usage.estimated or attempt_usage.estimated,
                )

                parsed_json: dict[str, Any] | list[Any] | None = None
                if effective_request.response_format == "json":
                    parsed_json = extract_json_payload(
                        raw.content,
                        required_keys=effective_request.json_required_keys,
                        provider=self.provider_id,
                        purpose=effective_request.purpose,
                    )

                if _record_logical_request:
                    self.budget.finish_logical_request(purpose=effective_request.purpose)
                latency_ms = (time.monotonic() - started) * 1000.0
                unique_adapted = tuple(dict.fromkeys([*adapted, *raw.adapted_parameters]))
                log_event(
                    LOGGER,
                    20,
                    "llm.request.succeeded",
                    "LLM request completed.",
                    provider=self.provider_id,
                    protocol=self.protocol,
                    profile=self.profile_name,
                    model=raw.model,
                    purpose=effective_request.purpose,
                    attempts=attempt,
                    latency_ms=round(latency_ms, 2),
                    total_tokens=cumulative_usage.total_tokens,
                    estimated_usage=cumulative_usage.estimated,
                    transport=raw.transport,
                    adapted_parameters=list(unique_adapted),
                )
                return LLMResponse(
                    content=raw.content,
                    parsed_json=parsed_json,
                    provider=self.provider_id,
                    provider_id=self.provider_id,
                    protocol=self.protocol,
                    profile_name=self.profile_name,
                    cost_policy=self.cost_policy,
                    model=raw.model,
                    usage=cumulative_usage,
                    latency_ms=latency_ms,
                    attempts=attempt,
                    request_id=raw.request_id,
                    raw_finish_reason=raw.finish_reason,
                    transport=raw.transport,
                    adapted_parameters=unique_adapted,
                )
            except LLMProviderError as exc:
                if not reconciled:
                    self.budget.reconcile_attempt(
                        purpose=effective_request.purpose,
                        reserved_tokens=reserved_tokens,
                        actual_usage=None,
                        fallback_input_tokens=est_input,
                        fallback_output_tokens=0,
                        failed=True,
                    )

                retry_exc = exc
                if exc.category == "unsupported_parameter":
                    adaptation = self._adapt_on_unsupported_param(
                        error=exc,
                        request=effective_request,
                        effective_mode=effective_mode,
                        overrides=overrides,
                        adapted=adapted,
                    )
                    if adaptation is not None:
                        effective_request, overrides = adaptation
                        est_input = effective_request.estimated_input_tokens()
                    else:
                        param = str(exc.details.get("unsupported_parameter", "") or "")
                        msg = exc.message
                        hint = exc.hint
                        if param in ("max_tokens", "max_completion_tokens"):
                            msg = (
                                f"{exc.message} Bounded output token limit enforcement cannot be removed; "
                                "rejecting incompatible model."
                            )
                            hint = "Choose a compatible model supporting max_tokens or max_completion_tokens."
                        retry_exc = LLMProviderError(
                            msg,
                            provider=exc.provider,
                            category=exc.category,
                            status_code=exc.status_code,
                            retryable=False,
                            details=exc.details,
                            hint=hint,
                        )

                last_error = retry_exc
                if not retry_exc.retryable or attempt >= max_attempts:
                    if _record_logical_request:
                        self.budget.finish_logical_request(purpose=effective_request.purpose)
                    log_event(
                        LOGGER,
                        40,
                        "llm.request.failed",
                        "LLM request failed.",
                        provider=self.provider_id,
                        protocol=self.protocol,
                        profile=self.profile_name,
                        model=model,
                        purpose=effective_request.purpose,
                        attempts=attempt,
                        category=retry_exc.category,
                        status_code=retry_exc.status_code,
                        retryable=retry_exc.retryable,
                    )
                    if retry_exc is not exc:
                        raise retry_exc from exc
                    raise

                # Enforce context window and remaining request/token budget BEFORE sleeping or retrying.
                try:
                    self.check_context_window(
                        effective_request,
                        max_output_tokens=effective_max_output,
                    )
                    self.budget.check_before_request(
                        provider=self.provider_id,
                        purpose=effective_request.purpose,
                        estimated_input_tokens=est_input,
                        reserved_output_tokens=effective_max_output,
                    )
                except LLMProviderError as guard_exc:
                    if _record_logical_request:
                        self.budget.finish_logical_request(purpose=effective_request.purpose)
                    event_name = (
                        "llm.request.context_window_exceeded_on_retry"
                        if guard_exc.category == "context_window_exceeded"
                        else "llm.request.budget_exhausted_on_retry"
                    )
                    log_event(
                        LOGGER,
                        40,
                        event_name,
                        "Aborting LLM retry before transport due to limit guard.",
                        provider=self.provider_id,
                        protocol=self.protocol,
                        profile=self.profile_name,
                        model=model,
                        purpose=effective_request.purpose,
                        attempts=attempt,
                        category=guard_exc.category,
                    )
                    raise guard_exc from retry_exc

                delay = (
                    0.0
                    if retry_exc.category == "unsupported_parameter"
                    else self._compute_retry_delay(attempt, retry_exc)
                )
                log_event(
                    LOGGER,
                    30,
                    "llm.request.retrying",
                    "Retrying transient LLM request failure.",
                    provider=self.provider_id,
                    protocol=self.protocol,
                    profile=self.profile_name,
                    model=model,
                    purpose=effective_request.purpose,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    category=retry_exc.category,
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
