"""Data models and strict request/token reservation tracking for LLM invocations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from task_factory.errors import LLMProviderError

MessageRole = Literal["system", "user", "assistant"]
ResponseFormat = Literal["json", "text"]


def estimate_token_count(text: str) -> int:
    """Return a conservative character-based token estimate (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class LLMMessage:
    """Single prompt message exchanged with an LLM provider."""

    role: MessageRole
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported LLM message role: {self.role!r}")

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class TokenUsage:
    """Token accounting metadata distinguishing measured provider counts from estimates."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 0 or self.total_tokens < 0:
            raise ValueError("Token counts must be non-negative.")

    @classmethod
    def from_counts(
        cls,
        *,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        total_tokens: int | None = None,
        estimated: bool = False,
    ) -> TokenUsage:
        inp = max(0, int(input_tokens or 0))
        out = max(0, int(output_tokens or 0))
        tot = max(0, int(total_tokens)) if total_tokens is not None else inp + out
        if tot == 0 and (inp > 0 or out > 0):
            tot = inp + out
        return cls(
            input_tokens=inp,
            output_tokens=out,
            total_tokens=tot,
            estimated=estimated,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "estimated": self.estimated,
            "accounting_source": "estimated" if self.estimated else "provider_measured",
        }


@dataclass(frozen=True)
class LLMRequest:
    """Structured LLM request payload independent of underlying provider SDK."""

    messages: tuple[LLMMessage, ...]
    purpose: str
    response_format: ResponseFormat = "json"
    model: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    json_required_keys: tuple[str, ...] = ()
    allow_param_adaptation: bool = True
    structured_output_mode: Literal["auto", "native_json", "prompt_json", "text"] = "auto"

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("LLMRequest must contain at least one message.")
        if not self.purpose.strip():
            raise ValueError("LLMRequest purpose must be non-empty.")
        if self.max_output_tokens is not None and self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer.")

    def estimated_input_tokens(self) -> int:
        return sum(estimate_token_count(msg.content) for msg in self.messages)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM response returned by all provider implementations."""

    content: str
    provider: str
    model: str
    usage: TokenUsage
    latency_ms: float
    attempts: int
    parsed_json: dict[str, Any] | list[Any] | None = None
    request_id: str | None = None
    raw_finish_reason: str | None = None
    transport: str = "unknown"
    provider_id: str | None = None
    protocol: str | None = None
    profile_name: str | None = None
    cost_policy: str | None = None
    adapted_parameters: tuple[str, ...] = ()
    fallback_used: bool = False
    fallback_chain_tried: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.provider_id is None:
            object.__setattr__(self, "provider_id", self.provider)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "provider_id": self.provider_id or self.provider,
            "protocol": self.protocol,
            "profile_name": self.profile_name,
            "cost_policy": self.cost_policy,
            "model": self.model,
            "usage": self.usage.to_dict(),
            "latency_ms": round(self.latency_ms, 2),
            "attempts": self.attempts,
            "request_id": self.request_id,
            "raw_finish_reason": self.raw_finish_reason,
            "transport": self.transport,
            "adapted_parameters": list(self.adapted_parameters),
            "fallback_used": self.fallback_used,
            "fallback_chain_tried": list(self.fallback_chain_tried),
        }


@dataclass
class LLMBudgetTracker:
    """Enforces strict transport-attempt and token-reservation budgets with reconciliation."""

    max_requests: int
    max_total_tokens: int
    transport_attempts_made: int = 0
    logical_requests_made: int = 0
    failed_transport_attempts: int = 0
    retries_attempted: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    measured_input_tokens: int = 0
    measured_output_tokens: int = 0
    measured_total_tokens: int = 0
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    estimated_total_tokens: int = 0
    reserved_tokens_in_flight: int = 0
    per_purpose_requests: dict[str, int] = field(default_factory=dict)
    per_purpose_transport_attempts: dict[str, int] = field(default_factory=dict)
    per_purpose_tokens: dict[str, int] = field(default_factory=dict)
    per_provider_attempts: dict[str, int] = field(default_factory=dict)
    per_profile_attempts: dict[str, int] = field(default_factory=dict)
    per_target_attempts: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def requests_made(self) -> int:
        """Return total transport attempts consuming the configured request ceiling."""
        return self.transport_attempts_made

    @property
    def remaining_requests(self) -> int:
        return max(0, self.max_requests - self.transport_attempts_made)

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_total_tokens - self.total_tokens - self.reserved_tokens_in_flight)

    def check_before_request(
        self,
        *,
        provider: str,
        purpose: str,
        estimated_input_tokens: int = 0,
        reserved_output_tokens: int = 0,
    ) -> None:
        """Raise LLMProviderError if budget cannot accommodate another attempt + reservation."""
        if self.transport_attempts_made >= self.max_requests:
            raise LLMProviderError(
                (
                    f"LLM transport request budget exhausted "
                    f"({self.transport_attempts_made}/{self.max_requests} transport attempts used)."
                ),
                provider=provider,
                category="budget_exceeded",
                retryable=False,
                details={
                    "purpose": purpose,
                    "transport_attempts_made": self.transport_attempts_made,
                    "logical_requests_made": self.logical_requests_made,
                    "max_requests": self.max_requests,
                },
                hint="Increase CTF_LLM_MAX_REQUESTS / --max-requests or reduce candidate/regeneration scope.",
            )

        consumed_plus_reserved = self.total_tokens + self.reserved_tokens_in_flight
        if consumed_plus_reserved >= self.max_total_tokens:
            raise LLMProviderError(
                f"LLM token budget exhausted ({consumed_plus_reserved}/{self.max_total_tokens} tokens committed).",
                provider=provider,
                category="budget_exceeded",
                retryable=False,
                details={
                    "purpose": purpose,
                    "total_tokens": self.total_tokens,
                    "reserved_tokens_in_flight": self.reserved_tokens_in_flight,
                    "max_total_tokens": self.max_total_tokens,
                },
                hint="Increase CTF_LLM_MAX_TOKENS / --max-tokens or shrink context budget.",
            )

        required_tokens = max(0, estimated_input_tokens) + max(0, reserved_output_tokens)
        if required_tokens > 0 and (consumed_plus_reserved + required_tokens) > self.max_total_tokens:
            raise LLMProviderError(
                (
                    f"Token reservation ({required_tokens} = {estimated_input_tokens} est. input + "
                    f"{reserved_output_tokens} max output) exceeds remaining budget "
                    f"({self.remaining_tokens} remaining of {self.max_total_tokens})."
                ),
                provider=provider,
                category="budget_exceeded",
                retryable=False,
                details={
                    "purpose": purpose,
                    "estimated_input_tokens": estimated_input_tokens,
                    "reserved_output_tokens": reserved_output_tokens,
                    "remaining_tokens": self.remaining_tokens,
                    "max_total_tokens": self.max_total_tokens,
                },
                hint="Increase CTF_LLM_MAX_TOKENS / --max-tokens or lower --max-output-tokens.",
            )

    def reserve_attempt(
        self,
        *,
        provider: str,
        purpose: str,
        estimated_input_tokens: int,
        reserved_output_tokens: int,
        is_retry: bool = False,
        profile_name: str | None = None,
        model: str | None = None,
    ) -> int:
        """Check limits, consume one transport-attempt slot, and reserve max worst-case tokens."""
        self.check_before_request(
            provider=provider,
            purpose=purpose,
            estimated_input_tokens=estimated_input_tokens,
            reserved_output_tokens=reserved_output_tokens,
        )
        reserved_amount = max(0, estimated_input_tokens) + max(0, reserved_output_tokens)
        self.transport_attempts_made += 1
        if is_retry:
            self.retries_attempted += 1
        self.per_purpose_transport_attempts[purpose] = (
            self.per_purpose_transport_attempts.get(purpose, 0) + 1
        )
        self.per_provider_attempts[provider] = self.per_provider_attempts.get(provider, 0) + 1
        if profile_name:
            self.per_profile_attempts[profile_name] = (
                self.per_profile_attempts.get(profile_name, 0) + 1
            )
        target_key = f"{provider}|{profile_name or ''}|{model or ''}"
        existing_target = self.per_target_attempts.get(target_key)
        if existing_target is None:
            self.per_target_attempts[target_key] = {
                "provider_id": provider,
                "profile_name": profile_name,
                "model": model,
                "attempts": 1,
            }
        else:
            existing_target["attempts"] = int(existing_target["attempts"]) + 1
        self.reserved_tokens_in_flight += reserved_amount
        return reserved_amount

    def reconcile_attempt(
        self,
        *,
        purpose: str,
        reserved_tokens: int,
        actual_usage: TokenUsage | None,
        fallback_input_tokens: int,
        fallback_output_tokens: int,
        failed: bool = False,
    ) -> TokenUsage:
        """Release pre-flight reservation and record measured or conservative estimated usage."""
        self.reserved_tokens_in_flight = max(0, self.reserved_tokens_in_flight - max(0, reserved_tokens))
        if failed:
            self.failed_transport_attempts += 1

        has_measured = (
            actual_usage is not None
            and not actual_usage.estimated
            and (actual_usage.total_tokens > 0 or actual_usage.input_tokens > 0 or actual_usage.output_tokens > 0)
        )
        has_any_usage = (
            actual_usage is not None
            and (actual_usage.total_tokens > 0 or actual_usage.input_tokens > 0 or actual_usage.output_tokens > 0)
        )

        if has_measured or (has_any_usage and actual_usage is not None):
            assert actual_usage is not None
            recorded = actual_usage
        elif failed:
            recorded = TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0, estimated=True)
        else:
            # Provider omitted usage counts: fall back to conservative estimated accounting.
            recorded = TokenUsage.from_counts(
                input_tokens=fallback_input_tokens,
                output_tokens=fallback_output_tokens,
                estimated=True,
            )

        self.total_input_tokens += recorded.input_tokens
        self.total_output_tokens += recorded.output_tokens
        self.total_tokens += recorded.total_tokens
        if recorded.estimated:
            self.estimated_input_tokens += recorded.input_tokens
            self.estimated_output_tokens += recorded.output_tokens
            self.estimated_total_tokens += recorded.total_tokens
        else:
            self.measured_input_tokens += recorded.input_tokens
            self.measured_output_tokens += recorded.output_tokens
            self.measured_total_tokens += recorded.total_tokens

        self.per_purpose_tokens[purpose] = (
            self.per_purpose_tokens.get(purpose, 0) + recorded.total_tokens
        )
        return recorded

    def finish_logical_request(self, *, purpose: str) -> None:
        """Increment logical request completion counter cleanly once per generate() invocation."""
        self.logical_requests_made += 1
        self.per_purpose_requests[purpose] = self.per_purpose_requests.get(purpose, 0) + 1

    def record(self, *, purpose: str, usage: TokenUsage) -> None:
        """Direct helper for manual accounting in unit tests."""
        self.transport_attempts_made += 1
        self.logical_requests_made += 1
        self.per_purpose_requests[purpose] = self.per_purpose_requests.get(purpose, 0) + 1
        self.per_purpose_transport_attempts[purpose] = (
            self.per_purpose_transport_attempts.get(purpose, 0) + 1
        )
        self.reconcile_attempt(
            purpose=purpose,
            reserved_tokens=0,
            actual_usage=usage,
            fallback_input_tokens=usage.input_tokens,
            fallback_output_tokens=usage.output_tokens,
            failed=False,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_requests": self.max_requests,
            "max_total_tokens": self.max_total_tokens,
            "transport_attempts_made": self.transport_attempts_made,
            "logical_requests_made": self.logical_requests_made,
            "failed_transport_attempts": self.failed_transport_attempts,
            "retries_attempted": self.retries_attempted,
            "requests_made": self.requests_made,
            "remaining_requests": self.remaining_requests,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "measured_tokens": {
                "input_tokens": self.measured_input_tokens,
                "output_tokens": self.measured_output_tokens,
                "total_tokens": self.measured_total_tokens,
            },
            "estimated_tokens": {
                "input_tokens": self.estimated_input_tokens,
                "output_tokens": self.estimated_output_tokens,
                "total_tokens": self.estimated_total_tokens,
            },
            "reserved_tokens_in_flight": self.reserved_tokens_in_flight,
            "remaining_tokens": self.remaining_tokens,
            "per_purpose_requests": dict(self.per_purpose_requests),
            "per_purpose_transport_attempts": dict(self.per_purpose_transport_attempts),
            "per_purpose_tokens": dict(self.per_purpose_tokens),
            "per_provider_attempts": dict(self.per_provider_attempts),
            "per_profile_attempts": dict(self.per_profile_attempts),
            "targets_invoked": list(self.per_target_attempts.values()),
        }
