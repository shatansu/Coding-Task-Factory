"""Data models and budget tracking for provider-independent LLM calls."""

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
    """Token accounting metadata for a single LLM invocation or aggregate total."""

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

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("LLMRequest must contain at least one message.")
        if not self.purpose.strip():
            raise ValueError("LLMRequest purpose must be non-empty.")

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "usage": self.usage.to_dict(),
            "latency_ms": round(self.latency_ms, 2),
            "attempts": self.attempts,
            "request_id": self.request_id,
            "raw_finish_reason": self.raw_finish_reason,
            "transport": self.transport,
        }


@dataclass
class LLMBudgetTracker:
    """Tracks cumulative request and token usage against hard configured limits."""

    max_requests: int
    max_total_tokens: int
    requests_made: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    per_purpose_requests: dict[str, int] = field(default_factory=dict)
    per_purpose_tokens: dict[str, int] = field(default_factory=dict)

    @property
    def remaining_requests(self) -> int:
        return max(0, self.max_requests - self.requests_made)

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_total_tokens - self.total_tokens)

    def check_before_request(
        self,
        *,
        provider: str,
        purpose: str,
        estimated_input_tokens: int = 0,
    ) -> None:
        """Raise LLMProviderError if executing another request would exceed budgets."""
        if self.requests_made >= self.max_requests:
            raise LLMProviderError(
                f"LLM request budget exhausted ({self.requests_made}/{self.max_requests} requests used).",
                provider=provider,
                category="budget_exceeded",
                retryable=False,
                details={
                    "purpose": purpose,
                    "requests_made": self.requests_made,
                    "max_requests": self.max_requests,
                },
                hint="Increase CTF_LLM_MAX_REQUESTS / --max-requests or reduce candidate/regeneration scope.",
            )
        if self.total_tokens >= self.max_total_tokens:
            raise LLMProviderError(
                f"LLM token budget exhausted ({self.total_tokens}/{self.max_total_tokens} tokens used).",
                provider=provider,
                category="budget_exceeded",
                retryable=False,
                details={
                    "purpose": purpose,
                    "total_tokens": self.total_tokens,
                    "max_total_tokens": self.max_total_tokens,
                },
                hint="Increase CTF_LLM_MAX_TOKENS / --max-tokens or shrink context budget.",
            )
        if (
            estimated_input_tokens > 0
            and self.total_tokens + estimated_input_tokens > self.max_total_tokens
        ):
            raise LLMProviderError(
                (
                    f"Estimated input tokens ({estimated_input_tokens}) would exceed remaining "
                    f"LLM token budget ({self.remaining_tokens} remaining of {self.max_total_tokens})."
                ),
                provider=provider,
                category="budget_exceeded",
                retryable=False,
                details={
                    "purpose": purpose,
                    "estimated_input_tokens": estimated_input_tokens,
                    "total_tokens": self.total_tokens,
                    "max_total_tokens": self.max_total_tokens,
                },
                hint="Increase CTF_LLM_MAX_TOKENS / --max-tokens or lower context character budget.",
            )

    def record(self, *, purpose: str, usage: TokenUsage) -> None:
        """Record completed request consumption."""
        self.requests_made += 1
        self.total_input_tokens += usage.input_tokens
        self.total_output_tokens += usage.output_tokens
        self.total_tokens += usage.total_tokens
        self.per_purpose_requests[purpose] = self.per_purpose_requests.get(purpose, 0) + 1
        self.per_purpose_tokens[purpose] = (
            self.per_purpose_tokens.get(purpose, 0) + usage.total_tokens
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_requests": self.max_requests,
            "max_total_tokens": self.max_total_tokens,
            "requests_made": self.requests_made,
            "remaining_requests": self.remaining_requests,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "remaining_tokens": self.remaining_tokens,
            "per_purpose_requests": dict(self.per_purpose_requests),
            "per_purpose_tokens": dict(self.per_purpose_tokens),
        }
