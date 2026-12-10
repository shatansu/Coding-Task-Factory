"""Unit tests for provider-independent LLM layer, retries, budgets, and secret safety."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import sys
import types
import urllib.error

import pytest

from task_factory.config import FactoryConfig, LLMConfig, load_config
from task_factory.errors import ConfigurationError, LLMProviderError
from task_factory.llm import (
    GeminiProvider,
    LLMBudgetTracker,
    LLMMessage,
    LLMRequest,
    MockLLMProvider,
    OpenAIProvider,
    create_llm_provider,
    extract_json_payload,
    inspect_llm_configuration,
    sanitize_secret_text,
)


@dataclass
class _FakeHTTPResp:
    payload: dict
    headers: dict[str, str] | None = None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self) -> _FakeHTTPResp:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _sample_request(*, required_keys: tuple[str, ...] = ("ok",)) -> LLMRequest:
    return LLMRequest(
        messages=(
            LLMMessage(role="system", content="Respond with JSON."),
            LLMMessage(role="user", content="Analyze module alpha."),
        ),
        purpose="unit_test",
        response_format="json",
        json_required_keys=required_keys,
    )


def test_extract_json_payload_handles_fences_and_validates_required_keys() -> None:
    fenced = 'Sure! Here is the JSON:\n```json\n{"candidates": [{"title": "x"}]}\n```'
    parsed = extract_json_payload(fenced, required_keys=("candidates",), provider="openai")
    assert parsed == {"candidates": [{"title": "x"}]}

    with pytest.raises(LLMProviderError) as missing_key_err:
        extract_json_payload('{"wrong": []}', required_keys=("candidates",), provider="openai")
    assert missing_key_err.value.category == "invalid_response"
    assert missing_key_err.value.retryable is True

    with pytest.raises(LLMProviderError) as malformed_err:
        extract_json_payload("not json at all", provider="gemini")
    assert malformed_err.value.category == "invalid_response"


def test_mock_provider_retries_invalid_json_then_succeeds() -> None:
    sleeps: list[float] = []
    provider = MockLLMProvider(
        responses_by_purpose={
            "unit_test": [
                "not valid json",
                {"ok": True, "items": [1, 2]},
            ]
        },
        max_retries=2,
        retry_backoff_seconds=0.5,
        sleep_fn=sleeps.append,
    )
    resp = provider.generate(_sample_request())
    assert resp.attempts == 2
    assert resp.parsed_json == {"ok": True, "items": [1, 2]}
    assert sleeps == [0.5]
    assert provider.budget.logical_requests_made == 1
    assert provider.budget.transport_attempts_made == 2
    assert provider.budget.retries_attempted == 1
    assert provider.budget.total_tokens > 0


def test_retry_after_respected_and_auth_error_not_retried() -> None:
    sleeps: list[float] = []
    rate_err = LLMProviderError(
        "rate limited",
        provider="mock",
        category="rate_limit",
        status_code=429,
        retryable=True,
        details={"retry_after_seconds": 3.25},
    )
    provider = MockLLMProvider(
        responses_by_purpose={"unit_test": [rate_err, {"ok": True}]},
        max_retries=2,
        retry_backoff_seconds=1.0,
        sleep_fn=sleeps.append,
    )
    resp = provider.generate(_sample_request())
    assert resp.attempts == 2
    assert sleeps == [3.25]

    auth_sleeps: list[float] = []
    auth_provider = MockLLMProvider(
        responses_by_purpose={
            "unit_test": LLMProviderError(
                "bad key",
                provider="mock",
                category="authentication_error",
                status_code=401,
                retryable=False,
            )
        },
        max_retries=3,
        sleep_fn=auth_sleeps.append,
    )
    with pytest.raises(LLMProviderError) as exc_info:
        auth_provider.generate(_sample_request())
    assert exc_info.value.category == "authentication_error"
    assert auth_sleeps == []


def test_budget_tracker_enforces_max_requests_and_max_tokens() -> None:
    budget = LLMBudgetTracker(max_requests=2, max_total_tokens=10_000)
    provider = MockLLMProvider(
        responses_by_purpose={"unit_test": {"ok": True}},
        budget=budget,
    )
    provider.generate(_sample_request())
    provider.generate(_sample_request())
    assert budget.logical_requests_made == 2
    assert budget.transport_attempts_made == 2
    with pytest.raises(LLMProviderError) as req_exc:
        provider.generate(_sample_request())
    assert req_exc.value.category == "budget_exceeded"

    tiny_budget = LLMBudgetTracker(max_requests=10, max_total_tokens=260)
    tiny_provider = MockLLMProvider(
        responses_by_purpose={"unit_test": {"ok": True, "payload": "x" * 240}},
        default_max_output_tokens=200,
        budget=tiny_budget,
    )
    tiny_provider.generate(_sample_request())
    assert tiny_budget.reserved_tokens_in_flight == 0
    with pytest.raises(LLMProviderError) as tok_exc:
        tiny_provider.generate(_sample_request())
    assert tok_exc.value.category == "budget_exceeded"


def test_transport_attempt_budget_counts_retries_and_aborts_before_exhaustion() -> None:
    sleeps: list[float] = []
    budget = LLMBudgetTracker(max_requests=2, max_total_tokens=20_000)
    transient = LLMProviderError(
        "upstream 503",
        provider="mock",
        category="http_503",
        status_code=503,
        retryable=True,
    )
    provider = MockLLMProvider(
        responses_by_purpose={"unit_test": [transient, transient, {"ok": True}]},
        max_retries=3,
        retry_backoff_seconds=0.5,
        budget=budget,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(LLMProviderError) as err:
        provider.generate(_sample_request())
    assert err.value.category == "budget_exceeded"
    assert budget.transport_attempts_made == 2
    assert budget.failed_transport_attempts == 2
    assert budget.retries_attempted == 1
    assert budget.logical_requests_made == 1
    assert budget.reserved_tokens_in_flight == 0


def test_output_token_reservation_reconciliation_and_retry_exhaustion() -> None:
    # 1. Provider omits usageMetadata -> conservative fallback estimate recorded, reservation released.
    budget = LLMBudgetTracker(max_requests=5, max_total_tokens=200)

    def no_usage_http(req, timeout=0):  # noqa: ANN001
        del req, timeout
        return _FakeHTTPResp(
            payload={
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            }
        )

    provider = OpenAIProvider(
        api_key="sk-test-12345678",
        transport="http",
        default_max_output_tokens=120,
        budget=budget,
        urlopen_fn=no_usage_http,
    )
    resp = provider.generate(_sample_request())
    assert resp.usage.estimated is True
    assert budget.reserved_tokens_in_flight == 0
    assert budget.estimated_total_tokens > 0
    assert budget.measured_total_tokens == 0

    # 2. Request with output reservation exceeding remaining budget is blocked BEFORE transport.
    blocked_req = LLMRequest(
        messages=(LLMMessage(role="user", content="Ping"),),
        purpose="unit_test",
        max_output_tokens=195,
    )
    with pytest.raises(LLMProviderError) as res_err:
        provider.generate(blocked_req)
    assert res_err.value.category == "budget_exceeded"

    # 3. Retry exhaustion preserves underlying failure category and cleans in-flight reservation.
    retry_budget = LLMBudgetTracker(max_requests=10, max_total_tokens=20_000)
    down = LLMProviderError("bad gateway", provider="mock", category="http_502", status_code=502, retryable=True)
    retry_provider = MockLLMProvider(
        responses_by_purpose={"unit_test": [down, down, down]},
        max_retries=2,
        budget=retry_budget,
    )
    with pytest.raises(LLMProviderError) as ex_err:
        retry_provider.generate(_sample_request())
    assert ex_err.value.category == "http_502"
    assert retry_budget.transport_attempts_made == 3
    assert retry_budget.failed_transport_attempts == 3
    assert retry_budget.retries_attempted == 2
    assert retry_budget.reserved_tokens_in_flight == 0


def test_openai_http_transport_and_secret_redaction() -> None:
    captured_urls: list[str] = []
    captured_headers: list[dict[str, str]] = []
    secret = "sk-test-secret-value-987654321"

    def fake_urlopen(req, timeout=0):  # noqa: ANN001
        del timeout
        captured_urls.append(req.full_url)
        captured_headers.append({k.lower(): v for k, v in req.header_items()})
        return _FakeHTTPResp(
            payload={
                "id": "chatcmpl-123",
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
            },
            headers={"x-request-id": "req-abc"},
        )

    provider = OpenAIProvider(
        api_key=secret,
        api_base_url="https://gateway.example.local/v1",
        transport="http",
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _s: None,
    )
    assert secret not in repr(provider)
    resp = provider.generate(_sample_request())
    assert resp.transport == "http"
    assert resp.usage.total_tokens == 16
    assert captured_urls == ["https://gateway.example.local/v1/chat/completions"]
    assert captured_headers[0]["authorization"] == f"Bearer {secret}"

    def failing_urlopen(req, timeout=0):  # noqa: ANN001
        del req, timeout
        raise urllib.error.HTTPError(
            url="https://api.openai.com/v1/chat/completions",
            code=401,
            msg="Unauthorized",
            hdrs={},
            fp=io.BytesIO(f"Invalid key {secret}".encode("utf-8")),
        )

    bad_provider = OpenAIProvider(api_key=secret, transport="http", urlopen_fn=failing_urlopen)
    with pytest.raises(LLMProviderError) as err_info:
        bad_provider.generate(_sample_request())
    assert err_info.value.category == "authentication_error"
    assert secret not in str(err_info.value)


def test_openai_sdk_transport_with_fake_module(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    class _FakeRateLimitError(Exception):
        def __init__(self) -> None:
            super().__init__("rate limit hit")
            self.status_code = 429
            self.response = types.SimpleNamespace(headers={"Retry-After": "1.2"})

    class _FakeCompletions:
        def create(self, **kwargs):  # noqa: ANN003
            calls.append(kwargs)
            if len(calls) == 1:
                raise _FakeRateLimitError()
            return types.SimpleNamespace(
                id="cmpl-sdk-1",
                model="gpt-4o-mini",
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content='{"ok": true}'),
                        finish_reason="stop",
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=9, completion_tokens=4, total_tokens=13),
            )

    class _FakeOpenAIClient:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            assert kwargs["max_retries"] == 0
            self.chat = types.SimpleNamespace(completions=_FakeCompletions())

    fake_openai = types.SimpleNamespace(
        OpenAI=_FakeOpenAIClient,
        AuthenticationError=type("AuthenticationError", (Exception,), {}),
        PermissionDeniedError=type("PermissionDeniedError", (Exception,), {}),
        RateLimitError=_FakeRateLimitError,
        APITimeoutError=type("APITimeoutError", (Exception,), {}),
        APIConnectionError=type("APIConnectionError", (Exception,), {}),
        APIStatusError=type("APIStatusError", (Exception,), {}),
    )
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    sleeps: list[float] = []
    provider = OpenAIProvider(
        api_key="sk-sdk-fake-key",
        transport="sdk",
        max_retries=1,
        sleep_fn=sleeps.append,
    )
    resp = provider.generate(_sample_request())
    assert resp.transport == "sdk"
    assert resp.attempts == 2
    assert sleeps == [1.2]
    assert calls[0]["response_format"] == {"type": "json_object"}


def test_gemini_http_transport_uses_header_auth_and_redacts_secrets() -> None:
    secret = "AIzaSySecretUnitTestingKey123456"
    seen_urls: list[str] = []
    seen_headers: list[dict[str, str]] = []
    attempt = 0

    def fake_urlopen(req, timeout=0):  # noqa: ANN001
        nonlocal attempt
        del timeout
        attempt += 1
        seen_urls.append(req.full_url)
        seen_headers.append({k.lower(): v for k, v in req.header_items()})
        if attempt == 1:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=429,
                msg="Too Many Requests",
                hdrs={"Retry-After": "0.2"},
                fp=io.BytesIO(b"quota exceeded"),
            )
        return _FakeHTTPResp(
            payload={
                "modelVersion": "gemini-2.5-flash",
                "candidates": [
                    {
                        "content": {"parts": [{"text": '{"ok": true}'}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 14,
                    "candidatesTokenCount": 6,
                    "totalTokenCount": 20,
                },
            }
        )

    sleeps: list[float] = []
    provider = GeminiProvider(
        api_key=secret,
        transport="http",
        max_retries=2,
        urlopen_fn=fake_urlopen,
        sleep_fn=sleeps.append,
    )
    assert secret not in repr(provider)
    resp = provider.generate(_sample_request())
    assert resp.transport == "http"
    assert resp.usage.total_tokens == 20
    assert sleeps == [0.2]
    assert "?key=" not in seen_urls[0]
    assert seen_headers[0]["x-goog-api-key"] == secret
    assert sanitize_secret_text(f"https://example.test/?key={secret}&x=1").endswith("***REDACTED***&x=1")


def test_factory_never_falls_back_to_mock_when_credentials_missing(tmp_path) -> None:
    with pytest.raises(LLMProviderError) as openai_err:
        create_llm_provider(LLMConfig(provider="openai"), env={})
    assert openai_err.value.category == "authentication_error"

    with pytest.raises(LLMProviderError) as gemini_err:
        create_llm_provider(LLMConfig(provider="gemini"), env={})
    assert gemini_err.value.category == "authentication_error"

    with pytest.raises(LLMProviderError) as mock_denied:
        create_llm_provider(LLMConfig(provider="mock"), allow_mock=False)
    assert mock_denied.value.category == "configuration_error"

    mock_ok = create_llm_provider(LLMConfig(provider="mock"), allow_mock=True)
    assert isinstance(mock_ok, MockLLMProvider)

    status = inspect_llm_configuration(
        LLMConfig(provider="openai"),
        env={"OPENAI_API_KEY": "sk-secret-value"},
    )
    assert status["credential_configured"] is True
    assert status["credential_source_env_var"] == "OPENAI_API_KEY"
    assert "sk-secret-value" not in json.dumps(status)

    cfg = load_config(
        environ={
            "CTF_LLM_PROVIDER": "gemini",
            "CTF_LLM_MODEL": "gemini-2.5-pro",
            "CTF_LLM_MAX_REQUESTS": "12",
            "CTF_DISCOVERY_CANDIDATE_POOL_SIZE": "16",
            "CTF_DISCOVERY_SELECTED_COUNT": "4",
        },
        overrides={"repository": {"path": str(tmp_path)}},
    )
    assert cfg.llm.provider == "gemini"
    assert cfg.llm.model == "gemini-2.5-pro"
    assert cfg.llm.max_requests == 12
    assert cfg.discovery.candidate_pool_size == 16
    assert cfg.discovery.selected_count == 4

    with pytest.raises(ConfigurationError):
        FactoryConfig.from_dict({"llm": {"provider": "unknown_provider"}})
    with pytest.raises(ConfigurationError):
        FactoryConfig.from_dict({"discovery": {"min_quality_score": 150}})
