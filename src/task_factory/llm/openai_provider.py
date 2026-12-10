"""OpenAI and OpenAI-compatible LLM provider supporting SDK and stdlib HTTPS transports."""

from __future__ import annotations

from collections.abc import Callable
import json
import socket
from typing import Any, Literal
import urllib.error
import urllib.request

from task_factory.errors import LLMProviderError
from task_factory.llm.base import LLMProvider, RawTransportResponse, sanitize_secret_text
from task_factory.llm.models import LLMBudgetTracker, LLMRequest, TokenUsage

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def _parse_retry_after(headers: Any) -> float | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(str(raw).strip())
        return val if val > 0 else None
    except ValueError:
        return None


def _build_chat_completions_url(base_url: str | None) -> str:
    base = (base_url or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


class OpenAIProvider(LLMProvider):
    """Provider implementation for OpenAI and OpenAI-compatible HTTP endpoints."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        api_base_url: str | None = None,
        timeout_seconds: int = 60,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.5,
        default_temperature: float = 0.2,
        default_max_output_tokens: int = 2048,
        transport: Literal["auto", "sdk", "http"] = "auto",
        budget: LLMBudgetTracker | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise LLMProviderError(
                "OpenAI provider requires a non-empty API key.",
                provider=self.provider_name,
                category="authentication_error",
                retryable=False,
            )
        super().__init__(
            default_model=(model or DEFAULT_OPENAI_MODEL).strip(),
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
            default_temperature=default_temperature,
            default_max_output_tokens=default_max_output_tokens,
            budget=budget,
            sleep_fn=sleep_fn,
        )
        self._api_key = api_key.strip()
        self.api_base_url = api_base_url.strip() if api_base_url else None
        self.transport = transport
        self._urlopen_fn = urlopen_fn or urllib.request.urlopen

    def __repr__(self) -> str:
        return (
            f"OpenAIProvider(model={self.default_model!r}, "
            f"api_base_url={self.api_base_url!r}, transport={self.transport!r})"
        )

    def _resolve_transport(self) -> Literal["sdk", "http"]:
        if self.transport in ("sdk", "http"):
            return self.transport
        try:
            import openai  # type: ignore[import-not-found]  # noqa: F401
        except ImportError:
            return "http"
        return "sdk"

    def _invoke_transport(
        self,
        request: LLMRequest,
        *,
        model: str,
        temperature: float,
    ) -> RawTransportResponse:
        selected = self._resolve_transport()
        if selected == "sdk":
            return self._invoke_sdk(request, model=model, temperature=temperature)
        return self._invoke_http(request, model=model, temperature=temperature)

    def _invoke_sdk(
        self,
        request: LLMRequest,
        *,
        model: str,
        temperature: float,
    ) -> RawTransportResponse:
        try:
            import openai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMProviderError(
                "OpenAI Python SDK transport was explicitly requested, but the 'openai' package is not installed.",
                provider=self.provider_name,
                category="configuration_error",
                retryable=False,
                hint="Install optional dependencies (`pip install -e .[llm]`) or use transport='auto'/'http'.",
            ) from exc

        client_kwargs: dict[str, Any] = {
            "api_key": self._api_key,
            "timeout": float(self.timeout_seconds),
            "max_retries": 0,
        }
        if self.api_base_url:
            client_kwargs["base_url"] = self.api_base_url

        client = openai.OpenAI(**client_kwargs)
        create_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [msg.to_dict() for msg in request.messages],
            "temperature": temperature,
        }
        if request.max_output_tokens is not None:
            create_kwargs["max_tokens"] = request.max_output_tokens
        if request.response_format == "json":
            create_kwargs["response_format"] = {"type": "json_object"}

        try:
            completion = client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            raise self._map_sdk_exception(openai, exc) from exc

        choices = getattr(completion, "choices", None) or []
        if not choices:
            raise LLMProviderError(
                "OpenAI SDK returned no completion choices.",
                provider=self.provider_name,
                category="invalid_response",
                retryable=True,
                details={"purpose": request.purpose},
            )
        choice = choices[0]
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None) or ""
        usage_obj = getattr(completion, "usage", None)
        usage = TokenUsage.from_counts(
            input_tokens=getattr(usage_obj, "prompt_tokens", None),
            output_tokens=getattr(usage_obj, "completion_tokens", None),
            total_tokens=getattr(usage_obj, "total_tokens", None),
        )
        return RawTransportResponse(
            content=content,
            model=getattr(completion, "model", None) or model,
            usage=usage,
            request_id=getattr(completion, "id", None),
            finish_reason=getattr(choice, "finish_reason", None),
            transport="sdk",
        )

    def _map_sdk_exception(self, openai_mod: Any, exc: Exception) -> LLMProviderError:
        safe_msg = sanitize_secret_text(str(exc), secrets=(self._api_key,))
        auth_errors = tuple(
            err
            for err in (
                getattr(openai_mod, "AuthenticationError", None),
                getattr(openai_mod, "PermissionDeniedError", None),
            )
            if isinstance(err, type)
        )
        if auth_errors and isinstance(exc, auth_errors):
            return LLMProviderError(
                f"OpenAI authentication failed: {safe_msg}",
                provider=self.provider_name,
                category="authentication_error",
                status_code=getattr(exc, "status_code", 401),
                retryable=False,
                hint="Verify your OpenAI API key and account permissions.",
            )

        rate_limit_cls = getattr(openai_mod, "RateLimitError", None)
        if isinstance(rate_limit_cls, type) and isinstance(exc, rate_limit_cls):
            resp = getattr(exc, "response", None)
            retry_after = _parse_retry_after(getattr(resp, "headers", None))
            return LLMProviderError(
                f"OpenAI rate limit exceeded: {safe_msg}",
                provider=self.provider_name,
                category="rate_limit",
                status_code=getattr(exc, "status_code", 429),
                retryable=True,
                details={"retry_after_seconds": retry_after} if retry_after else None,
            )

        timeout_cls = getattr(openai_mod, "APITimeoutError", None)
        if isinstance(timeout_cls, type) and isinstance(exc, timeout_cls):
            return LLMProviderError(
                f"OpenAI request timed out after {self.timeout_seconds}s: {safe_msg}",
                provider=self.provider_name,
                category="timeout",
                retryable=True,
            )

        conn_cls = getattr(openai_mod, "APIConnectionError", None)
        if isinstance(conn_cls, type) and isinstance(exc, conn_cls):
            return LLMProviderError(
                f"OpenAI network connection failed: {safe_msg}",
                provider=self.provider_name,
                category="connection_error",
                retryable=True,
            )

        status_cls = getattr(openai_mod, "APIStatusError", None)
        if isinstance(status_cls, type) and isinstance(exc, status_cls):
            status_code = getattr(exc, "status_code", None)
            retryable = bool(status_code is not None and (status_code >= 500 or status_code == 429))
            return LLMProviderError(
                f"OpenAI API returned status {status_code}: {safe_msg}",
                provider=self.provider_name,
                category=f"http_{status_code or 'error'}",
                status_code=status_code,
                retryable=retryable,
            )

        return LLMProviderError(
            f"OpenAI SDK error: {safe_msg}",
            provider=self.provider_name,
            category="provider_error",
            retryable=False,
        )

    def _invoke_http(
        self,
        request: LLMRequest,
        *,
        model: str,
        temperature: float,
    ) -> RawTransportResponse:
        url = _build_chat_completions_url(self.api_base_url)
        body: dict[str, Any] = {
            "model": model,
            "messages": [msg.to_dict() for msg in request.messages],
            "temperature": temperature,
        }
        if request.max_output_tokens is not None:
            body["max_tokens"] = request.max_output_tokens
        if request.response_format == "json":
            body["response_format"] = {"type": "json_object"}

        encoded = json.dumps(body).encode("utf-8")
        http_req = urllib.request.Request(
            url,
            data=encoded,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "coding-task-factory/0.1",
            },
        )

        try:
            with self._urlopen_fn(http_req, timeout=self.timeout_seconds) as resp:
                raw_bytes = resp.read()
                request_id = None
                if getattr(resp, "headers", None) is not None:
                    request_id = resp.headers.get("x-request-id") or resp.headers.get("X-Request-Id")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                err_body = str(exc.reason)
            finally:
                exc.close()
            safe_msg = sanitize_secret_text(err_body, secrets=(self._api_key,))
            retry_after = _parse_retry_after(getattr(exc, "headers", None))
            if exc.code in (401, 403):
                raise LLMProviderError(
                    f"OpenAI HTTP {exc.code} authentication failed: {safe_msg}",
                    provider=self.provider_name,
                    category="authentication_error",
                    status_code=exc.code,
                    retryable=False,
                    hint="Verify your OpenAI API key and permissions.",
                ) from exc
            if exc.code == 429:
                raise LLMProviderError(
                    f"OpenAI HTTP 429 rate limit exceeded: {safe_msg}",
                    provider=self.provider_name,
                    category="rate_limit",
                    status_code=429,
                    retryable=True,
                    details={"retry_after_seconds": retry_after} if retry_after else None,
                ) from exc
            retryable = exc.code >= 500 or exc.code == 408
            raise LLMProviderError(
                f"OpenAI HTTP {exc.code} error: {safe_msg}",
                provider=self.provider_name,
                category=f"http_{exc.code}",
                status_code=exc.code,
                retryable=retryable,
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise LLMProviderError(
                f"OpenAI HTTP request timed out after {self.timeout_seconds}s.",
                provider=self.provider_name,
                category="timeout",
                retryable=True,
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise LLMProviderError(
                    f"OpenAI HTTP request timed out after {self.timeout_seconds}s.",
                    provider=self.provider_name,
                    category="timeout",
                    retryable=True,
                ) from exc
            safe_reason = sanitize_secret_text(str(exc.reason), secrets=(self._api_key,))
            raise LLMProviderError(
                f"OpenAI HTTP connection failed: {safe_reason}",
                provider=self.provider_name,
                category="connection_error",
                retryable=True,
            ) from exc

        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMProviderError(
                f"OpenAI returned non-JSON HTTP payload: {exc}",
                provider=self.provider_name,
                category="invalid_response",
                retryable=True,
            ) from exc

        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not isinstance(choices, list) or not choices:
            raise LLMProviderError(
                "OpenAI HTTP response did not include any choices.",
                provider=self.provider_name,
                category="invalid_response",
                retryable=True,
            )
        choice = choices[0]
        message = choice.get("message") if isinstance(choice, dict) else {}
        content = message.get("content") if isinstance(message, dict) else ""
        if content is None:
            content = ""
        usage_map = payload.get("usage") if isinstance(payload, dict) else {}
        if not isinstance(usage_map, dict):
            usage_map = {}
        usage = TokenUsage.from_counts(
            input_tokens=usage_map.get("prompt_tokens"),
            output_tokens=usage_map.get("completion_tokens"),
            total_tokens=usage_map.get("total_tokens"),
        )
        return RawTransportResponse(
            content=str(content),
            model=str(payload.get("model") or model),
            usage=usage,
            request_id=str(payload.get("id") or request_id) if (payload.get("id") or request_id) else None,
            finish_reason=choice.get("finish_reason") if isinstance(choice, dict) else None,
            transport="http",
        )
