"""OpenAI and OpenAI-compatible LLM provider supporting SDK and stdlib HTTPS transports."""

from __future__ import annotations

from collections.abc import Callable
import inspect
import json
import socket
from typing import Any, Literal
import urllib.error
import urllib.request

from task_factory.errors import LLMProviderError
from task_factory.llm.base import (
    LLMProvider,
    RawTransportResponse,
    TransportParamOverrides,
    sanitize_secret_text,
)
from task_factory.llm.http_transport import (
    detect_unsupported_parameter,
    parse_retry_after as _parse_retry_after,
    safe_urlopen,
)
from task_factory.llm.models import LLMBudgetTracker, LLMRequest, TokenUsage
from task_factory.llm.presets import AuthMode, validate_endpoint_url
from task_factory.llm.profiles import StructuredOutputMode, validate_custom_headers

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def _build_chat_completions_url(base_url: str | None) -> str:
    base = (base_url or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _default_urlopen(request: urllib.request.Request, *, timeout: int | float) -> Any:
    return safe_urlopen(request, timeout=timeout)


class OpenAIProvider(LLMProvider):
    """Provider implementation for OpenAI and OpenAI-compatible HTTP endpoints."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: str | None = None,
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
        provider_id: str = "openai",
        protocol: str = "openai_compatible",
        profile_name: str | None = None,
        cost_policy: str | None = None,
        auth_mode: AuthMode = "bearer_env",
        custom_headers: dict[str, str] | None = None,
        structured_output_mode: StructuredOutputMode = "auto",
        context_window_limit: int | None = None,
        allow_local_http: bool = True,
    ) -> None:
        resolved_pid = provider_id.strip().lower() or "openai"
        if auth_mode != "none" and (not api_key or not api_key.strip()):
            raise LLMProviderError(
                f"Provider '{resolved_pid}' requires a non-empty API key (auth_mode={auth_mode}).",
                provider=resolved_pid,
                category="authentication_error",
                retryable=False,
            )
        validated_url = validate_endpoint_url(
            api_base_url,
            allow_local_http=allow_local_http,
            context=f"{resolved_pid} api_base_url",
        )
        validated_headers = validate_custom_headers(custom_headers)
        super().__init__(
            default_model=(model or DEFAULT_OPENAI_MODEL).strip(),
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
            default_temperature=default_temperature,
            default_max_output_tokens=default_max_output_tokens,
            context_window_limit=context_window_limit,
            budget=budget,
            sleep_fn=sleep_fn,
            provider_id=resolved_pid,
            protocol=protocol,
            profile_name=profile_name,
            cost_policy=cost_policy,
            structured_output_mode=structured_output_mode,
        )
        self._api_key = (api_key or "").strip()
        self.auth_mode = auth_mode
        self.custom_headers = validated_headers
        self.api_base_url = validated_url
        self.transport = transport
        self._urlopen_fn = urlopen_fn or _default_urlopen

    def _secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        if self._api_key:
            secrets.append(self._api_key)
        for hdr_val in self.custom_headers.values():
            if hdr_val and len(hdr_val) >= 6:
                secrets.append(hdr_val)
        return tuple(secrets)

    def __repr__(self) -> str:
        return (
            f"OpenAIProvider(provider_id={self.provider_id!r}, model={self.default_model!r}, "
            f"api_base_url={self.api_base_url!r}, auth_mode={self.auth_mode!r}, "
            f"transport={self.transport!r})"
        )

    def _resolve_transport(self) -> Literal["sdk", "http"]:
        if self.transport in ("sdk", "http"):
            return self.transport
        # When auth_mode='none' or custom headers are used, stdlib HTTP gives exact header control.
        if self.auth_mode == "none" or self.custom_headers:
            return "http"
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
        param_overrides: TransportParamOverrides | None = None,
    ) -> RawTransportResponse:
        overrides = param_overrides or TransportParamOverrides()
        selected = self._resolve_transport()
        if selected == "sdk":
            return self._invoke_sdk(
                request,
                model=model,
                temperature=temperature,
                param_overrides=overrides,
            )
        return self._invoke_http(
            request,
            model=model,
            temperature=temperature,
            param_overrides=overrides,
        )

    def _invoke_sdk(
        self,
        request: LLMRequest,
        *,
        model: str,
        temperature: float,
        param_overrides: TransportParamOverrides | None = None,
    ) -> RawTransportResponse:
        overrides = param_overrides or TransportParamOverrides()
        try:
            import openai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMProviderError(
                "OpenAI Python SDK transport was explicitly requested, but the 'openai' package is not installed.",
                provider=self.provider_id,
                category="configuration_error",
                retryable=False,
                hint="Install optional dependencies (`pip install -e .[llm]`) or use transport='auto'/'http'.",
            ) from exc

        sdk_http_client: Any = None
        try:
            import httpx  # type: ignore[import-not-found]
        except ImportError:
            httpx = None  # type: ignore[assignment]

        if self.auth_mode == "none" and httpx is None:
            raise LLMProviderError(
                "OpenAI SDK transport requires httpx request hooks when auth_mode='none' to avoid sending placeholder Bearer tokens.",
                provider=self.provider_id,
                category="configuration_error",
                retryable=False,
                hint="Use transport='http' or 'auto' for keyless local servers.",
            )

        if httpx is not None:
            hooks: dict[str, list[Callable[..., Any]]] = {}
            if self.auth_mode == "none":
                def _strip_auth(req: Any) -> None:
                    req.headers.pop("authorization", None)
                    req.headers.pop("Authorization", None)

                hooks["request"] = [_strip_auth]
            sdk_http_client = httpx.Client(
                follow_redirects=False,
                timeout=float(self.timeout_seconds),
                **(({"event_hooks": hooks}) if hooks else {}),
            )

        client_kwargs: dict[str, Any] = {
            "api_key": self._api_key or "not-required",
            "timeout": float(self.timeout_seconds),
            "max_retries": 0,
        }
        if self.api_base_url:
            client_kwargs["base_url"] = self.api_base_url
        if self.custom_headers:
            client_kwargs["default_headers"] = dict(self.custom_headers)
        if sdk_http_client is not None:
            sig = inspect.signature(openai.OpenAI)
            accepts_http_client = "http_client" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if accepts_http_client:
                client_kwargs["http_client"] = sdk_http_client

        try:
            client = openai.OpenAI(**client_kwargs)
            effective_max_tokens = request.max_output_tokens or self.default_max_output_tokens
            create_kwargs: dict[str, Any] = {
                "model": model,
                "messages": [msg.to_dict() for msg in request.messages],
            }
            if not overrides.omit_temperature:
                create_kwargs["temperature"] = temperature
            if overrides.token_limit_mode == "max_completion_tokens":
                create_kwargs["max_completion_tokens"] = effective_max_tokens
            else:
                create_kwargs["max_tokens"] = effective_max_tokens
            if request.response_format == "json" and overrides.send_response_format:
                create_kwargs["response_format"] = {"type": "json_object"}

            try:
                completion = client.chat.completions.create(**create_kwargs)
            except Exception as exc:
                raise self._map_sdk_exception(openai, exc) from exc
        finally:
            if sdk_http_client is not None and hasattr(sdk_http_client, "close"):
                try:
                    sdk_http_client.close()
                except Exception:
                    pass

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
        safe_msg = sanitize_secret_text(str(exc), secrets=self._secrets())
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
                f"{self.provider_id} authentication failed: {safe_msg}",
                provider=self.provider_id,
                category="authentication_error",
                status_code=getattr(exc, "status_code", 401),
                retryable=False,
                hint=f"Verify credentials and permissions for {self.provider_id}.",
            )

        rate_limit_cls = getattr(openai_mod, "RateLimitError", None)
        if isinstance(rate_limit_cls, type) and isinstance(exc, rate_limit_cls):
            resp = getattr(exc, "response", None)
            retry_after = _parse_retry_after(getattr(resp, "headers", None))
            return LLMProviderError(
                f"{self.provider_id} rate limit exceeded: {safe_msg}",
                provider=self.provider_id,
                category="rate_limit",
                status_code=getattr(exc, "status_code", 429),
                retryable=True,
                details={"retry_after_seconds": retry_after} if retry_after else None,
            )

        timeout_cls = getattr(openai_mod, "APITimeoutError", None)
        if isinstance(timeout_cls, type) and isinstance(exc, timeout_cls):
            return LLMProviderError(
                f"{self.provider_id} request timed out after {self.timeout_seconds}s: {safe_msg}",
                provider=self.provider_id,
                category="timeout",
                retryable=True,
            )

        conn_cls = getattr(openai_mod, "APIConnectionError", None)
        if isinstance(conn_cls, type) and isinstance(exc, conn_cls):
            return LLMProviderError(
                f"{self.provider_id} network connection failed: {safe_msg}",
                provider=self.provider_id,
                category="connection_error",
                retryable=True,
            )

        status_cls = getattr(openai_mod, "APIStatusError", None)
        if isinstance(status_cls, type) and isinstance(exc, status_cls):
            status_code = getattr(exc, "status_code", None)
            if status_code in (301, 302, 303, 307, 308):
                return LLMProviderError(
                    f"{self.provider_id} HTTP redirect ({status_code}) blocked across SDK transport to protect credentials.",
                    provider=self.provider_id,
                    category="redirect_blocked",
                    status_code=status_code,
                    retryable=False,
                )
            unsupported = detect_unsupported_parameter(status_code=status_code, message=safe_msg)
            if unsupported is not None:
                return LLMProviderError(
                    f"{self.provider_id} HTTP {status_code} unsupported parameter '{unsupported}': {safe_msg}",
                    provider=self.provider_id,
                    category="unsupported_parameter",
                    status_code=status_code,
                    retryable=True,
                    details={"unsupported_parameter": unsupported},
                )
            retryable = bool(status_code is not None and (status_code >= 500 or status_code == 429))
            return LLMProviderError(
                f"{self.provider_id} API returned status {status_code}: {safe_msg}",
                provider=self.provider_id,
                category=f"http_{status_code or 'error'}",
                status_code=status_code,
                retryable=retryable,
            )

        return LLMProviderError(
            f"{self.provider_id} SDK error: {safe_msg}",
            provider=self.provider_id,
            category="provider_error",
            retryable=False,
        )

    def _invoke_http(
        self,
        request: LLMRequest,
        *,
        model: str,
        temperature: float,
        param_overrides: TransportParamOverrides | None = None,
    ) -> RawTransportResponse:
        overrides = param_overrides or TransportParamOverrides()
        url = _build_chat_completions_url(self.api_base_url)
        effective_max_tokens = request.max_output_tokens or self.default_max_output_tokens
        body: dict[str, Any] = {
            "model": model,
            "messages": [msg.to_dict() for msg in request.messages],
        }
        if not overrides.omit_temperature:
            body["temperature"] = temperature
        if overrides.token_limit_mode == "max_completion_tokens":
            body["max_completion_tokens"] = effective_max_tokens
        else:
            body["max_tokens"] = effective_max_tokens
        if request.response_format == "json" and overrides.send_response_format:
            body["response_format"] = {"type": "json_object"}

        headers: dict[str, str] = dict(self.custom_headers)
        headers.update(
            {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "coding-task-factory/0.1",
            }
        )
        if self.auth_mode != "none" and self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        encoded = json.dumps(body).encode("utf-8")
        http_req = urllib.request.Request(
            url,
            data=encoded,
            method="POST",
            headers=headers,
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
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                err_body = str(exc.reason)
            finally:
                exc.close()
            safe_msg = sanitize_secret_text(err_body, secrets=self._secrets())
            retry_after = _parse_retry_after(getattr(exc, "headers", None))
            if exc.code in (301, 302, 303, 307, 308):
                raise LLMProviderError(
                    f"{self.provider_id} HTTP {exc.code} redirect blocked to protect credentials: {safe_msg}",
                    provider=self.provider_id,
                    category="redirect_blocked",
                    status_code=exc.code,
                    retryable=False,
                ) from exc
            if exc.code in (401, 403):
                raise LLMProviderError(
                    f"{self.provider_id} HTTP {exc.code} authentication failed: {safe_msg}",
                    provider=self.provider_id,
                    category="authentication_error",
                    status_code=exc.code,
                    retryable=False,
                    hint=f"Verify credentials and permissions for {self.provider_id}.",
                ) from exc
            if exc.code == 429:
                raise LLMProviderError(
                    f"{self.provider_id} HTTP 429 rate limit exceeded: {safe_msg}",
                    provider=self.provider_id,
                    category="rate_limit",
                    status_code=429,
                    retryable=True,
                    details={"retry_after_seconds": retry_after} if retry_after else None,
                ) from exc
            unsupported = detect_unsupported_parameter(status_code=exc.code, message=safe_msg)
            if unsupported is not None:
                raise LLMProviderError(
                    f"{self.provider_id} HTTP {exc.code} unsupported parameter '{unsupported}': {safe_msg}",
                    provider=self.provider_id,
                    category="unsupported_parameter",
                    status_code=exc.code,
                    retryable=True,
                    details={"unsupported_parameter": unsupported},
                ) from exc
            retryable = exc.code >= 500 or exc.code == 408
            raise LLMProviderError(
                f"{self.provider_id} HTTP {exc.code} error: {safe_msg}",
                provider=self.provider_id,
                category=f"http_{exc.code}",
                status_code=exc.code,
                retryable=retryable,
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise LLMProviderError(
                f"{self.provider_id} HTTP request timed out after {self.timeout_seconds}s.",
                provider=self.provider_id,
                category="timeout",
                retryable=True,
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise LLMProviderError(
                    f"{self.provider_id} HTTP request timed out after {self.timeout_seconds}s.",
                    provider=self.provider_id,
                    category="timeout",
                    retryable=True,
                ) from exc
            safe_reason = sanitize_secret_text(str(exc.reason), secrets=self._secrets())
            raise LLMProviderError(
                f"{self.provider_id} HTTP connection failed: {safe_reason}",
                provider=self.provider_id,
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
        if isinstance(content, list):
            parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and "text" in part
            ]
            content = "\n".join(parts)
        elif content is None:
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
