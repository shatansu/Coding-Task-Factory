"""Google Gemini LLM provider supporting google-genai SDK and stdlib HTTPS transports."""

from __future__ import annotations

from collections.abc import Callable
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
from task_factory.llm.presets import validate_endpoint_url
from task_factory.llm.profiles import StructuredOutputMode, validate_custom_headers

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _default_urlopen(request: urllib.request.Request, *, timeout: int | float) -> Any:
    return safe_urlopen(request, timeout=timeout)


def _build_gemini_endpoint(base_url: str | None, model: str) -> str:
    base = (base_url or DEFAULT_GEMINI_BASE_URL).strip().rstrip("/")
    clean_model = model.removeprefix("models/")
    if base.endswith(":generateContent"):
        return base
    return f"{base}/models/{clean_model}:generateContent"


def _split_gemini_messages(request: LLMRequest) -> tuple[str | None, list[dict[str, Any]]]:
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    for msg in request.messages:
        if msg.role == "system":
            system_parts.append(msg.content)
        else:
            role = "model" if msg.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg.content}]})
    if not contents and system_parts:
        contents.append({"role": "user", "parts": [{"text": system_parts.pop(0)}]})
    system_instruction = "\n\n".join(system_parts).strip() or None
    return system_instruction, contents


class GeminiProvider(LLMProvider):
    """Provider implementation for Google Gemini models via `google-genai` or HTTPS REST."""

    provider_name = "gemini"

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
        provider_id: str = "gemini",
        protocol: str = "gemini",
        profile_name: str | None = None,
        cost_policy: str | None = None,
        custom_headers: dict[str, str] | None = None,
        structured_output_mode: StructuredOutputMode = "auto",
        context_window_limit: int | None = None,
        allow_local_http: bool = True,
    ) -> None:
        resolved_pid = provider_id.strip().lower() or "gemini"
        if not api_key or not api_key.strip():
            raise LLMProviderError(
                "Gemini provider requires a non-empty API key.",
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
            default_model=(model or DEFAULT_GEMINI_MODEL).strip(),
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
        self._api_key = api_key.strip()
        self.custom_headers = validated_headers
        self.api_base_url = validated_url
        self.transport = transport
        self._urlopen_fn = urlopen_fn or _default_urlopen

    def _secrets(self) -> tuple[str, ...]:
        secrets = [self._api_key]
        for hdr_val in self.custom_headers.values():
            if hdr_val and len(hdr_val) >= 6:
                secrets.append(hdr_val)
        return tuple(secrets)

    def __repr__(self) -> str:
        return (
            f"GeminiProvider(provider_id={self.provider_id!r}, model={self.default_model!r}, "
            f"api_base_url={self.api_base_url!r}, transport={self.transport!r})"
        )

    def _resolve_transport(self) -> Literal["sdk", "http"]:
        if self.transport in ("sdk", "http"):
            return self.transport
        if self.custom_headers:
            return "http"
        try:
            from google import genai  # type: ignore[import-not-found]  # noqa: F401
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
            from google import genai  # type: ignore[import-not-found]
            from google.genai import types  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMProviderError(
                "Gemini SDK transport was explicitly requested, but 'google-genai' is not installed.",
                provider=self.provider_name,
                category="configuration_error",
                retryable=False,
                hint="Install optional dependencies (`pip install -e .[llm]`) or use transport='auto'/'http'.",
            ) from exc

        sdk_http_client: Any = None
        try:
            import httpx  # type: ignore[import-not-found]
        except ImportError:
            httpx = None  # type: ignore[assignment]

        client_kwargs: dict[str, Any] = {"api_key": self._api_key}
        http_opts: dict[str, Any] = {
            "client_args": {"follow_redirects": False},
            "async_client_args": {"follow_redirects": False},
        }
        if httpx is not None:
            sdk_http_client = httpx.Client(
                follow_redirects=False,
                timeout=float(self.timeout_seconds),
            )
            http_opts["httpx_client"] = sdk_http_client
        if self.api_base_url:
            http_opts["base_url"] = self.api_base_url
        http_retry_cls = getattr(types, "HttpRetryOptions", None)
        if http_retry_cls is not None:
            try:
                # Disable implicit SDK retries so every attempt passes through LLMBudgetTracker.
                http_opts["retry_options"] = http_retry_cls(attempts=1)
            except Exception:
                pass
        http_options_cls = getattr(types, "HttpOptions", None)
        if http_opts and http_options_cls is not None:
            try:
                client_kwargs["http_options"] = http_options_cls(**http_opts)
            except Exception:
                fallback_opts: dict[str, Any] = {}
                if self.api_base_url:
                    fallback_opts["base_url"] = self.api_base_url
                if "retry_options" in http_opts:
                    fallback_opts["retry_options"] = http_opts["retry_options"]
                if fallback_opts:
                    try:
                        client_kwargs["http_options"] = http_options_cls(**fallback_opts)
                    except Exception:
                        if self.api_base_url:
                            client_kwargs["http_options"] = {"base_url": self.api_base_url}
                elif self.api_base_url:
                    client_kwargs["http_options"] = {"base_url": self.api_base_url}
        elif self.api_base_url:
            client_kwargs["http_options"] = {"base_url": self.api_base_url}

        effective_max_tokens = request.max_output_tokens or self.default_max_output_tokens
        system_instruction, contents = _split_gemini_messages(request)
        config_kwargs: dict[str, Any] = {"max_output_tokens": effective_max_tokens}
        if not overrides.omit_temperature:
            config_kwargs["temperature"] = temperature
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if request.response_format == "json" and overrides.send_response_format:
            config_kwargs["response_mime_type"] = "application/json"

        config = types.GenerateContentConfig(**config_kwargs)
        try:
            client = genai.Client(**client_kwargs)
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                safe_msg = sanitize_secret_text(str(exc), secrets=self._secrets())
                status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                if status_code in (301, 302, 303, 307, 308):
                    raise LLMProviderError(
                        f"Gemini HTTP redirect ({status_code}) blocked across SDK transport to protect credentials.",
                        provider=self.provider_id,
                        category="redirect_blocked",
                        status_code=status_code,
                        retryable=False,
                    ) from exc
                if status_code in (401, 403):
                    raise LLMProviderError(
                        f"Gemini authentication failed: {safe_msg}",
                        provider=self.provider_name,
                        category="authentication_error",
                        status_code=status_code,
                        retryable=False,
                    ) from exc
                if status_code == 429:
                    raise LLMProviderError(
                        f"Gemini rate limit exceeded: {safe_msg}",
                        provider=self.provider_id,
                        category="rate_limit",
                        status_code=429,
                        retryable=True,
                    ) from exc
                unsupported = detect_unsupported_parameter(
                    status_code=status_code if isinstance(status_code, int) else None,
                    message=safe_msg,
                )
                if unsupported is not None:
                    raise LLMProviderError(
                        f"Gemini SDK unsupported parameter '{unsupported}': {safe_msg}",
                        provider=self.provider_id,
                        category="unsupported_parameter",
                        status_code=status_code if isinstance(status_code, int) else 400,
                        retryable=True,
                        details={"unsupported_parameter": unsupported},
                    ) from exc
                retryable = bool(isinstance(status_code, int) and status_code >= 500)
                raise LLMProviderError(
                    f"Gemini SDK error: {safe_msg}",
                    provider=self.provider_name,
                    category="provider_error",
                    status_code=status_code if isinstance(status_code, int) else None,
                    retryable=retryable,
                ) from exc
        finally:
            if sdk_http_client is not None and hasattr(sdk_http_client, "close"):
                try:
                    sdk_http_client.close()
                except Exception:
                    pass

        text = getattr(response, "text", None) or ""
        usage_meta = getattr(response, "usage_metadata", None)
        usage = TokenUsage.from_counts(
            input_tokens=getattr(usage_meta, "prompt_token_count", None),
            output_tokens=getattr(usage_meta, "candidates_token_count", None),
            total_tokens=getattr(usage_meta, "total_token_count", None),
        )
        finish_reason = None
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            finish_reason = str(getattr(candidates[0], "finish_reason", "") or "") or None
        return RawTransportResponse(
            content=text,
            model=model,
            usage=usage,
            finish_reason=finish_reason,
            transport="sdk",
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
        url = _build_gemini_endpoint(self.api_base_url, model)
        system_instruction, contents = _split_gemini_messages(request)
        effective_max_tokens = request.max_output_tokens or self.default_max_output_tokens
        gen_config: dict[str, Any] = {"maxOutputTokens": effective_max_tokens}
        if not overrides.omit_temperature:
            gen_config["temperature"] = temperature
        if request.response_format == "json" and overrides.send_response_format:
            gen_config["responseMimeType"] = "application/json"

        body: dict[str, Any] = {
            "contents": contents,
        }
        if gen_config:
            body["generationConfig"] = gen_config
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        headers: dict[str, str] = dict(self.custom_headers)
        headers.update(
            {
                "x-goog-api-key": self._api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "coding-task-factory/0.1",
            }
        )
        # Send API key in header rather than URL query params so credentials never leak in URL logs.
        http_req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers=headers,
        )

        try:
            with self._urlopen_fn(http_req, timeout=self.timeout_seconds) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                err_body = str(exc.reason)
            finally:
                exc.close()
            safe_msg = sanitize_secret_text(err_body, secrets=self._secrets())
            retry_after = _parse_retry_after(getattr(exc, "headers", None))
            if exc.code in (301, 302, 303, 307, 308):
                raise LLMProviderError(
                    f"Gemini HTTP {exc.code} redirect blocked to protect credentials: {safe_msg}",
                    provider=self.provider_id,
                    category="redirect_blocked",
                    status_code=exc.code,
                    retryable=False,
                ) from exc
            if exc.code in (401, 403):
                raise LLMProviderError(
                    f"Gemini HTTP {exc.code} authentication failed: {safe_msg}",
                    provider=self.provider_name,
                    category="authentication_error",
                    status_code=exc.code,
                    retryable=False,
                    hint="Verify your GEMINI_API_KEY / GOOGLE_API_KEY.",
                ) from exc
            if exc.code == 429:
                raise LLMProviderError(
                    f"Gemini HTTP 429 rate limit exceeded: {safe_msg}",
                    provider=self.provider_id,
                    category="rate_limit",
                    status_code=429,
                    retryable=True,
                    details={"retry_after_seconds": retry_after} if retry_after else None,
                ) from exc
            unsupported = detect_unsupported_parameter(status_code=exc.code, message=safe_msg)
            if unsupported is not None:
                raise LLMProviderError(
                    f"Gemini HTTP {exc.code} unsupported parameter '{unsupported}': {safe_msg}",
                    provider=self.provider_id,
                    category="unsupported_parameter",
                    status_code=exc.code,
                    retryable=True,
                    details={"unsupported_parameter": unsupported},
                ) from exc
            retryable = exc.code >= 500 or exc.code == 408
            raise LLMProviderError(
                f"Gemini HTTP {exc.code} error: {safe_msg}",
                provider=self.provider_name,
                category=f"http_{exc.code}",
                status_code=exc.code,
                retryable=retryable,
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise LLMProviderError(
                f"Gemini HTTP request timed out after {self.timeout_seconds}s.",
                provider=self.provider_name,
                category="timeout",
                retryable=True,
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise LLMProviderError(
                    f"Gemini HTTP request timed out after {self.timeout_seconds}s.",
                    provider=self.provider_name,
                    category="timeout",
                    retryable=True,
                ) from exc
            safe_reason = sanitize_secret_text(str(exc.reason), secrets=(self._api_key,))
            raise LLMProviderError(
                f"Gemini HTTP connection failed: {safe_reason}",
                provider=self.provider_name,
                category="connection_error",
                retryable=True,
            ) from exc

        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMProviderError(
                f"Gemini returned non-JSON HTTP payload: {exc}",
                provider=self.provider_name,
                category="invalid_response",
                retryable=True,
            ) from exc

        candidates = payload.get("candidates") if isinstance(payload, dict) else None
        if not isinstance(candidates, list) or not candidates:
            prompt_feedback = payload.get("promptFeedback") if isinstance(payload, dict) else None
            raise LLMProviderError(
                "Gemini response did not return any candidates.",
                provider=self.provider_name,
                category="invalid_response",
                retryable=True,
                details={"prompt_feedback": prompt_feedback} if prompt_feedback else None,
            )
        candidate = candidates[0]
        content_obj = candidate.get("content") if isinstance(candidate, dict) else {}
        parts = content_obj.get("parts") if isinstance(content_obj, dict) else []
        texts = [
            str(part.get("text", ""))
            for part in (parts or [])
            if isinstance(part, dict) and "text" in part
        ]
        usage_map = payload.get("usageMetadata") if isinstance(payload, dict) else {}
        if not isinstance(usage_map, dict):
            usage_map = {}
        usage = TokenUsage.from_counts(
            input_tokens=usage_map.get("promptTokenCount"),
            output_tokens=usage_map.get("candidatesTokenCount"),
            total_tokens=usage_map.get("totalTokenCount"),
        )
        return RawTransportResponse(
            content="\n".join(texts),
            model=str(payload.get("modelVersion") or model),
            usage=usage,
            finish_reason=candidate.get("finishReason") if isinstance(candidate, dict) else None,
            transport="http",
        )
