"""Optional remote/local /models endpoint discovery with honest unknown metadata handling."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import socket
from typing import Any, Literal
import urllib.error
import urllib.request

from task_factory.errors import LLMProviderError
from task_factory.llm.base import sanitize_secret_text
from task_factory.llm.http_transport import safe_urlopen
from task_factory.llm.presets import (
    AuthMode,
    ProtocolType,
    get_provider_preset,
    is_local_hostname,
    resolve_protocol,
    validate_endpoint_url,
)
from task_factory.llm.profiles import validate_custom_headers

PricingStatus = Literal["free", "paid", "unknown"]


@dataclass(frozen=True)
class DiscoveredModel:
    """Normalized model metadata entry discovered from a provider catalog endpoint."""

    model_id: str
    provider_id: str
    protocol: ProtocolType
    owned_by: str | None = None
    context_window: int | Literal["unknown"] = "unknown"
    pricing_status: PricingStatus = "unknown"
    prompt_price_per_million_usd: float | None = None
    completion_price_per_million_usd: float | None = None
    supports_structured_output: bool | Literal["unknown"] = "unknown"
    pricing_source: str = "unavailable"
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "provider_id": self.provider_id,
            "protocol": self.protocol,
            "owned_by": self.owned_by,
            "context_window": self.context_window,
            "pricing_status": self.pricing_status,
            "prompt_price_per_million_usd": self.prompt_price_per_million_usd,
            "completion_price_per_million_usd": self.completion_price_per_million_usd,
            "supports_structured_output": self.supports_structured_output,
            "pricing_source": self.pricing_source,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class ModelCatalogResult:
    """Result returned by provider model discovery."""

    provider_id: str
    protocol: ProtocolType
    endpoint_url: str | None
    models_endpoint_supported: bool
    models: tuple[DiscoveredModel, ...]
    total_discovered: int
    filtered_free_only: bool
    manual_entry_supported: bool = True
    warnings: tuple[str, ...] = ()

    def find_model(self, model_id: str) -> DiscoveredModel | None:
        cleaned = model_id.strip()
        for entry in self.models:
            if entry.model_id == cleaned:
                return entry
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "protocol": self.protocol,
            "endpoint_url": self.endpoint_url,
            "models_endpoint_supported": self.models_endpoint_supported,
            "total_discovered": self.total_discovered,
            "returned_count": len(self.models),
            "filtered_free_only": self.filtered_free_only,
            "manual_entry_supported": self.manual_entry_supported,
            "warnings": list(self.warnings),
            "models": [item.to_dict() for item in self.models],
        }


def _to_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(str(value).strip())
    except ValueError:
        return None
    if parsed < 0:
        return None
    return parsed


def _extract_context_window(raw: dict[str, Any]) -> int | Literal["unknown"]:
    for key in ("context_length", "max_model_len", "context_window", "inputTokenLimit"):
        val = raw.get(key)
        if isinstance(val, int) and val > 0:
            return val
    top_provider = raw.get("top_provider")
    if isinstance(top_provider, dict):
        ctx = top_provider.get("context_length")
        if isinstance(ctx, int) and ctx > 0:
            return ctx
    return "unknown"


def _extract_structured_capability(raw: dict[str, Any]) -> bool | Literal["unknown"]:
    supported = raw.get("supported_parameters")
    if isinstance(supported, list):
        normalized = {str(item).strip().lower() for item in supported}
        return "response_format" in normalized or "structured_outputs" in normalized
    for key in ("supports_structured_output", "supports_response_format"):
        val = raw.get(key)
        if isinstance(val, bool):
            return val
    return "unknown"


def _extract_pricing(
    raw: dict[str, Any],
    *,
    is_local: bool,
) -> tuple[PricingStatus, float | None, float | None, str]:
    pricing = raw.get("pricing")
    if isinstance(pricing, dict):
        prompt = _to_float_or_none(pricing.get("prompt"))
        completion = _to_float_or_none(pricing.get("completion"))
        if prompt is not None and completion is not None:
            prompt_per_m = round(prompt * 1_000_000.0, 6)
            completion_per_m = round(completion * 1_000_000.0, 6)
            status: PricingStatus = "free" if (prompt == 0.0 and completion == 0.0) else "paid"
            return status, prompt_per_m, completion_per_m, "endpoint_pricing_metadata"

    if is_local:
        return "free", 0.0, 0.0, "local_loopback_endpoint"
    return "unknown", None, None, "unavailable"


def _build_models_url(*, protocol: ProtocolType, base_url: str | None, preset_url: str | None) -> str:
    effective = validate_endpoint_url(
        base_url or preset_url,
        allow_local_http=True,
        context="model catalog base_url",
    )
    if not effective:
        raise LLMProviderError(
            "Cannot query /models catalog without a configured api_base_url.",
            provider=protocol,
            category="configuration_error",
            retryable=False,
        )
    if effective.endswith("/models"):
        return effective
    return f"{effective}/models"


def list_provider_models(
    *,
    provider_id: str,
    protocol: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    auth_mode: AuthMode | None = None,
    custom_headers: dict[str, str] | None = None,
    timeout_seconds: int = 30,
    free_only: bool = False,
    limit: int | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
) -> ModelCatalogResult:
    """Query /models where supported, returning verified metadata and 'unknown' where absent."""
    normalized_pid = provider_id.strip().lower() or "custom"
    preset = get_provider_preset(normalized_pid)
    resolved_protocol = resolve_protocol(normalized_pid, protocol)
    preset_url = preset.default_base_url if preset else None

    if resolved_protocol == "mock" or (preset is not None and not preset.models_endpoint_supported):
        return ModelCatalogResult(
            provider_id=normalized_pid,
            protocol=resolved_protocol,
            endpoint_url=None,
            models_endpoint_supported=False,
            models=(),
            total_discovered=0,
            filtered_free_only=free_only,
            warnings=(
                f"Provider '{normalized_pid}' ({resolved_protocol}) does not support remote "
                "model listing. Supply any model ID manually in the profile.",
            ),
        )

    effective_url = _build_models_url(
        protocol=resolved_protocol,
        base_url=base_url,
        preset_url=preset_url,
    )
    import urllib.parse

    parsed_host = urllib.parse.urlsplit(effective_url).hostname
    local_endpoint = is_local_hostname(parsed_host)

    effective_auth = auth_mode or (preset.default_auth_mode if preset else "bearer_env")
    headers: dict[str, str] = validate_custom_headers(custom_headers)
    headers.update(
        {
            "Accept": "application/json",
            "User-Agent": "coding-task-factory/0.1",
        }
    )
    cleaned_key = (api_key or "").strip()
    secrets = (cleaned_key,) if cleaned_key else ()
    if effective_auth == "header_x_goog_api_key":
        if not cleaned_key:
            raise LLMProviderError(
                f"Model listing for '{normalized_pid}' requires an API key.",
                provider=normalized_pid,
                category="authentication_error",
                retryable=False,
            )
        headers["x-goog-api-key"] = cleaned_key
    elif effective_auth == "bearer_env" and cleaned_key:
        headers["Authorization"] = f"Bearer {cleaned_key}"
    elif effective_auth == "bearer_env" and not cleaned_key and not local_endpoint:
        # Some public catalogs work unauthenticated, but most OpenAI-compatible /models require a key.
        pass

    req = urllib.request.Request(effective_url, method="GET", headers=headers)
    opener = urlopen_fn or (lambda r, timeout: safe_urlopen(r, timeout=timeout))

    try:
        with opener(req, timeout=timeout_seconds) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            err_body = str(exc.reason)
        finally:
            exc.close()
        safe_msg = sanitize_secret_text(err_body, secrets=secrets)
        if exc.code in (401, 403):
            raise LLMProviderError(
                f"{normalized_pid} /models HTTP {exc.code} authentication failed: {safe_msg}",
                provider=normalized_pid,
                category="authentication_error",
                status_code=exc.code,
                retryable=False,
            ) from exc
        if exc.code in (404, 405, 501):
            return ModelCatalogResult(
                provider_id=normalized_pid,
                protocol=resolved_protocol,
                endpoint_url=effective_url,
                models_endpoint_supported=False,
                models=(),
                total_discovered=0,
                filtered_free_only=free_only,
                warnings=(
                    f"Endpoint {effective_url} returned HTTP {exc.code}; model listing is "
                    "unavailable on this provider. Enter a valid model identifier manually.",
                ),
            )
        raise LLMProviderError(
            f"{normalized_pid} /models HTTP {exc.code} error: {safe_msg}",
            provider=normalized_pid,
            category=f"http_{exc.code}",
            status_code=exc.code,
            retryable=(exc.code >= 500 or exc.code == 429),
        ) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise LLMProviderError(
            f"{normalized_pid} /models request timed out after {timeout_seconds}s.",
            provider=normalized_pid,
            category="timeout",
            retryable=True,
        ) from exc
    except urllib.error.URLError as exc:
        safe_reason = sanitize_secret_text(str(exc.reason), secrets=secrets)
        raise LLMProviderError(
            f"{normalized_pid} /models connection failed: {safe_reason}",
            provider=normalized_pid,
            category="connection_error",
            retryable=True,
        ) from exc

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LLMProviderError(
            f"{normalized_pid} /models returned invalid JSON: {exc}",
            provider=normalized_pid,
            category="invalid_response",
            retryable=False,
        ) from exc

    raw_items: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            raw_items = [item for item in payload["data"] if isinstance(item, dict)]
        elif isinstance(payload.get("models"), list):
            raw_items = [item for item in payload["models"] if isinstance(item, dict)]
    elif isinstance(payload, list):
        raw_items = [item for item in payload if isinstance(item, dict)]

    discovered: list[DiscoveredModel] = []
    for item in raw_items:
        raw_id = item.get("id") or item.get("name")
        if not raw_id:
            continue
        model_id = str(raw_id).strip()
        if resolved_protocol == "gemini":
            model_id = model_id.removeprefix("models/")
        if not model_id:
            continue

        pricing_status, prompt_m, comp_m, pricing_src = _extract_pricing(
            item, is_local=local_endpoint
        )
        notes: list[str] = []
        if normalized_pid == "huggingface" and pricing_status == "unknown":
            notes.append(
                "Hugging Face catalog listing does not guarantee free hosted inference."
            )
        elif local_endpoint:
            notes.append("Local loopback server; API billing does not apply.")

        discovered.append(
            DiscoveredModel(
                model_id=model_id,
                provider_id=normalized_pid,
                protocol=resolved_protocol,
                owned_by=str(item.get("owned_by")) if item.get("owned_by") else None,
                context_window=_extract_context_window(item),
                pricing_status=pricing_status,
                prompt_price_per_million_usd=prompt_m,
                completion_price_per_million_usd=comp_m,
                supports_structured_output=_extract_structured_capability(item),
                pricing_source=pricing_src,
                notes=tuple(notes),
            )
        )

    discovered.sort(key=lambda entry: entry.model_id)
    total_discovered = len(discovered)

    warnings: list[str] = []
    if normalized_pid == "huggingface":
        warnings.append(
            "Hugging Face Inference Providers may incur provider charges; listing a model "
            "does not imply free hosted inference."
        )

    if free_only:
        discovered = [item for item in discovered if item.pricing_status == "free"]
        if total_discovered > 0 and not discovered:
            warnings.append(
                "Provider did not supply reliable free-tier pricing metadata; "
                "zero models passed the strict --free-only filter."
            )

    if limit is not None and limit > 0:
        discovered = discovered[:limit]

    return ModelCatalogResult(
        provider_id=normalized_pid,
        protocol=resolved_protocol,
        endpoint_url=effective_url,
        models_endpoint_supported=True,
        models=tuple(discovered),
        total_discovered=total_discovered,
        filtered_free_only=free_only,
        warnings=tuple(warnings),
    )
