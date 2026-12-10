"""Shared safe HTTP transport helpers, redirect protection, and parameter-error detection."""

from __future__ import annotations

import re
from typing import Any, Literal
import urllib.error
import urllib.request

UnsupportedParamName = Literal[
    "response_format",
    "temperature",
    "max_tokens",
    "max_completion_tokens",
]


class NoAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects to prevent leaking Authorization or x-goog-api-key headers."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        if fp is not None and hasattr(fp, "close"):
            try:
                fp.close()
            except Exception:
                pass
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) blocked to prevent credential leakage.",
            headers,
            None,
        )


def safe_urlopen(request: urllib.request.Request, *, timeout: int | float) -> Any:
    """Open an HTTP request with redirect blocking enabled to safeguard API credentials."""
    opener = urllib.request.build_opener(NoAuthRedirectHandler())
    return opener.open(request, timeout=timeout)


def parse_retry_after(headers: Any) -> float | None:
    """Parse positive numeric Retry-After header values safely."""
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


_RESPONSE_FORMAT_RE = re.compile(
    r"(response_format|responsemimetype|response_mime_type|json_object|json mode).{0,80}"
    r"(not supported|unsupported|not enabled|invalid parameter|unrecognized|unknown)|"
    r"(unsupported|invalid|unknown|unrecognized).{0,40}(response_format|responsemimetype|response_mime_type)",
    flags=re.IGNORECASE | re.DOTALL,
)
_TEMPERATURE_RE = re.compile(
    r"(temperature).{0,80}(not supported|unsupported|only supports|default value|not allowed|unknown)|"
    r"(unsupported|invalid|unknown|unrecognized).{0,40}(temperature)",
    flags=re.IGNORECASE | re.DOTALL,
)
_MAX_TOKENS_RE = re.compile(
    r"(max_tokens|maxoutputtokens).{0,80}(not supported|unsupported|invalid|use ['\"]?max_completion_tokens['\"]?|unknown|unrecognized)|"
    r"(unsupported|invalid|unknown|unrecognized).{0,30}(max_tokens|maxoutputtokens)",
    flags=re.IGNORECASE | re.DOTALL,
)
_MAX_COMPLETION_RE = re.compile(
    r"(max_completion_tokens).{0,60}(not supported|unsupported|invalid|unknown|unrecognized)|"
    r"(unsupported|invalid|unknown|unrecognized)\s+(?:parameter|field)?[:\s]*['\"]?max_completion_tokens['\"]?",
    flags=re.IGNORECASE | re.DOTALL,
)


def detect_unsupported_parameter(
    *,
    status_code: int | None,
    message: str,
) -> UnsupportedParamName | None:
    """Identify unsupported optional parameters from HTTP 400 / bad-request error responses."""
    if status_code not in (400, 422):
        return None
    text = message or ""
    if _RESPONSE_FORMAT_RE.search(text):
        return "response_format"
    if _MAX_TOKENS_RE.search(text):
        return "max_tokens"
    if _MAX_COMPLETION_RE.search(text):
        return "max_completion_tokens"
    if _TEMPERATURE_RE.search(text):
        return "temperature"
    return None
