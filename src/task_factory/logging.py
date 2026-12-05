"""Structured logging setup and secret-safe contextual formatting."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any
from typing import Literal
from typing import TextIO

LogFormat = Literal["console", "json"]

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(api[_-]?key|token|secret|password|passwd|authorization|credential|private[_-]?key)",
    re.IGNORECASE,
)

ROOT_LOGGER_NAME = "task_factory"


def redact_sensitive_data(value: Any, *, key_name: str | None = None) -> Any:
    """Recursively mask sensitive credential values inside mappings and lists."""
    if key_name and _SENSITIVE_KEY_PATTERN.search(key_name):
        if value in (None, ""):
            return ""
        return "***REDACTED***"

    if isinstance(value, dict):
        return {
            str(k): redact_sensitive_data(v, key_name=str(k))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_data(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _extract_context(record: logging.LogRecord) -> dict[str, Any]:
    """Collect custom structured fields attached to a LogRecord."""
    context: dict[str, Any] = {}
    explicit_context = getattr(record, "context", None)
    if isinstance(explicit_context, dict):
        context.update(explicit_context)

    for key, val in record.__dict__.items():
        if key in _STANDARD_RECORD_ATTRS or key in ("event", "context"):
            continue
        if key.startswith("_"):
            continue
        context[key] = val

    return redact_sensitive_data(context)


class StructuredFormatter(logging.Formatter):
    """Formats log records as either compact single-line JSON or readable console lines."""

    def __init__(self, log_format: LogFormat = "console") -> None:
        super().__init__()
        self.log_format = log_format

    def format(self, record: logging.LogRecord) -> str:
        timestamp = (
            datetime.fromtimestamp(record.created, tz=timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        message = record.getMessage()
        event = getattr(record, "event", None)
        context = _extract_context(record)
        exc_text = self.formatException(record.exc_info) if record.exc_info else None

        if self.log_format == "json":
            payload: dict[str, Any] = {
                "timestamp": timestamp,
                "level": record.levelname,
                "logger": record.name,
                "message": message,
            }
            if event:
                payload["event"] = event
            if context:
                payload["context"] = context
            if exc_text:
                payload["exception"] = exc_text
            return json.dumps(payload, default=str, ensure_ascii=False)

        prefix = f"{timestamp} | {record.levelname:<7} | {record.name}"
        event_tag = f"[{event}] " if event else ""
        line = f"{prefix} | {event_tag}{message}"
        if context:
            pairs = " ".join(f"{k}={_format_console_value(v)}" for k, v in context.items())
            line = f"{line} | {pairs}"
        if exc_text:
            line = f"{line}\n{exc_text}"
        return line


def _format_console_value(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, default=str, ensure_ascii=False)
    text = str(value)
    if any(ch.isspace() for ch in text):
        return json.dumps(text, ensure_ascii=False)
    return text


def configure_logging(
    *,
    level: str = "INFO",
    log_format: LogFormat = "console",
    log_file: Path | None = None,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure the root `task_factory` logger cleanly without duplicating handlers."""
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unsupported log level: {level!r}")

    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.setLevel(numeric_level)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = StructuredFormatter(log_format=log_format)

    console_handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(StructuredFormatter(log_format="json"))
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger namespaced under `task_factory`."""
    if name == ROOT_LOGGER_NAME or name.startswith(f"{ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    message: str,
    **context: Any,
) -> None:
    """Emit a structured log record with an explicit event name and context fields."""
    logger.log(level, message, extra={"event": event, "context": context})
