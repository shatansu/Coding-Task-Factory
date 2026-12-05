"""Unit tests for structured error hierarchy and structured logging."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

from task_factory.errors import CommandExecutionError
from task_factory.errors import ConfigurationError
from task_factory.errors import TaskFactoryError
from task_factory.logging import configure_logging
from task_factory.logging import get_logger
from task_factory.logging import log_event
from task_factory.logging import redact_sensitive_data


def test_error_serialization_and_command_error_fields() -> None:
    err = ConfigurationError(
        "Bad config value",
        code="CONFIG_BAD",
        details={"field": "repo_path"},
        hint="Pass --repo-path",
    )
    payload = err.to_dict()
    assert payload == {
        "error_type": "ConfigurationError",
        "code": "CONFIG_BAD",
        "message": "Bad config value",
        "details": {"field": "repo_path"},
        "hint": "Pass --repo-path",
    }
    assert "[CONFIG_BAD]" in str(err)
    assert "Hint: Pass --repo-path" in str(err)

    cmd_err = CommandExecutionError(
        "Timed out",
        command=["docker", "info"],
        returncode=124,
        stderr="daemon hanging",
        timed_out=True,
    )
    assert cmd_err.code == "COMMAND_TIMEOUT"
    assert cmd_err.exit_code == 5
    assert cmd_err.to_dict()["details"]["timed_out"] is True
    assert isinstance(cmd_err, TaskFactoryError)


def test_redact_sensitive_data_masks_credentials_only() -> None:
    raw = {
        "openai_api_key": "sk-secret-value",
        "empty_token": "",
        "nested": {"auth_token": "tok-123", "repo": "/tmp/click"},
    }
    redacted = redact_sensitive_data(raw)
    assert redacted["openai_api_key"] == "***REDACTED***"
    assert redacted["empty_token"] == ""
    assert redacted["nested"]["auth_token"] == "***REDACTED***"
    assert redacted["nested"]["repo"] == "/tmp/click"


def test_structured_json_logging_and_file_handler(tmp_path: Path) -> None:
    stream = io.StringIO()
    log_file = tmp_path / "logs" / "factory.jsonl"

    configure_logging(level="DEBUG", log_format="json", log_file=log_file, stream=stream)
    # Reconfiguring should replace handlers rather than duplicating records.
    configure_logging(level="INFO", log_format="json", log_file=log_file, stream=stream)

    logger = get_logger("tests.logging")
    log_event(
        logger,
        logging.INFO,
        "test_event",
        "Checking structured output",
        repo_path=Path("/tmp/click"),
        api_key="super-secret",
    )

    lines = stream.getvalue().strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["level"] == "INFO"
    assert record["event"] == "test_event"
    assert record["context"]["repo_path"] == str(Path("/tmp/click"))
    assert record["context"]["api_key"] == "***REDACTED***"

    file_lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(file_lines) == 1
    assert json.loads(file_lines[0])["event"] == "test_event"

    # Cleanly close file handlers before tmp_path teardown on Windows.
    configure_logging(level="WARNING", log_format="console", stream=io.StringIO())


def test_structured_console_logging_format() -> None:
    stream = io.StringIO()
    configure_logging(level="INFO", log_format="console", stream=stream)
    logger = get_logger("tests.console")
    log_event(logger, logging.INFO, "verify_ok", "Verified baseline", commit="abc123")

    output = stream.getvalue().strip()
    assert "[verify_ok]" in output
    assert "Verified baseline" in output
    assert "commit=abc123" in output
