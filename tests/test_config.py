"""Unit tests for typed configuration models, validation, and loaders."""

from __future__ import annotations

from pathlib import Path

import pytest

from task_factory.config import DEFAULT_BASE_COMMIT
from task_factory.config import FactoryConfig
from task_factory.config import LoggingConfig
from task_factory.config import RepositoryConfig
from task_factory.config import RuntimeEnvironmentConfig
from task_factory.config import WorkspaceConfig
from task_factory.config import load_config
from task_factory.config import parse_env_file
from task_factory.config import parse_version_tuple
from task_factory.errors import ConfigurationError


def test_default_factory_config_values() -> None:
    cfg = FactoryConfig()
    assert cfg.repository.expected_base_commit == DEFAULT_BASE_COMMIT
    assert cfg.repository.expected_version == "8.5.1"
    assert cfg.repository.preserve_repo_pytest_config is True
    assert cfg.environment.execution_backend == "auto"
    assert cfg.environment.wsl_distro == "Ubuntu"
    assert cfg.environment.required_system_tools == ("less",)
    assert cfg.workspace.isolation_strategy == "git_clone"
    assert cfg.logging.format == "console"


def test_parse_version_tuple() -> None:
    assert parse_version_tuple("3.13") == (3, 13, 0)
    assert parse_version_tuple("0.25.0") == (0, 25, 0)
    with pytest.raises(ConfigurationError):
        parse_version_tuple("0.25.0-beta")


def test_invalid_repository_config_raises_configuration_error() -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        RepositoryConfig(expected_base_commit="not-a-sha")
    assert exc_info.value.code == "CONFIG_INVALID_COMMIT"

    with pytest.raises(ConfigurationError):
        RepositoryConfig(path="   ")

    with pytest.raises(ConfigurationError):
        RepositoryConfig(test_runner="unittest")  # type: ignore[arg-type]


def test_invalid_runtime_and_logging_config_validation() -> None:
    with pytest.raises(ConfigurationError):
        RuntimeEnvironmentConfig(
            harbor_min_version="0.26.0",
            harbor_max_version_exclusive="0.25.0",
        )

    with pytest.raises(ConfigurationError):
        RuntimeEnvironmentConfig(command_timeout_seconds=0)

    with pytest.raises(ConfigurationError):
        RuntimeEnvironmentConfig(execution_backend="podman")  # type: ignore[arg-type]

    with pytest.raises(ConfigurationError):
        LoggingConfig(level="TRACE")  # type: ignore[arg-type]

    with pytest.raises(ConfigurationError):
        LoggingConfig(format="xml")  # type: ignore[arg-type]

    with pytest.raises(ConfigurationError) as ws_err:
        WorkspaceConfig(isolation_strategy="directory_copy")  # type: ignore[arg-type]
    assert ws_err.value.code == "CONFIG_INVALID_WORKSPACE_STRATEGY"

    with pytest.raises(ConfigurationError):
        WorkspaceConfig(isolation_strategy="symlink")  # type: ignore[arg-type]


def test_from_dict_rejects_unknown_keys_at_top_and_section_levels() -> None:
    with pytest.raises(ConfigurationError) as top_err:
        FactoryConfig.from_dict({"unexpected_field": 123})
    assert top_err.value.code == "CONFIG_UNKNOWN_KEYS"

    with pytest.raises(ConfigurationError) as sec_err:
        FactoryConfig.from_dict({"repository": {"unknown_subkey": True}})
    assert sec_err.value.code == "CONFIG_UNKNOWN_KEYS"


def test_parse_env_file_handles_quotes_exports_and_comments(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Comment line\n"
        "\n"
        "CTF_WSL_DISTRO=Ubuntu-24.04 # inline comment\n"
        'export CTF_REPO_PATH="/tmp/my repo/click"\n'
        "CTF_LOG_FORMAT='json'\n"
        "OPENAI_API_KEY=\n",
        encoding="utf-8",
    )
    parsed = parse_env_file(env_file)
    assert parsed == {
        "CTF_WSL_DISTRO": "Ubuntu-24.04",
        "CTF_REPO_PATH": "/tmp/my repo/click",
        "CTF_LOG_FORMAT": "json",
        "OPENAI_API_KEY": "",
    }


def test_parse_env_file_rejects_malformed_lines(tmp_path: Path) -> None:
    bad_env = tmp_path / ".env"
    bad_env.write_text("NOT_A_KEY_VALUE_LINE\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_info:
        parse_env_file(bad_env)
    assert exc_info.value.code == "CONFIG_ENV_SYNTAX_ERROR"


def test_load_config_precedence_and_relative_path_resolution(tmp_path: Path) -> None:
    toml_file = tmp_path / "factory.toml"
    toml_file.write_text(
        "[repository]\n"
        'path = "repos/click"\n'
        'expected_version = "8.5.1"\n'
        "[environment]\n"
        'wsl_distro = "Debian"\n'
        'required_system_tools = ["less", "git"]\n',
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CTF_WSL_DISTRO=Ubuntu-From-EnvFile\n"
        "CTF_COMMAND_TIMEOUT_SECONDS=45\n",
        encoding="utf-8",
    )

    cfg = load_config(
        config_path=toml_file,
        env_file=env_file,
        environ={"CTF_WSL_DISTRO": "Ubuntu-From-ProcessEnv"},
        overrides={"logging": {"level": "DEBUG"}},
    )

    assert cfg.repository.path == (tmp_path / "repos/click").resolve()
    assert cfg.environment.wsl_distro == "Ubuntu-From-ProcessEnv"
    assert cfg.environment.command_timeout_seconds == 45
    assert cfg.environment.required_system_tools == ("less", "git")
    assert cfg.logging.level == "DEBUG"
