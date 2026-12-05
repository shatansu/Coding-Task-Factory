"""Unit tests for Python, Git, WSL, Docker, Harbor, and Linux tool checks."""

from __future__ import annotations

from typing import Literal

import pytest

from task_factory.command_runner import CommandResult
from task_factory.config import FactoryConfig
from task_factory.config import RuntimeEnvironmentConfig
from task_factory.env_checks import assert_environment_verified
from task_factory.env_checks import verify_environment
from task_factory.errors import EnvironmentVerificationError
from tests.conftest import FakeCommandRunner


def _make_success_wsl_handler(
    *,
    harbor_version: str = "0.25.0",
    docker_daemon_ok: bool = True,
    harbor_found: bool = True,
    less_found: bool = True,
    wsl_has_distro: bool = True,
):
    def handler(cmd: tuple[str, ...], backend: Literal["local", "wsl"]) -> CommandResult:
        joined = " ".join(cmd)
        if backend == "local":
            if cmd == ("git", "--version"):
                return CommandResult(cmd, 0, "git version 2.51.2.windows.1\n", "", 1.0, "local")
            if cmd == ("wsl", "-l", "-q"):
                distros = "Ubuntu\ndocker-desktop\n" if wsl_has_distro else "docker-desktop\n"
                return CommandResult(cmd, 0, distros, "", 1.0, "local")
        else:
            if cmd == ("uname", "-m"):
                return CommandResult(cmd, 0, "x86_64\n", "", 1.0, "wsl")
            if "python3 --version" in joined:
                return CommandResult(cmd, 0, "/usr/bin/python3\nPython 3.14.4\n", "", 1.0, "wsl")
            if "git --version" in joined:
                return CommandResult(cmd, 0, "/usr/bin/git\ngit version 2.53.0\n", "", 1.0, "wsl")
            if "docker --version" in joined:
                return CommandResult(
                    cmd, 0, "/usr/bin/docker\nDocker version 29.10.1, build c48360f\n", "", 1.0, "wsl"
                )
            if cmd[:2] == ("docker", "info"):
                if docker_daemon_ok:
                    return CommandResult(cmd, 0, "29.10.1\n", "", 1.0, "wsl")
                return CommandResult(cmd, 1, "", "Cannot connect to the Docker daemon", 1.0, "wsl")
            if cmd == ("/home/user/venv/bin/harbor", "--version"):
                return CommandResult(cmd, 0, f"{harbor_version}\n", "", 1.0, "wsl")
            if "venv/bin/harbor" in joined:
                if harbor_found:
                    return CommandResult(
                        cmd, 0, "FALLBACK:/home/user/venv/bin/harbor\n", "", 1.0, "wsl"
                    )
                return CommandResult(cmd, 1, "", "", 1.0, "wsl")
            if cmd[:2] == ("sh", "-c") and "less" in cmd:
                if less_found:
                    return CommandResult(cmd, 0, "/usr/bin/less\n", "", 1.0, "wsl")
                return CommandResult(cmd, 1, "", "", 1.0, "wsl")
        return CommandResult(cmd, 1, "", f"Unexpected command: {cmd}", 1.0, backend)

    return handler


def test_verify_environment_wsl_all_passing_with_harbor_fallback() -> None:
    cfg = FactoryConfig(environment=RuntimeEnvironmentConfig(execution_backend="auto"))
    runner = FakeCommandRunner(host_is_windows=True, handler=_make_success_wsl_handler())

    report = assert_environment_verified(cfg, runner=runner)
    assert report.ok is True
    assert report.backend == "wsl"
    by_name = {item.name: item for item in report.checks}

    assert by_name["wsl"].status == "pass"
    assert by_name["docker"].version == "29.10.1"
    assert by_name["harbor"].status == "pass"
    assert by_name["harbor"].version == "0.25.0"
    assert by_name["harbor"].executable == "/home/user/venv/bin/harbor"
    assert by_name["harbor"].details["discovered_via_fallback"] is True
    assert by_name["system_tool:less"].status == "pass"


def test_verify_environment_detects_docker_daemon_down_and_bad_harbor_version() -> None:
    cfg = FactoryConfig(environment=RuntimeEnvironmentConfig(execution_backend="wsl"))

    runner_no_docker = FakeCommandRunner(
        host_is_windows=True,
        handler=_make_success_wsl_handler(docker_daemon_ok=False),
    )
    report_no_docker = verify_environment(cfg, runner=runner_no_docker)
    assert report_no_docker.ok is False
    assert {c.name: c for c in report_no_docker.checks}["docker"].status == "fail"

    runner_bad_harbor = FakeCommandRunner(
        host_is_windows=True,
        handler=_make_success_wsl_handler(harbor_version="0.26.0"),
    )
    with pytest.raises(EnvironmentVerificationError) as exc_info:
        assert_environment_verified(cfg, runner=runner_bad_harbor)
    assert "harbor" in str(exc_info.value)


def test_verify_environment_handles_missing_wsl_distro_and_missing_less() -> None:
    cfg = FactoryConfig(environment=RuntimeEnvironmentConfig(execution_backend="wsl"))

    runner_no_distro = FakeCommandRunner(
        host_is_windows=True,
        handler=_make_success_wsl_handler(wsl_has_distro=False),
    )
    report_no_distro = verify_environment(cfg, runner=runner_no_distro)
    assert report_no_distro.ok is False
    by_name = {c.name: c for c in report_no_distro.checks}
    assert by_name["wsl"].status == "fail"
    assert "Skipped" in by_name["harbor"].message

    runner_no_less = FakeCommandRunner(
        host_is_windows=True,
        handler=_make_success_wsl_handler(less_found=False),
    )
    report_no_less = verify_environment(cfg, runner=runner_no_less)
    assert report_no_less.ok is False
    assert {c.name: c for c in report_no_less.checks}["system_tool:less"].status == "fail"


def test_verify_environment_native_linux_backend() -> None:
    def native_handler(cmd: tuple[str, ...], backend: Literal["local", "wsl"]) -> CommandResult:
        assert backend == "local"
        joined = " ".join(cmd)
        if cmd == ("git", "--version"):
            return CommandResult(cmd, 0, "git version 2.47.0\n", "", 1.0, "local")
        if "python3 --version" in joined:
            return CommandResult(cmd, 0, "/usr/bin/python3\nPython 3.13.18\n", "", 1.0, "local")
        if "docker --version" in joined:
            return CommandResult(cmd, 0, "/usr/bin/docker\nDocker version 27.5.1\n", "", 1.0, "local")
        if cmd[:2] == ("docker", "info"):
            return CommandResult(cmd, 0, "27.5.1\n", "", 1.0, "local")
        if "command -v harbor" in joined:
            return CommandResult(cmd, 0, "PATH:/usr/local/bin/harbor\n", "", 1.0, "local")
        if cmd == ("/usr/local/bin/harbor", "--version"):
            return CommandResult(cmd, 0, "0.25.2\n", "", 1.0, "local")
        if "less" in cmd:
            return CommandResult(cmd, 0, "/usr/bin/less\n", "", 1.0, "local")
        return CommandResult(cmd, 1, "", "unexpected", 1.0, "local")

    cfg = FactoryConfig(environment=RuntimeEnvironmentConfig(execution_backend="auto"))
    runner = FakeCommandRunner(host_is_windows=False, handler=native_handler)
    report = verify_environment(cfg, runner=runner)

    assert report.ok is True
    assert report.backend == "native"
    assert report.wsl_distro is None
    assert {c.name: c for c in report.checks}["harbor"].version == "0.25.2"
