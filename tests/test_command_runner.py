"""Unit tests for Windows-to-WSL path translation and CommandRunner."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from task_factory.command_runner import CommandRunner
from task_factory.command_runner import windows_path_to_wsl
from task_factory.errors import CommandExecutionError
from task_factory.errors import ConfigurationError


def test_windows_path_to_wsl_translations() -> None:
    assert (
        windows_path_to_wsl(r"D:\HACKATHONS\innodata ai hackathon\pallets click repo\click")
        == "/mnt/d/HACKATHONS/innodata ai hackathon/pallets click repo/click"
    )
    assert windows_path_to_wsl("C:/Users/dev/project") == "/mnt/c/Users/dev/project"
    assert windows_path_to_wsl(r"D:\\") == "/mnt/d"
    assert (
        windows_path_to_wsl(r"\\wsl.localhost\Ubuntu\home\shatansu\venv")
        == "/home/shatansu/venv"
    )
    assert windows_path_to_wsl(r"\\wsl$\Ubuntu\tmp\work") == "/tmp/work"
    assert windows_path_to_wsl("/mnt/d/already/posix") == "/mnt/d/already/posix"


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "D:relative_without_slash",
        r"\\fileserver\share\repo",
        "relative/path",
    ],
)
def test_windows_path_to_wsl_rejects_invalid_paths(bad_path: str) -> None:
    with pytest.raises(ConfigurationError):
        windows_path_to_wsl(bad_path)


def test_resolve_backend_auto_depends_on_host_os() -> None:
    win_runner = CommandRunner(host_is_windows=True)
    linux_runner = CommandRunner(host_is_windows=False)

    assert win_runner.resolve_backend("auto") == "wsl"
    assert win_runner.resolve_backend("native") == "native"
    assert linux_runner.resolve_backend("auto") == "native"
    assert linux_runner.resolve_backend("wsl") == "wsl"


def test_run_local_handles_success_missing_binary_and_check_errors() -> None:
    runner = CommandRunner()
    ok_res = runner.run_local([sys.executable, "-c", "print('hello')"])
    assert ok_res.succeeded
    assert ok_res.stdout.strip() == "hello"

    missing_res = runner.run_local(["nonexistent-binary-xyz-12345"], check=False)
    assert not missing_res.succeeded
    assert missing_res.returncode == 127

    with pytest.raises(CommandExecutionError) as exc_info:
        runner.run_local([sys.executable, "-c", "import sys; sys.exit(7)"], check=True)
    assert exc_info.value.returncode == 7


def test_run_local_timeout_raises_command_execution_error() -> None:
    runner = CommandRunner()
    with pytest.raises(CommandExecutionError) as exc_info:
        runner.run_local(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            timeout=1,
            check=True,
        )
    assert exc_info.value.timed_out is True
    assert exc_info.value.code == "COMMAND_TIMEOUT"


def test_run_wsl_constructs_expected_wsl_command(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    runner = CommandRunner(host_is_windows=True)
    res = runner.run_wsl(
        ["harbor", "--version"],
        distro="Ubuntu",
        cwd=r"D:\work\repo",
    )
    assert res.succeeded
    assert captured["cmd"] == [
        "wsl",
        "-d",
        "Ubuntu",
        "--cd",
        "/mnt/d/work/repo",
        "--exec",
        "harbor",
        "--version",
    ]
    env_dict = captured["env"]
    assert isinstance(env_dict, dict)
    assert env_dict["WSL_UTF8"] == "1"
