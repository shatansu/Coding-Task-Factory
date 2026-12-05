"""Shared pytest fixtures and test doubles for Coding Task Factory unit tests."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest

from task_factory.command_runner import CommandResult
from task_factory.command_runner import CommandRunner
from task_factory.config import ExecutionBackend


@dataclass
class GitRepoHandle:
    """Helper handle pointing to a temporary Git repository created for tests."""

    path: Path
    head_commit: str
    tag: str


def _run_git(repo_dir: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


@pytest.fixture()
def temp_git_repo(tmp_path: Path) -> GitRepoHandle:
    """Create a self-contained, clean Git repository with pyproject.toml and a tag."""
    repo_dir = tmp_path / "sample-repo"
    repo_dir.mkdir(parents=True)

    _run_git(repo_dir, "init", "-b", "main")
    _run_git(repo_dir, "config", "user.name", "Task Factory Test")
    _run_git(repo_dir, "config", "user.email", "test@example.com")

    pyproject = repo_dir / "pyproject.toml"
    pyproject.write_text(
        '[project]\n'
        'name = "sample-cli"\n'
        'version = "8.5.1"\n'
        'requires-python = ">=3.10"\n\n'
        '[tool.pytest.ini_options]\n'
        'testpaths = ["tests"]\n'
        'filterwarnings = ["error"]\n'
        'markers = ["stress: high-iteration stress tests"]\n'
        'addopts = "-m \'not stress\'"\n',
        encoding="utf-8",
    )
    (repo_dir / "src").mkdir()
    (repo_dir / "src" / "__init__.py").write_text("", encoding="utf-8")

    _run_git(repo_dir, "add", ".")
    _run_git(repo_dir, "commit", "-m", "Initial baseline commit")
    _run_git(repo_dir, "tag", "8.5.1")
    head = _run_git(repo_dir, "rev-parse", "HEAD").lower()
    return GitRepoHandle(path=repo_dir, head_commit=head, tag="8.5.1")


class FakeCommandRunner(CommandRunner):
    """Deterministic test double for CommandRunner without spawning WSL/Docker."""

    def __init__(
        self,
        *,
        host_is_windows: bool = True,
        handler: Callable[[tuple[str, ...], Literal["local", "wsl"]], CommandResult] | None = None,
    ) -> None:
        super().__init__(host_is_windows=host_is_windows)
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        self._handler = handler

    def run_local(
        self,
        args: Sequence[str],
        *,
        cwd: Path | None = None,
        timeout: int = 120,
        check: bool = False,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        cmd = tuple(args)
        self.calls.append(("local", cmd))
        if self._handler is not None:
            return self._handler(cmd, "local")
        return CommandResult(args=cmd, returncode=0, stdout="", stderr="", duration_ms=1.0, backend="local")

    def run_wsl(
        self,
        args: Sequence[str],
        *,
        distro: str = "Ubuntu",
        cwd: str | Path | None = None,
        timeout: int = 120,
        check: bool = False,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        cmd = tuple(args)
        self.calls.append(("wsl", cmd))
        if self._handler is not None:
            return self._handler(cmd, "wsl")
        return CommandResult(args=cmd, returncode=0, stdout="", stderr="", duration_ms=1.0, backend="wsl")

    def run_linux(
        self,
        args: Sequence[str],
        *,
        backend: ExecutionBackend = "auto",
        distro: str = "Ubuntu",
        cwd: str | Path | None = None,
        timeout: int = 120,
        check: bool = False,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        effective = self.resolve_backend(backend)
        if effective == "wsl":
            return self.run_wsl(args, distro=distro, cwd=cwd, timeout=timeout, check=check, env=env)
        return self.run_local(args, cwd=Path(cwd) if cwd else None, timeout=timeout, check=check, env=env)
