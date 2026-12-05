"""Unified local and Ubuntu WSL subprocess runner and path translator."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from task_factory.config import ExecutionBackend
from task_factory.errors import CommandExecutionError
from task_factory.errors import ConfigurationError
from task_factory.logging import get_logger
from task_factory.logging import log_event

logger = get_logger("command_runner")

_WIN_DRIVE_ABS_RE = re.compile(r"^([A-Za-z]):(?:[\\/](.*))?$")
_WSL_UNC_RE = re.compile(r"^\\\\(?:wsl\.localhost|wsl\$)\\[^\\]+(.*)$", re.IGNORECASE)


@dataclass(frozen=True)
class CommandResult:
    """Captured result from executing a local or WSL subprocess command."""

    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_ms: float
    backend: Literal["local", "wsl"]
    timed_out: bool = False

    @property
    def succeeded(self) -> bool:
        """Return True when the process exited 0 without timing out."""
        return self.returncode == 0 and not self.timed_out


def windows_path_to_wsl(path: str | Path) -> str:
    """Convert a Windows drive or WSL UNC path to a POSIX path inside WSL.

    Examples:
        `D:\\HACKATHONS\\click` -> `/mnt/d/HACKATHONS/click`
        `\\\\wsl.localhost\\Ubuntu\\home\\user` -> `/home/user`
        `/mnt/d/click` -> `/mnt/d/click`
    """
    raw = str(path).strip()
    if not raw:
        raise ConfigurationError(
            "Cannot convert an empty path to a WSL path.",
            code="PATH_TRANSLATION_ERROR",
        )

    unc_match = _WSL_UNC_RE.match(raw)
    if unc_match:
        subpath = unc_match.group(1).replace("\\", "/")
        return subpath if subpath.startswith("/") else f"/{subpath}"

    if raw.startswith("\\\\"):
        raise ConfigurationError(
            f"Unsupported UNC network path for WSL translation: {raw!r}",
            code="PATH_TRANSLATION_ERROR",
            details={"path": raw},
        )

    drive_match = _WIN_DRIVE_ABS_RE.match(raw)
    if drive_match:
        # Reject relative drive-letter paths like "D:foo" (missing slash after colon).
        if len(raw) > 2 and raw[2] not in ("\\", "/"):
            raise ConfigurationError(
                f"Drive-relative Windows path cannot be translated to WSL: {raw!r}",
                code="PATH_TRANSLATION_ERROR",
                details={"path": raw},
                hint="Pass an absolute Windows path like 'D:\\\\repo'.",
            )
        drive = drive_match.group(1).lower()
        rest = (drive_match.group(2) or "").replace("\\", "/").lstrip("/")
        return f"/mnt/{drive}/{rest}" if rest else f"/mnt/{drive}"

    if raw.startswith("/"):
        return raw

    raise ConfigurationError(
        f"Expected an absolute Windows or POSIX path for WSL translation: {raw!r}",
        code="PATH_TRANSLATION_ERROR",
        details={"path": raw},
    )


class CommandRunner:
    """Executes subprocesses locally or inside Ubuntu WSL with structured logging."""

    def __init__(self, *, host_is_windows: bool | None = None) -> None:
        self._host_is_windows = (os.name == "nt") if host_is_windows is None else host_is_windows

    @property
    def host_is_windows(self) -> bool:
        """Return True when running on a Windows host."""
        return self._host_is_windows

    def resolve_backend(self, configured: ExecutionBackend) -> Literal["wsl", "native"]:
        """Resolve `'auto'` into `'wsl'` on Windows or `'native'` on POSIX hosts."""
        if configured == "auto":
            return "wsl" if self._host_is_windows else "native"
        if configured == "wsl" and not self._host_is_windows:
            return "wsl"
        return configured

    def run_local(
        self,
        args: Sequence[str],
        *,
        cwd: Path | None = None,
        timeout: int = 120,
        check: bool = False,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        """Execute a command directly on the host OS."""
        return self._execute(
            tuple(args),
            backend="local",
            cwd=str(cwd) if cwd is not None else None,
            timeout=timeout,
            check=check,
            env=env,
        )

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
        """Execute a command inside a WSL distribution."""
        if not args:
            raise ValueError("WSL command arguments must not be empty.")

        wsl_cmd: list[str] = ["wsl", "-d", distro]
        if cwd is not None:
            wsl_cwd = windows_path_to_wsl(cwd)
            wsl_cmd.extend(["--cd", wsl_cwd])
        # Use `--exec` so WSL executes the binary directly without outer bash shell expansion.
        wsl_cmd.append("--exec")
        wsl_cmd.extend(args)

        merged_env = {"WSL_UTF8": "1"}
        if env:
            merged_env.update(env)

        return self._execute(
            tuple(wsl_cmd),
            backend="wsl",
            cwd=None,
            timeout=timeout,
            check=check,
            env=merged_env,
        )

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
        """Execute a Linux-target command via WSL on Windows or natively on Linux."""
        effective = self.resolve_backend(backend)
        if effective == "wsl":
            return self.run_wsl(
                args,
                distro=distro,
                cwd=cwd,
                timeout=timeout,
                check=check,
                env=env,
            )
        local_cwd = Path(cwd) if cwd is not None else None
        return self.run_local(
            args,
            cwd=local_cwd,
            timeout=timeout,
            check=check,
            env=env,
        )

    def _execute(
        self,
        cmd: tuple[str, ...],
        *,
        backend: Literal["local", "wsl"],
        cwd: str | None,
        timeout: int,
        check: bool,
        env: Mapping[str, str] | None,
    ) -> CommandResult:
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)

        start = time.perf_counter()
        log_event(
            logger,
            logging.DEBUG,
            "command_start",
            "Executing subprocess",
            backend=backend,
            command=list(cmd),
            cwd=cwd,
            timeout=timeout,
        )

        try:
            completed = subprocess.run(
                list(cmd),
                cwd=cwd,
                env=merged_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            result = CommandResult(
                args=cmd,
                returncode=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
                duration_ms=round(elapsed_ms, 2),
                backend=backend,
                timed_out=False,
            )
        except FileNotFoundError as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            result = CommandResult(
                args=cmd,
                returncode=127,
                stdout="",
                stderr=f"Executable not found: {cmd[0]} ({exc})",
                duration_ms=round(elapsed_ms, 2),
                backend=backend,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            stdout = _coerce_text(exc.stdout)
            stderr = _coerce_text(exc.stderr)
            result = CommandResult(
                args=cmd,
                returncode=124,
                stdout=stdout,
                stderr=stderr or f"Command timed out after {timeout}s.",
                duration_ms=round(elapsed_ms, 2),
                backend=backend,
                timed_out=True,
            )

        log_event(
            logger,
            logging.DEBUG,
            "command_finish",
            "Subprocess completed",
            backend=backend,
            returncode=result.returncode,
            timed_out=result.timed_out,
            duration_ms=result.duration_ms,
        )

        if check and not result.succeeded:
            if result.timed_out:
                raise CommandExecutionError(
                    f"Command timed out after {timeout}s: {' '.join(cmd)}",
                    command=cmd,
                    returncode=result.returncode,
                    stdout=result.stdout,
                    stderr=result.stderr,
                    timed_out=True,
                )
            raise CommandExecutionError(
                f"Command failed with exit code {result.returncode}: {' '.join(cmd)}",
                command=cmd,
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
                timed_out=False,
            )

        return result


def _coerce_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value
