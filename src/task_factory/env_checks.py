"""Environment verification for Python, Git, WSL, Docker, Harbor, and Linux tools."""

from __future__ import annotations

import logging
import re
import shlex
import sys
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Literal

from task_factory.command_runner import CommandRunner
from task_factory.config import FactoryConfig
from task_factory.config import parse_version_tuple
from task_factory.errors import EnvironmentVerificationError
from task_factory.logging import get_logger
from task_factory.logging import log_event

logger = get_logger("env_checks")

CheckStatus = Literal["pass", "warn", "fail"]
_SEMVER_EXTRACT_RE = re.compile(r"(\d+\.\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class EnvironmentCheckResult:
    """Result for a single environment dependency check."""

    name: str
    status: CheckStatus
    available: bool
    version: str | None
    executable: str | None
    backend: Literal["local", "wsl"]
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize check result to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "status": self.status,
            "available": self.available,
            "version": self.version,
            "executable": self.executable,
            "backend": self.backend,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class EnvironmentReport:
    """Aggregated readiness report across host and Linux/WSL toolchains."""

    backend: Literal["wsl", "native"]
    wsl_distro: str | None
    checks: tuple[EnvironmentCheckResult, ...]
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize environment report to a JSON-compatible dictionary."""
        return {
            "backend": self.backend,
            "wsl_distro": self.wsl_distro,
            "ok": self.ok,
            "checks": [check.to_dict() for check in self.checks],
        }


def extract_version(text: str) -> str | None:
    """Extract the first numeric version token (major.minor[.patch]) from CLI output."""
    match = _SEMVER_EXTRACT_RE.search(text)
    return match.group(1) if match else None


def verify_environment(
    config: FactoryConfig,
    *,
    runner: CommandRunner | None = None,
) -> EnvironmentReport:
    """Probe Python, Git, WSL (if applicable), Docker, Harbor, and Linux system tools."""
    cmd_runner = runner or CommandRunner()
    env_cfg = config.environment
    effective_backend = cmd_runner.resolve_backend(env_cfg.execution_backend)
    distro = env_cfg.wsl_distro if effective_backend == "wsl" else None

    log_event(
        logger,
        logging.INFO,
        "env_verify_start",
        "Verifying runtime toolchain",
        backend=effective_backend,
        wsl_distro=distro,
    )

    checks: list[EnvironmentCheckResult] = [
        _check_host_python(env_cfg.python_min_version),
        _check_host_git(cmd_runner, env_cfg.command_timeout_seconds),
    ]

    linux_ready = True
    if effective_backend == "wsl":
        wsl_check = _check_wsl_distro(
            cmd_runner,
            distro=env_cfg.wsl_distro,
            timeout=env_cfg.command_timeout_seconds,
        )
        checks.append(wsl_check)
        linux_ready = wsl_check.status != "fail"

    if linux_ready:
        checks.append(
            _check_linux_python(
                cmd_runner,
                backend=effective_backend,
                distro=env_cfg.wsl_distro,
                timeout=env_cfg.command_timeout_seconds,
            )
        )
        if effective_backend == "wsl":
            checks.append(
                _check_linux_git(
                    cmd_runner,
                    distro=env_cfg.wsl_distro,
                    timeout=env_cfg.command_timeout_seconds,
                )
            )
        checks.append(
            _check_docker(
                cmd_runner,
                backend=effective_backend,
                distro=env_cfg.wsl_distro,
                timeout=env_cfg.command_timeout_seconds,
            )
        )
        checks.append(
            _check_harbor(
                cmd_runner,
                backend=effective_backend,
                distro=env_cfg.wsl_distro,
                harbor_executable=env_cfg.harbor_executable,
                min_version=env_cfg.harbor_min_version,
                max_version_exclusive=env_cfg.harbor_max_version_exclusive,
                timeout=env_cfg.command_timeout_seconds,
            )
        )
        for tool_name in env_cfg.required_system_tools:
            checks.append(
                _check_linux_system_tool(
                    cmd_runner,
                    tool_name=tool_name,
                    backend=effective_backend,
                    distro=env_cfg.wsl_distro,
                    timeout=env_cfg.command_timeout_seconds,
                )
            )
    else:
        skipped_backend: Literal["local", "wsl"] = "wsl"
        for name in ("python_linux", "git_linux", "docker", "harbor"):
            checks.append(
                EnvironmentCheckResult(
                    name=name,
                    status="fail",
                    available=False,
                    version=None,
                    executable=None,
                    backend=skipped_backend,
                    message=f"Skipped because WSL distro {env_cfg.wsl_distro!r} is unavailable.",
                )
            )
        for tool_name in env_cfg.required_system_tools:
            checks.append(
                EnvironmentCheckResult(
                    name=f"system_tool:{tool_name}",
                    status="fail",
                    available=False,
                    version=None,
                    executable=None,
                    backend=skipped_backend,
                    message=f"Skipped because WSL distro {env_cfg.wsl_distro!r} is unavailable.",
                )
            )

    ok = all(item.status != "fail" for item in checks)
    report = EnvironmentReport(
        backend=effective_backend,
        wsl_distro=distro,
        checks=tuple(checks),
        ok=ok,
    )
    log_event(
        logger,
        logging.INFO if ok else logging.ERROR,
        "env_verify_complete",
        "Environment verification finished",
        ok=ok,
        backend=effective_backend,
        passed=sum(1 for item in checks if item.status == "pass"),
        warned=sum(1 for item in checks if item.status == "warn"),
        failed=sum(1 for item in checks if item.status == "fail"),
    )
    return report


def assert_environment_verified(
    config: FactoryConfig,
    *,
    runner: CommandRunner | None = None,
) -> EnvironmentReport:
    """Verify runtime environment and raise `EnvironmentVerificationError` if any check fails."""
    report = verify_environment(config, runner=runner)
    if not report.ok:
        failing = [item.name for item in report.checks if item.status == "fail"]
        raise EnvironmentVerificationError(
            f"Environment checks failed: {', '.join(failing)}",
            code="ENV_TOOLCHAIN_INCOMPLETE",
            details=report.to_dict(),
            hint="Run `task-factory verify-env` to inspect failing components and remediation steps.",
        )
    return report


def _check_host_python(min_version: str) -> EnvironmentCheckResult:
    actual = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    ok = parse_version_tuple(actual) >= parse_version_tuple(min_version)
    return EnvironmentCheckResult(
        name="python_host",
        status="pass" if ok else "fail",
        available=True,
        version=actual,
        executable=sys.executable,
        backend="local",
        message=(
            f"Host Python {actual} meets minimum {min_version}."
            if ok
            else f"Host Python {actual} is below required minimum {min_version}."
        ),
        details={"min_version": min_version},
    )


def _check_host_git(runner: CommandRunner, timeout: int) -> EnvironmentCheckResult:
    res = runner.run_local(["git", "--version"], timeout=timeout)
    version = extract_version(res.stdout) if res.succeeded else None
    if res.succeeded and version:
        return EnvironmentCheckResult(
            name="git_host",
            status="pass",
            available=True,
            version=version,
            executable="git",
            backend="local",
            message=f"Host Git {version} is available.",
        )
    return EnvironmentCheckResult(
        name="git_host",
        status="fail",
        available=False,
        version=None,
        executable="git",
        backend="local",
        message=f"Host Git check failed: {res.stderr.strip() or res.stdout.strip()}",
    )


def _check_wsl_distro(
    runner: CommandRunner,
    *,
    distro: str,
    timeout: int,
) -> EnvironmentCheckResult:
    res = runner.run_local(["wsl", "-l", "-q"], timeout=timeout, env={"WSL_UTF8": "1"})
    if not res.succeeded:
        return EnvironmentCheckResult(
            name="wsl",
            status="fail",
            available=False,
            version=None,
            executable="wsl",
            backend="local",
            message=f"WSL enumeration failed: {res.stderr.strip() or res.stdout.strip()}",
            details={"expected_distro": distro},
        )

    distros = [line.replace("\x00", "").strip() for line in res.stdout.splitlines() if line.strip()]
    found = distro in distros
    if not found:
        return EnvironmentCheckResult(
            name="wsl",
            status="fail",
            available=False,
            version=None,
            executable="wsl",
            backend="local",
            message=f"WSL distro {distro!r} not found. Installed: {distros}",
            details={"expected_distro": distro, "installed_distros": distros},
        )

    probe = runner.run_wsl(["uname", "-m"], distro=distro, timeout=timeout)
    arch = probe.stdout.strip() if probe.succeeded else None
    if not probe.succeeded:
        return EnvironmentCheckResult(
            name="wsl",
            status="fail",
            available=False,
            version=None,
            executable="wsl",
            backend="wsl",
            message=f"WSL distro {distro!r} is registered but unreachable: {probe.stderr.strip()}",
            details={"expected_distro": distro, "installed_distros": distros},
        )

    return EnvironmentCheckResult(
        name="wsl",
        status="pass",
        available=True,
        version=arch,
        executable="wsl",
        backend="wsl",
        message=f"WSL distro {distro!r} is reachable (arch={arch}).",
        details={"expected_distro": distro, "installed_distros": distros, "arch": arch},
    )


def _check_linux_python(
    runner: CommandRunner,
    *,
    backend: Literal["wsl", "native"],
    distro: str,
    timeout: int,
) -> EnvironmentCheckResult:
    res_backend: Literal["local", "wsl"] = "wsl" if backend == "wsl" else "local"
    res = runner.run_linux(
        ["sh", "-c", "command -v python3 && python3 --version"],
        backend=backend,
        distro=distro,
        timeout=timeout,
    )
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    executable = lines[0] if lines else "python3"
    version = extract_version(res.stdout)
    if res.succeeded and version:
        return EnvironmentCheckResult(
            name="python_linux",
            status="pass",
            available=True,
            version=version,
            executable=executable,
            backend=res_backend,
            message=f"Linux Python {version} available at {executable}.",
        )
    return EnvironmentCheckResult(
        name="python_linux",
        status="fail",
        available=False,
        version=None,
        executable=None,
        backend=res_backend,
        message=f"Linux python3 check failed: {res.stderr.strip() or res.stdout.strip()}",
    )


def _check_linux_git(
    runner: CommandRunner,
    *,
    distro: str,
    timeout: int,
) -> EnvironmentCheckResult:
    res = runner.run_wsl(["sh", "-c", "command -v git && git --version"], distro=distro, timeout=timeout)
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    executable = lines[0] if lines else "git"
    version = extract_version(res.stdout)
    if res.succeeded and version:
        return EnvironmentCheckResult(
            name="git_linux",
            status="pass",
            available=True,
            version=version,
            executable=executable,
            backend="wsl",
            message=f"WSL Git {version} available at {executable}.",
        )
    return EnvironmentCheckResult(
        name="git_linux",
        status="fail",
        available=False,
        version=None,
        executable=None,
        backend="wsl",
        message=f"WSL Git check failed: {res.stderr.strip() or res.stdout.strip()}",
    )


def _check_docker(
    runner: CommandRunner,
    *,
    backend: Literal["wsl", "native"],
    distro: str,
    timeout: int,
) -> EnvironmentCheckResult:
    res_backend: Literal["local", "wsl"] = "wsl" if backend == "wsl" else "local"
    cli_res = runner.run_linux(
        ["sh", "-c", "command -v docker && docker --version"],
        backend=backend,
        distro=distro,
        timeout=timeout,
    )
    lines = [line.strip() for line in cli_res.stdout.splitlines() if line.strip()]
    executable = lines[0] if lines else "docker"
    client_version = extract_version(cli_res.stdout)

    if not cli_res.succeeded or not client_version:
        return EnvironmentCheckResult(
            name="docker",
            status="fail",
            available=False,
            version=None,
            executable=None,
            backend=res_backend,
            message=f"Docker CLI unavailable: {cli_res.stderr.strip() or cli_res.stdout.strip()}",
        )

    daemon_res = runner.run_linux(
        ["docker", "info", "--format", "{{.ServerVersion}}"],
        backend=backend,
        distro=distro,
        timeout=timeout,
    )
    server_version = daemon_res.stdout.strip() if daemon_res.succeeded else None
    if not daemon_res.succeeded or not server_version:
        return EnvironmentCheckResult(
            name="docker",
            status="fail",
            available=False,
            version=client_version,
            executable=executable,
            backend=res_backend,
            message=(
                f"Docker CLI {client_version} found, but Docker daemon is unreachable: "
                f"{daemon_res.stderr.strip() or daemon_res.stdout.strip()}"
            ),
            details={"client_version": client_version, "daemon_reachable": False},
        )

    return EnvironmentCheckResult(
        name="docker",
        status="pass",
        available=True,
        version=server_version,
        executable=executable,
        backend=res_backend,
        message=f"Docker CLI {client_version} connected to daemon {server_version}.",
        details={
            "client_version": client_version,
            "server_version": server_version,
            "daemon_reachable": True,
        },
    )


def _check_harbor(
    runner: CommandRunner,
    *,
    backend: Literal["wsl", "native"],
    distro: str,
    harbor_executable: str,
    min_version: str,
    max_version_exclusive: str,
    timeout: int,
) -> EnvironmentCheckResult:
    res_backend: Literal["local", "wsl"] = "wsl" if backend == "wsl" else "local"

    if harbor_executable == "harbor":
        probe_script = (
            'if resolved=$(command -v harbor 2>/dev/null); then '
            'echo "PATH:$resolved"; '
            'else '
            'for candidate in "$HOME/venv/bin/harbor" "$HOME/.venv/bin/harbor" "$HOME/.local/bin/harbor"; do '
            'if [ -x "$candidate" ]; then echo "FALLBACK:$candidate"; exit 0; fi; '
            'done; '
            'exit 1; '
            'fi'
        )
        probe_res = runner.run_linux(
            ["sh", "-c", probe_script],
            backend=backend,
            distro=distro,
            timeout=timeout,
        )
    else:
        quoted = shlex.quote(harbor_executable)
        probe_script = (
            f'if resolved=$(command -v {quoted} 2>/dev/null); then '
            'echo "CONFIGURED:$resolved"; '
            f'elif [ -x {quoted} ]; then '
            f'echo "CONFIGURED:{harbor_executable}"; '
            'else exit 1; fi'
        )
        probe_res = runner.run_linux(
            ["sh", "-c", probe_script],
            backend=backend,
            distro=distro,
            timeout=timeout,
        )

    if not probe_res.succeeded or ":" not in probe_res.stdout:
        return EnvironmentCheckResult(
            name="harbor",
            status="fail",
            available=False,
            version=None,
            executable=None,
            backend=res_backend,
            message=(
                f"Harbor executable {harbor_executable!r} was not found in {res_backend} "
                "environment (checked PATH and standard user virtualenvs)."
            ),
            details={"configured_executable": harbor_executable},
        )

    discovery_mode, resolved_path = probe_res.stdout.strip().splitlines()[0].split(":", 1)
    ver_res = runner.run_linux(
        [resolved_path, "--version"],
        backend=backend,
        distro=distro,
        timeout=timeout,
    )
    version = extract_version(ver_res.stdout or ver_res.stderr) if ver_res.succeeded else None
    if not ver_res.succeeded or not version:
        return EnvironmentCheckResult(
            name="harbor",
            status="fail",
            available=False,
            version=None,
            executable=resolved_path,
            backend=res_backend,
            message=(
                f"Harbor found at {resolved_path}, but `--version` failed: "
                f"{ver_res.stderr.strip() or ver_res.stdout.strip()}"
            ),
            details={"discovery_mode": discovery_mode},
        )

    parsed_ver = parse_version_tuple(version)
    in_range = (
        parse_version_tuple(min_version) <= parsed_ver < parse_version_tuple(max_version_exclusive)
    )
    if not in_range:
        return EnvironmentCheckResult(
            name="harbor",
            status="fail",
            available=True,
            version=version,
            executable=resolved_path,
            backend=res_backend,
            message=(
                f"Harbor {version} at {resolved_path} is outside supported range "
                f"[{min_version}, {max_version_exclusive})."
            ),
            details={
                "discovery_mode": discovery_mode,
                "min_version": min_version,
                "max_version_exclusive": max_version_exclusive,
            },
        )

    return EnvironmentCheckResult(
        name="harbor",
        status="pass",
        available=True,
        version=version,
        executable=resolved_path,
        backend=res_backend,
        message=f"Harbor {version} verified at {resolved_path}.",
        details={
            "discovery_mode": discovery_mode,
            "discovered_via_fallback": discovery_mode == "FALLBACK",
            "min_version": min_version,
            "max_version_exclusive": max_version_exclusive,
        },
    )


def _check_linux_system_tool(
    runner: CommandRunner,
    *,
    tool_name: str,
    backend: Literal["wsl", "native"],
    distro: str,
    timeout: int,
) -> EnvironmentCheckResult:
    res_backend: Literal["local", "wsl"] = "wsl" if backend == "wsl" else "local"
    res = runner.run_linux(
        ["sh", "-c", 'command -v "$1"', "sh", tool_name],
        backend=backend,
        distro=distro,
        timeout=timeout,
    )
    resolved = res.stdout.strip() if res.succeeded else None
    if res.succeeded and resolved:
        return EnvironmentCheckResult(
            name=f"system_tool:{tool_name}",
            status="pass",
            available=True,
            version=None,
            executable=resolved,
            backend=res_backend,
            message=f"Required system tool {tool_name!r} found at {resolved}.",
        )
    return EnvironmentCheckResult(
        name=f"system_tool:{tool_name}",
        status="fail",
        available=False,
        version=None,
        executable=None,
        backend=res_backend,
        message=f"Required system tool {tool_name!r} not found in {res_backend} environment.",
    )
