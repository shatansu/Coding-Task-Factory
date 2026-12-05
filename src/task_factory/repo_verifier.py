"""Read-only target repository path, commit, and pytest configuration verifier."""

from __future__ import annotations

import logging
import shlex
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from task_factory.command_runner import CommandRunner
from task_factory.config import RepositoryConfig
from task_factory.errors import RepositoryVerificationError
from task_factory.logging import get_logger
from task_factory.logging import log_event

logger = get_logger("repo_verifier")


@dataclass(frozen=True)
class PytestConfigSnapshot:
    """Captured pytest selection configuration from target repository metadata."""

    config_file: Path
    testpaths: tuple[str, ...]
    addopts: tuple[str, ...]
    markers: tuple[str, ...]
    filterwarnings: tuple[str, ...]
    deselects_stress_by_default: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot to a JSON-compatible dictionary."""
        return {
            "config_file": str(self.config_file),
            "testpaths": list(self.testpaths),
            "addopts": list(self.addopts),
            "markers": list(self.markers),
            "filterwarnings": list(self.filterwarnings),
            "deselects_stress_by_default": self.deselects_stress_by_default,
        }


@dataclass(frozen=True)
class RepositoryVerificationReport:
    """Structured result of verifying a baseline target repository."""

    repo_path: Path
    exists: bool
    is_git_repo: bool
    head_commit: str | None
    expected_base_commit: str | None
    commit_matches: bool
    head_tag: str | None
    branch: str | None
    is_clean: bool
    dirty_entries: tuple[str, ...]
    package_name: str | None
    package_version: str | None
    expected_version: str | None
    version_matches: bool
    requires_python: str | None
    pytest_config: PytestConfigSnapshot | None
    ok: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "repo_path": str(self.repo_path),
            "exists": self.exists,
            "is_git_repo": self.is_git_repo,
            "head_commit": self.head_commit,
            "expected_base_commit": self.expected_base_commit,
            "commit_matches": self.commit_matches,
            "head_tag": self.head_tag,
            "branch": self.branch,
            "is_clean": self.is_clean,
            "dirty_entries": list(self.dirty_entries),
            "package_name": self.package_name,
            "package_version": self.package_version,
            "expected_version": self.expected_version,
            "version_matches": self.version_matches,
            "requires_python": self.requires_python,
            "pytest_config": self.pytest_config.to_dict() if self.pytest_config else None,
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def inspect_pytest_config(repo_path: Path) -> PytestConfigSnapshot | None:
    """Inspect `[tool.pytest.ini_options]` in `repo_path/pyproject.toml` without mutating it."""
    pyproject_path = repo_path / "pyproject.toml"
    if not pyproject_path.is_file():
        return None

    with pyproject_path.open("rb") as fh:
        data = tomllib.load(fh)

    ini_opts = data.get("tool", {}).get("pytest", {}).get("ini_options")
    if not isinstance(ini_opts, dict):
        return None

    raw_testpaths = ini_opts.get("testpaths", [])
    testpaths = (
        tuple(str(item) for item in raw_testpaths)
        if isinstance(raw_testpaths, list)
        else (str(raw_testpaths),)
    )

    raw_addopts = ini_opts.get("addopts", "")
    if isinstance(raw_addopts, str):
        addopts = tuple(shlex.split(raw_addopts))
    elif isinstance(raw_addopts, list):
        addopts = tuple(str(item) for item in raw_addopts)
    else:
        addopts = ()

    raw_markers = ini_opts.get("markers", [])
    markers = tuple(str(item) for item in raw_markers) if isinstance(raw_markers, list) else ()

    raw_fw = ini_opts.get("filterwarnings", [])
    filterwarnings = tuple(str(item) for item in raw_fw) if isinstance(raw_fw, list) else ()

    joined_addopts = " ".join(addopts)
    deselects_stress = "not stress" in joined_addopts

    return PytestConfigSnapshot(
        config_file=pyproject_path,
        testpaths=testpaths,
        addopts=addopts,
        markers=markers,
        filterwarnings=filterwarnings,
        deselects_stress_by_default=deselects_stress,
    )


def verify_repository(
    repo_config: RepositoryConfig,
    *,
    runner: CommandRunner | None = None,
    allow_dirty: bool = False,
    timeout_seconds: int = 30,
) -> RepositoryVerificationReport:
    """Verify target repository path, Git state, base commit, version, and pytest config.

    This check is strictly read-only on the target repository.
    """
    cmd_runner = runner or CommandRunner()
    repo_path = repo_config.path.expanduser().resolve()
    errors: list[str] = []
    warnings: list[str] = []

    log_event(
        logger,
        logging.INFO,
        "repo_verify_start",
        "Verifying target repository baseline",
        repo_path=str(repo_path),
        expected_base_commit=repo_config.expected_base_commit,
    )

    if not repo_path.exists():
        errors.append(f"Repository path does not exist: {repo_path}")
        return _failed_early_report(repo_path, repo_config, errors, warnings, exists=False)
    if not repo_path.is_dir():
        errors.append(f"Repository path is not a directory: {repo_path}")
        return _failed_early_report(repo_path, repo_config, errors, warnings, exists=True)

    git_check = cmd_runner.run_local(
        ["git", "-C", str(repo_path), "rev-parse", "--is-inside-work-tree"],
        timeout=timeout_seconds,
    )
    if not git_check.succeeded or git_check.stdout.strip().lower() != "true":
        detail = git_check.stderr.strip() or git_check.stdout.strip() or "not a git repository"
        errors.append(f"Target path is not a valid Git working tree: {detail}")
        return _failed_early_report(repo_path, repo_config, errors, warnings, exists=True)

    toplevel_res = cmd_runner.run_local(
        ["git", "-C", str(repo_path), "rev-parse", "--show-toplevel"],
        timeout=timeout_seconds,
    )
    if not toplevel_res.succeeded:
        errors.append(
            f"Unable to determine Git repository root: {toplevel_res.stderr.strip()}"
        )
        return _failed_early_report(repo_path, repo_config, errors, warnings, exists=True)

    git_toplevel = Path(toplevel_res.stdout.strip()).resolve()
    if git_toplevel != repo_path:
        errors.append(
            f"Repository path ({repo_path}) is not the Git root ({git_toplevel}). "
            "Point repository.path directly at the repository root."
        )

    head_res = cmd_runner.run_local(
        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
        timeout=timeout_seconds,
    )
    head_commit: str | None = None
    if head_res.succeeded:
        head_commit = head_res.stdout.strip().lower()
    else:
        errors.append(f"Failed to read HEAD commit: {head_res.stderr.strip()}")

    commit_matches = (
        head_commit is not None and head_commit == repo_config.expected_base_commit
    )
    if head_commit is not None and not commit_matches:
        errors.append(
            f"Base commit mismatch: expected {repo_config.expected_base_commit}, "
            f"found {head_commit}."
        )

    branch_res = cmd_runner.run_local(
        ["git", "-C", str(repo_path), "rev-parse", "--abbrev-ref", "HEAD"],
        timeout=timeout_seconds,
    )
    branch = branch_res.stdout.strip() if branch_res.succeeded else None

    tag_res = cmd_runner.run_local(
        ["git", "-C", str(repo_path), "describe", "--tags", "--exact-match", "HEAD"],
        timeout=timeout_seconds,
    )
    head_tag = tag_res.stdout.strip() if tag_res.succeeded else None

    status_res = cmd_runner.run_local(
        ["git", "-C", str(repo_path), "status", "--porcelain"],
        timeout=timeout_seconds,
    )
    dirty_entries: tuple[str, ...] = ()
    is_clean = False
    if status_res.succeeded:
        dirty_entries = tuple(
            line for line in status_res.stdout.splitlines() if line.strip()
        )
        is_clean = len(dirty_entries) == 0
        if not is_clean:
            msg = (
                f"Target repository has {len(dirty_entries)} uncommitted change(s)."
            )
            if repo_config.require_clean_worktree and not allow_dirty:
                errors.append(msg)
            else:
                warnings.append(msg)
    else:
        errors.append(f"Failed to inspect git status: {status_res.stderr.strip()}")

    pkg_name, pkg_version, requires_python, pytest_cfg = _inspect_pyproject_metadata(
        repo_path, errors, warnings
    )

    version_matches = True
    if repo_config.expected_version is not None:
        if pkg_version is None:
            version_matches = False
            errors.append(
                f"Expected package version {repo_config.expected_version}, "
                "but pyproject.toml version was not found."
            )
        elif pkg_version != repo_config.expected_version:
            version_matches = False
            errors.append(
                f"Package version mismatch: expected {repo_config.expected_version}, "
                f"found {pkg_version}."
            )

    if repo_config.preserve_repo_pytest_config and pytest_cfg is None:
        warnings.append(
            "No [tool.pytest.ini_options] table found in target pyproject.toml; "
            "pytest defaults will rely on external config or standard discovery."
        )

    ok = len(errors) == 0
    report = RepositoryVerificationReport(
        repo_path=repo_path,
        exists=True,
        is_git_repo=True,
        head_commit=head_commit,
        expected_base_commit=repo_config.expected_base_commit,
        commit_matches=commit_matches,
        head_tag=head_tag,
        branch=branch,
        is_clean=is_clean,
        dirty_entries=dirty_entries,
        package_name=pkg_name,
        package_version=pkg_version,
        expected_version=repo_config.expected_version,
        version_matches=version_matches,
        requires_python=requires_python,
        pytest_config=pytest_cfg,
        ok=ok,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
    log_event(
        logger,
        logging.INFO if ok else logging.ERROR,
        "repo_verify_complete",
        "Repository verification finished",
        ok=ok,
        head_commit=head_commit,
        package_version=pkg_version,
        is_clean=is_clean,
        error_count=len(errors),
    )
    return report


def assert_repository_verified(
    repo_config: RepositoryConfig,
    *,
    runner: CommandRunner | None = None,
    allow_dirty: bool = False,
) -> RepositoryVerificationReport:
    """Verify repository and raise `RepositoryVerificationError` on any failure."""
    report = verify_repository(repo_config, runner=runner, allow_dirty=allow_dirty)
    if not report.ok:
        raise RepositoryVerificationError(
            "; ".join(report.errors),
            code="REPO_BASELINE_INVALID",
            details=report.to_dict(),
            hint="Verify CTF_REPO_PATH points to a clean checkout at the expected base commit.",
        )
    return report


def _inspect_pyproject_metadata(
    repo_path: Path,
    errors: list[str],
    warnings: list[str],
) -> tuple[str | None, str | None, str | None, PytestConfigSnapshot | None]:
    pyproject_path = repo_path / "pyproject.toml"
    if not pyproject_path.is_file():
        warnings.append(f"Target repository has no pyproject.toml at {pyproject_path}.")
        return None, None, None, None

    try:
        with pyproject_path.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        errors.append(f"Failed to parse target pyproject.toml: {exc}")
        return None, None, None, None

    project = data.get("project", {})
    pkg_name = str(project["name"]) if isinstance(project.get("name"), str) else None
    pkg_version = str(project["version"]) if isinstance(project.get("version"), str) else None
    requires_python = (
        str(project["requires-python"])
        if isinstance(project.get("requires-python"), str)
        else None
    )
    pytest_cfg = inspect_pytest_config(repo_path)
    return pkg_name, pkg_version, requires_python, pytest_cfg


def _failed_early_report(
    repo_path: Path,
    repo_config: RepositoryConfig,
    errors: list[str],
    warnings: list[str],
    *,
    exists: bool,
) -> RepositoryVerificationReport:
    return RepositoryVerificationReport(
        repo_path=repo_path,
        exists=exists,
        is_git_repo=False,
        head_commit=None,
        expected_base_commit=repo_config.expected_base_commit,
        commit_matches=False,
        head_tag=None,
        branch=None,
        is_clean=False,
        dirty_entries=(),
        package_name=None,
        package_version=None,
        expected_version=repo_config.expected_version,
        version_matches=False,
        requires_python=None,
        pytest_config=None,
        ok=False,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
