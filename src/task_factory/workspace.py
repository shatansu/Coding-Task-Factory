"""Isolated temporary repository workspaces for safe downstream task work."""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from task_factory.command_runner import CommandRunner
from task_factory.config import WorkspaceStrategy
from task_factory.errors import WorkspaceError
from task_factory.logging import get_logger
from task_factory.logging import log_event

logger = get_logger("workspace")

_SHA1_HEX_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SAFE_PREFIX_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class TemporaryRepoWorkspace:
    """Represents an isolated temporary Git clone of the target repository."""

    source_repo: Path
    workspace_dir: Path
    repo_dir: Path
    base_commit: str
    strategy: WorkspaceStrategy = "git_clone"
    task_id: str | None = None
    cleanup_on_exit: bool = True
    cleaned_up: bool = False

    def cleanup(self) -> None:
        """Delete the temporary workspace directory without affecting `source_repo`."""
        if self.cleaned_up or not self.workspace_dir.exists():
            self.cleaned_up = True
            return
        _rmtree_force(self.workspace_dir)
        self.cleaned_up = True
        log_event(
            logger,
            logging.DEBUG,
            "workspace_cleaned",
            "Removed isolated temporary workspace",
            workspace_dir=str(self.workspace_dir),
        )


def validate_workspace_root(source_repo: Path, workspace_root: Path) -> Path:
    """Ensure `workspace_root` resolves cleanly outside `source_repo`."""
    resolved_source = source_repo.expanduser().resolve()
    resolved_root = workspace_root.expanduser().resolve()

    if resolved_root == resolved_source or resolved_root.is_relative_to(resolved_source):
        raise WorkspaceError(
            f"Workspace root ({resolved_root}) must not be located inside the source "
            f"repository ({resolved_source}).",
            code="WORKSPACE_INSIDE_SOURCE_REPO",
            details={
                "source_repo": str(resolved_source),
                "workspace_root": str(resolved_root),
            },
            hint="Configure a workspace root outside the original target repository.",
        )
    return resolved_root


@contextmanager
def create_isolated_workspace(
    source_repo: Path,
    *,
    base_commit: str,
    workspace_root: Path | None = None,
    strategy: WorkspaceStrategy = "git_clone",
    cleanup_on_exit: bool = True,
    prefix: str = "task-ws",
    task_id: str | None = None,
    runner: CommandRunner | None = None,
) -> Iterator[TemporaryRepoWorkspace]:
    """Create a temporary isolated `--no-hardlinks` Git clone at `base_commit`.

    The original `source_repo` is treated strictly as read-only: it is never
    modified, dirty/untracked files in `source_repo` are not transferred, and
    the resulting workspace is verified to have detached `HEAD == base_commit`
    and a clean working tree before being yielded.
    """
    if strategy != "git_clone":
        raise WorkspaceError(
            f"Unsupported workspace strategy: {strategy!r}. Only 'git_clone' is supported.",
            code="WORKSPACE_INVALID_STRATEGY",
            details={"strategy": strategy},
        )

    cleaned_commit = base_commit.strip() if isinstance(base_commit, str) else ""
    if not _SHA1_HEX_RE.match(cleaned_commit):
        raise WorkspaceError(
            f"base_commit must be a 40-character hexadecimal Git SHA-1 (got {base_commit!r}).",
            code="WORKSPACE_INVALID_COMMIT",
            details={"base_commit": base_commit},
        )
    normalized_commit = cleaned_commit.lower()

    resolved_source = source_repo.expanduser().resolve()
    if not resolved_source.is_dir():
        raise WorkspaceError(
            f"Source repository directory does not exist: {resolved_source}",
            code="WORKSPACE_SOURCE_MISSING",
            details={"source_repo": str(resolved_source)},
        )

    cmd_runner = runner or CommandRunner()
    git_check = cmd_runner.run_local(
        ["git", "-C", str(resolved_source), "rev-parse", "--is-inside-work-tree"],
        timeout=30,
    )
    if not git_check.succeeded or git_check.stdout.strip().lower() != "true":
        raise WorkspaceError(
            f"Source path is not a valid Git repository: {resolved_source}",
            code="WORKSPACE_SOURCE_NOT_GIT",
            details={"source_repo": str(resolved_source)},
        )

    raw_root = workspace_root if workspace_root is not None else Path(tempfile.gettempdir())
    root = validate_workspace_root(resolved_source, raw_root)
    root.mkdir(parents=True, exist_ok=True)

    dir_prefix = _build_workspace_prefix(prefix, task_id)
    ws_dir = Path(tempfile.mkdtemp(prefix=dir_prefix, dir=str(root)))
    repo_dir = ws_dir / "repo"

    log_event(
        logger,
        logging.INFO,
        "workspace_create",
        "Creating isolated temporary workspace",
        source_repo=str(resolved_source),
        workspace_dir=str(ws_dir),
        strategy=strategy,
        base_commit=normalized_commit,
        task_id=task_id,
    )

    try:
        _clone_repo_readonly(cmd_runner, resolved_source, repo_dir, ws_dir)
        _checkout_and_verify_clone(cmd_runner, repo_dir, normalized_commit)

        workspace = TemporaryRepoWorkspace(
            source_repo=resolved_source,
            workspace_dir=ws_dir,
            repo_dir=repo_dir,
            base_commit=normalized_commit,
            strategy=strategy,
            task_id=task_id,
            cleanup_on_exit=cleanup_on_exit,
        )
    except Exception:
        _rmtree_force(ws_dir)
        raise

    try:
        yield workspace
    finally:
        if cleanup_on_exit:
            workspace.cleanup()


def _build_workspace_prefix(prefix: str, task_id: str | None) -> str:
    base = _SAFE_PREFIX_RE.sub("-", prefix).strip("-") or "task-ws"
    if task_id:
        safe_task = _SAFE_PREFIX_RE.sub("-", task_id).strip("-")
        if safe_task:
            return f"{base}-{safe_task}-"
    return f"{base}-"


def _clone_repo_readonly(
    cmd_runner: CommandRunner,
    source_repo: Path,
    repo_dir: Path,
    ws_dir: Path,
) -> None:
    """Clone `source_repo` with `--no-hardlinks` without modifying `source_repo`.

    Falls back to a temporary Git bundle + `--no-hardlinks` clone when direct
    local `git clone` fails due to MSYS2 `sh.exe` restrictions in sandboxed
    Windows environments.
    """
    clone_res = cmd_runner.run_local(
        ["git", "clone", "--no-hardlinks", "--quiet", str(source_repo), str(repo_dir)],
        timeout=120,
    )
    if clone_res.succeeded:
        return

    _rmtree_force(repo_dir)
    bundle_path = ws_dir / "source.bundle"
    try:
        bundle_res = cmd_runner.run_local(
            ["git", "-C", str(source_repo), "bundle", "create", str(bundle_path), "HEAD", "--all"],
            timeout=120,
        )
        if bundle_res.succeeded:
            bundle_clone_res = cmd_runner.run_local(
                ["git", "clone", "--no-hardlinks", "--quiet", str(bundle_path), str(repo_dir)],
                timeout=120,
            )
            if bundle_clone_res.succeeded:
                return
            err_detail = bundle_clone_res.stderr.strip() or bundle_clone_res.stdout.strip()
        else:
            err_detail = clone_res.stderr.strip() or bundle_res.stderr.strip()
    finally:
        if bundle_path.exists():
            bundle_path.unlink()

    raise WorkspaceError(
        f"Failed to clone source repository into temporary workspace: {err_detail}",
        code="WORKSPACE_CLONE_FAILED",
        details={"source_repo": str(source_repo), "repo_dir": str(repo_dir)},
    )


def _checkout_and_verify_clone(
    cmd_runner: CommandRunner,
    repo_dir: Path,
    expected_commit: str,
) -> None:
    """Checkout `expected_commit` and verify HEAD commit and working tree cleanliness."""
    obj_type_res = cmd_runner.run_local(
        ["git", "-C", str(repo_dir), "cat-file", "-t", expected_commit],
        timeout=30,
    )
    if not obj_type_res.succeeded or obj_type_res.stdout.strip() != "commit":
        raise WorkspaceError(
            f"Base commit {expected_commit} is not an available commit in the cloned repository.",
            code="WORKSPACE_CHECKOUT_FAILED",
            details={
                "base_commit": expected_commit,
                "repo_dir": str(repo_dir),
                "detail": obj_type_res.stderr.strip() or obj_type_res.stdout.strip(),
            },
        )

    checkout_res = cmd_runner.run_local(
        ["git", "-C", str(repo_dir), "checkout", "--detach", "--quiet", expected_commit],
        timeout=60,
    )
    if not checkout_res.succeeded:
        raise WorkspaceError(
            f"Failed to checkout base commit {expected_commit} in temporary workspace: "
            f"{checkout_res.stderr.strip() or checkout_res.stdout.strip()}",
            code="WORKSPACE_CHECKOUT_FAILED",
            details={"base_commit": expected_commit, "repo_dir": str(repo_dir)},
        )

    head_res = cmd_runner.run_local(
        ["git", "-C", str(repo_dir), "rev-parse", "--verify", "HEAD"],
        timeout=30,
    )
    actual_head = head_res.stdout.strip().lower()
    if not head_res.succeeded or actual_head != expected_commit:
        raise WorkspaceError(
            f"Isolated workspace HEAD ({actual_head}) does not match {expected_commit}.",
            code="WORKSPACE_COMMIT_MISMATCH",
            details={"expected": expected_commit, "actual": actual_head},
        )

    status_res = cmd_runner.run_local(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        timeout=30,
    )
    dirty_entries = [line for line in status_res.stdout.splitlines() if line.strip()]
    if not status_res.succeeded or dirty_entries:
        raise WorkspaceError(
            "Isolated workspace working tree is not clean after checkout.",
            code="WORKSPACE_DIRTY",
            details={
                "repo_dir": str(repo_dir),
                "dirty_entries": dirty_entries,
                "stderr": status_res.stderr.strip(),
            },
        )


def _handle_remove_readonly(
    func: Callable[[str], object],
    path: str,
    _exc_info: object,
) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _rmtree_force(target: Path) -> None:
    if not target.exists():
        return
    if sys.version_info >= (3, 12):
        shutil.rmtree(target, onexc=_handle_remove_readonly)
    else:  # pragma: no cover - Python 3.11 fallback
        shutil.rmtree(target, onerror=_handle_remove_readonly)
