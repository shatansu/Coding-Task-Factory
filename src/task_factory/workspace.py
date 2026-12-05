"""Isolated temporary repository workspaces for safe downstream task work."""

from __future__ import annotations

import logging
import os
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


@dataclass
class TemporaryRepoWorkspace:
    """Represents an isolated temporary copy/clone of the target repository."""

    source_repo: Path
    workspace_dir: Path
    repo_dir: Path
    base_commit: str
    strategy: WorkspaceStrategy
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


@contextmanager
def create_isolated_workspace(
    source_repo: Path,
    *,
    base_commit: str,
    workspace_root: Path | None = None,
    strategy: WorkspaceStrategy = "git_clone",
    cleanup_on_exit: bool = True,
    prefix: str = "task-ws",
    runner: CommandRunner | None = None,
) -> Iterator[TemporaryRepoWorkspace]:
    """Create a temporary isolated copy/clone starting at `base_commit`.

    The original `source_repo` is treated strictly as read-only: using `git clone`
    or `directory_copy` ensures zero writes to `source_repo/.git` or its worktree.
    """
    resolved_source = source_repo.expanduser().resolve()
    if not resolved_source.is_dir():
        raise WorkspaceError(
            f"Source repository directory does not exist: {resolved_source}",
            code="WORKSPACE_SOURCE_MISSING",
            details={"source_repo": str(resolved_source)},
        )

    root = (workspace_root or Path(tempfile.gettempdir())).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    ws_dir = Path(tempfile.mkdtemp(prefix=f"{prefix}-", dir=str(root)))
    repo_dir = ws_dir / "repo"

    cmd_runner = runner or CommandRunner()
    log_event(
        logger,
        logging.INFO,
        "workspace_create",
        "Creating isolated temporary workspace",
        source_repo=str(resolved_source),
        workspace_dir=str(ws_dir),
        strategy=strategy,
        base_commit=base_commit,
    )

    try:
        if strategy == "git_clone":
            _clone_repo_readonly(cmd_runner, resolved_source, repo_dir, ws_dir)
            checkout_res = cmd_runner.run_local(
                ["git", "-C", str(repo_dir), "checkout", "--detach", "--quiet", base_commit],
                timeout=60,
            )
            if not checkout_res.succeeded:
                raise WorkspaceError(
                    f"Failed to checkout base commit {base_commit} in temporary workspace: "
                    f"{checkout_res.stderr.strip() or checkout_res.stdout.strip()}",
                    code="WORKSPACE_CHECKOUT_FAILED",
                    details={"base_commit": base_commit, "repo_dir": str(repo_dir)},
                )
            head_res = cmd_runner.run_local(
                ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                timeout=30,
            )
            actual_head = head_res.stdout.strip().lower()
            if not head_res.succeeded or actual_head != base_commit.lower():
                raise WorkspaceError(
                    f"Isolated workspace HEAD ({actual_head}) does not match {base_commit}.",
                    code="WORKSPACE_COMMIT_MISMATCH",
                    details={"expected": base_commit, "actual": actual_head},
                )
        elif strategy == "directory_copy":
            shutil.copytree(resolved_source, repo_dir, symlinks=True)
        else:
            raise WorkspaceError(
                f"Unsupported workspace strategy: {strategy!r}",
                code="WORKSPACE_INVALID_STRATEGY",
            )

        workspace = TemporaryRepoWorkspace(
            source_repo=resolved_source,
            workspace_dir=ws_dir,
            repo_dir=repo_dir,
            base_commit=base_commit.lower(),
            strategy=strategy,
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


def _clone_repo_readonly(
    cmd_runner: CommandRunner,
    source_repo: Path,
    repo_dir: Path,
    ws_dir: Path,
) -> None:
    """Clone `source_repo` into `repo_dir` without modifying `source_repo`.

    Falls back to a temporary Git bundle when direct local `git clone` fails
    due to MSYS2 `sh.exe` restrictions in sandboxed Windows environments.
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
                ["git", "clone", "--quiet", str(bundle_path), str(repo_dir)],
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
