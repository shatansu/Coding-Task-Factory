"""Unit and regression tests for isolated `--no-hardlinks` Git clone workspaces."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from task_factory.command_runner import CommandResult
from task_factory.command_runner import CommandRunner
from task_factory.errors import WorkspaceError
from task_factory.workspace import create_isolated_workspace
from task_factory.workspace import validate_workspace_root
from tests.conftest import GitRepoHandle


def _git(repo_dir: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_isolated_git_clone_workspace_checks_out_base_commit_and_cleans_up(
    temp_git_repo: GitRepoHandle,
    tmp_path: Path,
) -> None:
    # Add a second commit on main so HEAD advances past the configured base commit.
    (temp_git_repo.path / "later.py").write_text("LATER = True\n", encoding="utf-8")
    _git(temp_git_repo.path, "add", "later.py")
    _git(temp_git_repo.path, "commit", "-m", "Second commit")
    latest_head = _git(temp_git_repo.path, "rev-parse", "HEAD")
    assert latest_head != temp_git_repo.head_commit

    ws_root = tmp_path / "ws-root"
    with create_isolated_workspace(
        temp_git_repo.path,
        base_commit=temp_git_repo.head_commit,
        workspace_root=ws_root,
        cleanup_on_exit=True,
    ) as ws:
        assert ws.repo_dir.is_dir()
        assert (ws.repo_dir / "pyproject.toml").is_file()
        # File added in the later commit must not be checked out at base_commit.
        assert not (ws.repo_dir / "later.py").exists()
        assert _git(ws.repo_dir, "rev-parse", "HEAD").lower() == temp_git_repo.head_commit
        assert _git(ws.repo_dir, "status", "--porcelain") == ""

        # Mutate the isolated workspace; cleanup must delete it and keep source intact.
        (ws.repo_dir / "feature_draft.py").write_text("x = 1\n", encoding="utf-8")
        ws_dir_path = ws.workspace_dir

    assert not ws_dir_path.exists()
    assert _git(temp_git_repo.path, "rev-parse", "HEAD") == latest_head
    assert _git(temp_git_repo.path, "status", "--porcelain") == ""
    assert not (temp_git_repo.path / ".git" / "worktrees").exists()


def test_preserve_option_keeps_workspace_until_explicit_cleanup(
    temp_git_repo: GitRepoHandle,
    tmp_path: Path,
) -> None:
    ws_root = tmp_path / "ws-preserve"
    with create_isolated_workspace(
        temp_git_repo.path,
        base_commit=temp_git_repo.head_commit,
        workspace_root=ws_root,
        cleanup_on_exit=False,
        task_id="task-01",
    ) as ws:
        assert (ws.repo_dir / "pyproject.toml").is_file()
        assert "task-01" in ws.workspace_dir.name
        preserved = ws.workspace_dir

    assert preserved.exists()
    ws.cleanup()
    assert not preserved.exists()


def test_directory_copy_strategy_is_rejected(
    temp_git_repo: GitRepoHandle,
    tmp_path: Path,
) -> None:
    with pytest.raises(WorkspaceError) as exc_info:
        with create_isolated_workspace(
            temp_git_repo.path,
            base_commit=temp_git_repo.head_commit,
            workspace_root=tmp_path / "ws",
            strategy="directory_copy",  # type: ignore[arg-type]
        ):
            pass
    assert exc_info.value.code == "WORKSPACE_INVALID_STRATEGY"


def test_incorrect_base_commit_is_rejected_and_cleaned_up(
    temp_git_repo: GitRepoHandle,
    tmp_path: Path,
) -> None:
    ws_root = tmp_path / "ws-bad-commit"

    # Malformed commit SHA rejected before creating workspace.
    with pytest.raises(WorkspaceError) as malformed_err:
        with create_isolated_workspace(
            temp_git_repo.path,
            base_commit="not-a-valid-commit-sha",
            workspace_root=ws_root,
        ):
            pass
    assert malformed_err.value.code == "WORKSPACE_INVALID_COMMIT"
    assert not ws_root.exists()

    # Non-existent 40-char commit SHA fails checkout and cleans up partial directory.
    with pytest.raises(WorkspaceError) as missing_err:
        with create_isolated_workspace(
            temp_git_repo.path,
            base_commit="f" * 40,
            workspace_root=ws_root,
        ):
            pass
    assert missing_err.value.code == "WORKSPACE_CHECKOUT_FAILED"
    assert list(ws_root.iterdir()) == []

    # Valid 40-char tree SHA (not a commit) must also be rejected and cleaned up.
    tree_sha = _git(temp_git_repo.path, "rev-parse", "HEAD^{tree}")
    with pytest.raises(WorkspaceError) as tree_err:
        with create_isolated_workspace(
            temp_git_repo.path,
            base_commit=tree_sha,
            workspace_root=ws_root,
        ):
            pass
    assert tree_err.value.code == "WORKSPACE_CHECKOUT_FAILED"
    assert list(ws_root.iterdir()) == []


def test_dirty_source_files_are_not_transferred_into_workspace(
    temp_git_repo: GitRepoHandle,
    tmp_path: Path,
) -> None:
    # Introduce untracked, modified tracked, and staged files in the source repo.
    (temp_git_repo.path / "untracked_secret.txt").write_text("do not copy\n", encoding="utf-8")
    (temp_git_repo.path / "src" / "__init__.py").write_text("DIRTY = 1\n", encoding="utf-8")
    staged_file = temp_git_repo.path / "staged_file.py"
    staged_file.write_text("STAGED = 1\n", encoding="utf-8")
    _git(temp_git_repo.path, "add", "staged_file.py")

    ws_root = tmp_path / "ws-from-dirty-source"
    with create_isolated_workspace(
        temp_git_repo.path,
        base_commit=temp_git_repo.head_commit,
        workspace_root=ws_root,
    ) as ws:
        assert not (ws.repo_dir / "untracked_secret.txt").exists()
        assert not (ws.repo_dir / "staged_file.py").exists()
        assert (ws.repo_dir / "src" / "__init__.py").read_text(encoding="utf-8") == ""
        assert _git(ws.repo_dir, "status", "--porcelain") == ""
        assert _git(ws.repo_dir, "rev-parse", "HEAD").lower() == temp_git_repo.head_commit

    # Source repo retains its own pre-existing working tree state untouched.
    assert (temp_git_repo.path / "untracked_secret.txt").is_file()
    assert (temp_git_repo.path / "staged_file.py").is_file()


def test_workspace_root_inside_source_repository_is_rejected(
    temp_git_repo: GitRepoHandle,
) -> None:
    invalid_roots = [
        temp_git_repo.path,
        temp_git_repo.path / "workspaces",
        temp_git_repo.path / ".git" / "workspaces",
    ]
    for bad_root in invalid_roots:
        with pytest.raises(WorkspaceError) as exc_info:
            validate_workspace_root(temp_git_repo.path, bad_root)
        assert exc_info.value.code == "WORKSPACE_INSIDE_SOURCE_REPO"

        with pytest.raises(WorkspaceError) as ctx_err:
            with create_isolated_workspace(
                temp_git_repo.path,
                base_commit=temp_git_repo.head_commit,
                workspace_root=bad_root,
            ):
                pass
        assert ctx_err.value.code == "WORKSPACE_INSIDE_SOURCE_REPO"

    assert not (temp_git_repo.path / "workspaces").exists()
    assert not (temp_git_repo.path / ".git" / "workspaces").exists()


def test_two_independent_workspaces_are_isolated_without_hardlinks(
    temp_git_repo: GitRepoHandle,
    tmp_path: Path,
) -> None:
    ws_root = tmp_path / "multi-ws"
    with (
        create_isolated_workspace(
            temp_git_repo.path,
            base_commit=temp_git_repo.head_commit,
            workspace_root=ws_root,
            task_id="task-a",
        ) as ws_a,
        create_isolated_workspace(
            temp_git_repo.path,
            base_commit=temp_git_repo.head_commit,
            workspace_root=ws_root,
            task_id="task-b",
        ) as ws_b,
    ):
        assert ws_a.workspace_dir != ws_b.workspace_dir
        assert ws_a.repo_dir != ws_b.repo_dir

        # Ensure cloned files and git objects are independent (st_nlink == 1, no hardlinks).
        assert os.stat(ws_a.repo_dir / "pyproject.toml").st_nlink == 1
        assert os.stat(ws_b.repo_dir / "pyproject.toml").st_nlink == 1
        git_obj_files = [p for p in (ws_a.repo_dir / ".git" / "objects").rglob("*") if p.is_file()]
        assert all(os.stat(p).st_nlink == 1 for p in git_obj_files)

        # Modify and commit inside ws_a; ws_b and source repo must stay completely unaffected.
        (ws_a.repo_dir / "task_a_only.py").write_text("A = 1\n", encoding="utf-8")
        (ws_a.repo_dir / "pyproject.toml").write_text("# modified in ws_a\n", encoding="utf-8")
        _git(ws_a.repo_dir, "config", "user.name", "Task A")
        _git(ws_a.repo_dir, "config", "user.email", "a@example.com")
        _git(ws_a.repo_dir, "add", ".")
        _git(ws_a.repo_dir, "commit", "-m", "Task A local change")

        assert not (ws_b.repo_dir / "task_a_only.py").exists()
        assert "sample-cli" in (ws_b.repo_dir / "pyproject.toml").read_text(encoding="utf-8")
        assert _git(ws_b.repo_dir, "status", "--porcelain") == ""
        assert _git(ws_b.repo_dir, "rev-parse", "HEAD").lower() == temp_git_repo.head_commit

        assert not (temp_git_repo.path / "task_a_only.py").exists()
        assert _git(temp_git_repo.path, "status", "--porcelain") == ""
        assert _git(temp_git_repo.path, "rev-parse", "HEAD").lower() == temp_git_repo.head_commit

    assert list(ws_root.iterdir()) == []


def test_workspace_cleanup_after_verification_failures(
    temp_git_repo: GitRepoHandle,
    tmp_path: Path,
) -> None:
    # Missing or non-git source should raise cleanly.
    with pytest.raises(WorkspaceError) as missing_src_err:
        with create_isolated_workspace(
            tmp_path / "missing-repo",
            base_commit=temp_git_repo.head_commit,
        ):
            pass
    assert missing_src_err.value.code == "WORKSPACE_SOURCE_MISSING"

    non_git_dir = tmp_path / "not-a-git-repo"
    non_git_dir.mkdir()
    with pytest.raises(WorkspaceError) as non_git_err:
        with create_isolated_workspace(
            non_git_dir,
            base_commit=temp_git_repo.head_commit,
        ):
            pass
    assert non_git_err.value.code == "WORKSPACE_SOURCE_NOT_GIT"

    # Simulate dirty working tree detected right after checkout -> must fail and clean up.
    class DirtyStatusRunner(CommandRunner):
        def run_local(self, args, *, cwd=None, timeout=120, check=False, env=None):
            cmd = tuple(args)
            if len(cmd) >= 5 and cmd[0] == "git" and cmd[3:] == ("status", "--porcelain"):
                return CommandResult(cmd, 0, "?? polluted.txt\n", "", 1.0, "local")
            return super().run_local(args, cwd=cwd, timeout=timeout, check=check, env=env)

    ws_root = tmp_path / "ws-dirty-check"
    with pytest.raises(WorkspaceError) as dirty_err:
        with create_isolated_workspace(
            temp_git_repo.path,
            base_commit=temp_git_repo.head_commit,
            workspace_root=ws_root,
            runner=DirtyStatusRunner(),
        ):
            pass
    assert dirty_err.value.code == "WORKSPACE_DIRTY"
    assert list(ws_root.iterdir()) == []

    # Simulate HEAD mismatch after checkout -> must fail and clean up.
    class HeadMismatchRunner(CommandRunner):
        def run_local(self, args, *, cwd=None, timeout=120, check=False, env=None):
            cmd = tuple(args)
            if (
                len(cmd) >= 6
                and cmd[0] == "git"
                and cmd[1] == "-C"
                and Path(cmd[2]) != temp_git_repo.path.resolve()
                and cmd[3:] == ("rev-parse", "--verify", "HEAD")
            ):
                return CommandResult(cmd, 0, f"{'0' * 40}\n", "", 1.0, "local")
            return super().run_local(args, cwd=cwd, timeout=timeout, check=check, env=env)

    ws_root_mismatch = tmp_path / "ws-head-mismatch"
    with pytest.raises(WorkspaceError) as mismatch_err:
        with create_isolated_workspace(
            temp_git_repo.path,
            base_commit=temp_git_repo.head_commit,
            workspace_root=ws_root_mismatch,
            runner=HeadMismatchRunner(),
        ):
            pass
    assert mismatch_err.value.code == "WORKSPACE_COMMIT_MISMATCH"
    assert list(ws_root_mismatch.iterdir()) == []
