"""Unit tests for isolated temporary repository workspaces."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from task_factory.errors import WorkspaceError
from task_factory.workspace import create_isolated_workspace
from tests.conftest import GitRepoHandle


def test_isolated_git_clone_workspace_does_not_mutate_source_and_cleans_up(
    temp_git_repo: GitRepoHandle,
    tmp_path: Path,
) -> None:
    ws_root = tmp_path / "ws-root"

    with create_isolated_workspace(
        temp_git_repo.path,
        base_commit=temp_git_repo.head_commit,
        workspace_root=ws_root,
        strategy="git_clone",
        cleanup_on_exit=True,
    ) as ws:
        assert ws.repo_dir.is_dir()
        assert (ws.repo_dir / "pyproject.toml").is_file()
        head = subprocess.run(
            ["git", "-C", str(ws.repo_dir), "rev-parse", "HEAD"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert head.lower() == temp_git_repo.head_commit

        # Mutate the isolated workspace and confirm source repo remains untouched.
        (ws.repo_dir / "feature_draft.py").write_text("x = 1\n", encoding="utf-8")
        ws_dir_path = ws.workspace_dir

    assert not ws_dir_path.exists()
    source_status = subprocess.run(
        ["git", "-C", str(temp_git_repo.path), "status", "--porcelain"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert source_status == ""
    assert not (temp_git_repo.path / ".git" / "worktrees").exists()


def test_isolated_directory_copy_workspace_and_preserve_option(
    temp_git_repo: GitRepoHandle,
    tmp_path: Path,
) -> None:
    ws_root = tmp_path / "ws-copy"
    with create_isolated_workspace(
        temp_git_repo.path,
        base_commit=temp_git_repo.head_commit,
        workspace_root=ws_root,
        strategy="directory_copy",
        cleanup_on_exit=False,
    ) as ws:
        assert (ws.repo_dir / "pyproject.toml").is_file()
        preserved = ws.workspace_dir

    assert preserved.exists()
    ws.cleanup()
    assert not preserved.exists()


def test_isolated_workspace_invalid_source_or_bad_commit_cleans_up(
    temp_git_repo: GitRepoHandle,
    tmp_path: Path,
) -> None:
    with pytest.raises(WorkspaceError):
        with create_isolated_workspace(
            tmp_path / "missing-repo",
            base_commit=temp_git_repo.head_commit,
        ):
            pass

    ws_root = tmp_path / "ws-fail"
    with pytest.raises(WorkspaceError):
        with create_isolated_workspace(
            temp_git_repo.path,
            base_commit="f" * 40,
            workspace_root=ws_root,
        ):
            pass
    assert list(ws_root.iterdir()) == []
