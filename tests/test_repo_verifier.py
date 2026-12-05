"""Unit tests for read-only repository path, commit, and pytest config verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from task_factory.config import RepositoryConfig
from task_factory.errors import RepositoryVerificationError
from task_factory.repo_verifier import assert_repository_verified
from task_factory.repo_verifier import inspect_pytest_config
from task_factory.repo_verifier import verify_repository
from tests.conftest import GitRepoHandle


def test_verify_repository_succeeds_for_clean_matching_repo(temp_git_repo: GitRepoHandle) -> None:
    cfg = RepositoryConfig(
        path=temp_git_repo.path,
        expected_base_commit=temp_git_repo.head_commit,
        expected_version="8.5.1",
    )
    report = assert_repository_verified(cfg)

    assert report.ok is True
    assert report.exists is True
    assert report.is_git_repo is True
    assert report.commit_matches is True
    assert report.version_matches is True
    assert report.is_clean is True
    assert report.head_tag == "8.5.1"
    assert report.package_name == "sample-cli"
    assert report.pytest_config is not None
    assert report.pytest_config.addopts == ("-m", "not stress")
    assert report.pytest_config.deselects_stress_by_default is True


def test_verify_repository_rejects_missing_or_non_git_directory(tmp_path: Path) -> None:
    missing_cfg = RepositoryConfig(path=tmp_path / "does-not-exist")
    missing_report = verify_repository(missing_cfg)
    assert missing_report.ok is False
    assert missing_report.exists is False

    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    plain_report = verify_repository(RepositoryConfig(path=plain_dir))
    assert plain_report.ok is False
    assert plain_report.exists is True
    assert plain_report.is_git_repo is False


def test_verify_repository_rejects_subdirectory_and_commit_mismatch(
    temp_git_repo: GitRepoHandle,
) -> None:
    subdir_cfg = RepositoryConfig(
        path=temp_git_repo.path / "src",
        expected_base_commit=temp_git_repo.head_commit,
        expected_version=None,
    )
    subdir_report = verify_repository(subdir_cfg)
    assert subdir_report.ok is False
    assert any("not the Git root" in err for err in subdir_report.errors)

    bad_sha = "0" * 40
    mismatch_cfg = RepositoryConfig(
        path=temp_git_repo.path,
        expected_base_commit=bad_sha,
        expected_version="8.5.1",
    )
    with pytest.raises(RepositoryVerificationError) as exc_info:
        assert_repository_verified(mismatch_cfg)
    assert "Base commit mismatch" in str(exc_info.value)


def test_verify_repository_detects_dirty_worktree_and_allow_dirty(
    temp_git_repo: GitRepoHandle,
) -> None:
    (temp_git_repo.path / "untracked.txt").write_text("dirty", encoding="utf-8")

    strict_cfg = RepositoryConfig(
        path=temp_git_repo.path,
        expected_base_commit=temp_git_repo.head_commit,
        expected_version="8.5.1",
        require_clean_worktree=True,
    )
    strict_report = verify_repository(strict_cfg)
    assert strict_report.ok is False
    assert strict_report.is_clean is False
    assert len(strict_report.dirty_entries) == 1

    relaxed_report = verify_repository(strict_cfg, allow_dirty=True)
    assert relaxed_report.ok is True
    assert relaxed_report.is_clean is False
    assert len(relaxed_report.warnings) == 1


def test_inspect_pytest_config_returns_none_without_pyproject(tmp_path: Path) -> None:
    assert inspect_pytest_config(tmp_path) is None
