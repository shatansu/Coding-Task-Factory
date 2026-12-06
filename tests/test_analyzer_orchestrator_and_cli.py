"""End-to-end Phase 2 orchestrator, determinism, CLI, and Click integration tests."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import pytest

from task_factory.analyzer.orchestrator import run_repository_analysis
from task_factory.cli import main
from task_factory.config import AnalyzerConfig
from task_factory.config import FactoryConfig
from task_factory.config import RepositoryConfig
from task_factory.config import WorkspaceConfig
from task_factory.errors import RepositoryVerificationError


def _git(repo_dir: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_deterministic_profile_base_commit_and_dirty_repo_handling(tmp_path: Path) -> None:
    repo = tmp_path / "det-repo"
    (repo / "src" / "calc").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "calc"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    (repo / "src" / "calc" / "__init__.py").write_text("from .ops import add\n", encoding="utf-8")
    (repo / "src" / "calc" / "ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_ops.py").write_text(
        "from calc import add\n\ndef test_add() -> None:\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Advance a branch beyond base_sha, then verify detached/branch analysis vs clean base_sha:
    # First test deterministic repeated runs against clean base_sha.
    ws_root = tmp_path / "workspaces"
    out_a = tmp_path / "out-a"
    out_b = tmp_path / "out-b"

    cfg_a = FactoryConfig(
        repository=RepositoryConfig(path=repo, expected_base_commit=base_sha, expected_version="0.1.0"),
        workspace=WorkspaceConfig(root_dir=ws_root),
        analyzer=AnalyzerConfig(use_isolated_workspace=True),
    )
    res_a = run_repository_analysis(cfg_a, output_dir=out_a)
    res_b = run_repository_analysis(cfg_a, output_dir=out_b)

    raw_a = Path(res_a.runtime.profile_path).read_text(encoding="utf-8")
    raw_b = Path(res_b.runtime.profile_path).read_text(encoding="utf-8")
    assert raw_a == raw_b
    assert json.loads(raw_a)["base_commit"] == base_sha
    assert list(ws_root.iterdir()) == []

    # Introduce dirty/untracked file in source repo:
    # 1. Default strict verification must reject dirty working tree.
    (repo / "src" / "calc" / "dirty_untracked.py").write_text("BAD = 1\n", encoding="utf-8")
    with pytest.raises(RepositoryVerificationError):
        run_repository_analysis(cfg_a, output_dir=tmp_path / "out-fail")

    # 2. With allow_dirty=True, isolated clone still analyzes committed base_sha cleanly
    #    without transferring `dirty_untracked.py`, while recording the dirty-tree warning.
    out_dirty = tmp_path / "out-dirty-allowed"
    res_dirty = run_repository_analysis(cfg_a, output_dir=out_dirty, allow_dirty=True)
    dirty_profile = json.loads(Path(res_dirty.runtime.profile_path).read_text(encoding="utf-8"))
    clean_profile = json.loads(raw_a)
    dirty_profile_paths = {f["path"] for f in dirty_profile["files"]}
    assert "src/calc/dirty_untracked.py" not in dirty_profile_paths
    assert any(w["code"] == "REPO_VERIFY_WARNING" for w in dirty_profile["warnings"])
    for section in (
        "files",
        "modules",
        "symbols",
        "dependency_graph",
        "public_api",
        "tests",
        "test_mappings",
        "documentation",
        "statistics",
    ):
        assert dirty_profile[section] == clean_profile[section]


def test_cli_analyze_command_json_and_text(tmp_path: Path) -> None:
    repo = tmp_path / "cli-repo"
    (repo / "src" / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "app"\nversion = "2.0.0"\n',
        encoding="utf-8",
    )
    (repo / "src" / "app" / "__init__.py").write_text("from .core import ping\n", encoding="utf-8")
    (repo / "src" / "app" / "core.py").write_text("def ping() -> str:\n    return 'pong'\n", encoding="utf-8")
    (repo / "tests" / "test_core.py").write_text(
        "from app import ping\ndef test_ping():\n    assert ping() == 'pong'\n",
        encoding="utf-8",
    )
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    sha = _git(repo, "rev-parse", "HEAD")

    out_dir = tmp_path / "cli-analysis-out"
    stdout_buf = io.StringIO()
    exit_code = main(
        [
            "analyze",
            "--repo-path",
            str(repo),
            "--expected-commit",
            sha,
            "--expected-version",
            "2.0.0",
            "--output-dir",
            str(out_dir),
            "--json",
        ],
        stdout=stdout_buf,
        stderr=io.StringIO(),
    )
    assert exit_code == 0
    payload = json.loads(stdout_buf.getvalue())
    assert payload["ok"] is True
    assert payload["base_commit"] == sha
    assert (out_dir / "repository_profile.json").is_file()
    assert (out_dir / "repository_summary.md").is_file()

    # Non-JSON text mode
    text_out = io.StringIO()
    exit_text = main(
        [
            "analyze",
            "--repo-path",
            str(repo),
            "--expected-commit",
            sha,
            "--expected-version",
            "2.0.0",
            "--output-dir",
            str(out_dir),
        ],
        stdout=text_out,
        stderr=io.StringIO(),
    )
    assert exit_text == 0
    assert "Repository Intelligence Analysis" in text_out.getvalue()


def test_real_click_repository_analysis_integration(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    click_repo = (project_root / ".." / "pallets click repo" / "click").resolve()
    if not click_repo.is_dir():
        pytest.skip("Baseline pallets/click repository not present at expected relative path.")

    expected_sha = "cf19179e8e2fd54c601378cec9e0d21bb12b6fb1"
    out_dir = tmp_path / "click-analysis"
    ws_root = tmp_path / "click-ws"

    cfg = FactoryConfig(
        repository=RepositoryConfig(
            path=click_repo,
            expected_base_commit=expected_sha,
            expected_version="8.5.1",
        ),
        workspace=WorkspaceConfig(root_dir=ws_root),
    )
    result = run_repository_analysis(cfg, output_dir=out_dir)
    profile = result.profile

    assert profile.repository_name == "click"
    assert profile.base_commit == expected_sha
    assert profile.metadata.package_version == "8.5.1"
    assert profile.metadata.project_layout == "src_layout"
    assert profile.metadata.pytest_config is not None
    assert profile.metadata.pytest_config["deselects_stress_by_default"] is True
    assert profile.statistics.total_modules >= 15
    assert profile.statistics.total_symbols >= 100
    assert profile.statistics.syntax_error_files == 0
    assert profile.statistics.explicit_public_api_count > 0
    assert profile.statistics.static_test_functions_count > 0
    assert (out_dir / "repository_profile.json").is_file()
    assert (out_dir / "repository_summary.md").is_file()
    assert list(ws_root.iterdir()) == []

    # Original Click repo must remain completely clean.
    assert _git(click_repo, "status", "--short") == ""
    assert _git(click_repo, "rev-parse", "HEAD") == expected_sha
