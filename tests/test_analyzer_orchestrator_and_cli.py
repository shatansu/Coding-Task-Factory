"""End-to-end Phase 2 orchestrator, determinism, protection, CLI, and Click integration tests."""

from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from task_factory.analyzer.models import RepositoryProfile
from task_factory.analyzer.orchestrator import run_repository_analysis
from task_factory.analyzer.orchestrator import validate_analysis_output_dir
from task_factory.cli import main
from task_factory.config import AnalyzerConfig
from task_factory.config import FactoryConfig
from task_factory.config import RepositoryConfig
from task_factory.config import WorkspaceConfig
from task_factory.errors import AnalysisError
from task_factory.errors import RepositoryVerificationError


def _git(repo_dir: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _assert_profile_referential_integrity(profile: RepositoryProfile) -> None:
    symbol_def_ids = [s.definition_id for s in profile.symbols]
    assert len(symbol_def_ids) == len(set(symbol_def_ids)), "Duplicate symbol definition_id found"
    def_id_set = set(symbol_def_ids)
    module_set = {m.module_name for m in profile.modules}
    test_funcs_by_file = {
        tf.path: {tc.qualified_name for tc in tf.test_functions}
        for tf in profile.tests.test_files
    }

    for api_entry in profile.public_api.entries:
        for did in api_entry.definition_ids:
            assert did in def_id_set, f"Missing API definition_id reference: {did}"

    for mapping in profile.test_mappings:
        assert mapping.source_module in module_set
        for did in mapping.target_definition_ids:
            assert did in def_id_set, f"Missing mapping target_definition_id: {did}"
        if mapping.test_functions:
            assert mapping.mapping_scope == "function"
            file_fns = test_funcs_by_file.get(mapping.test_file, set())
            for fn in mapping.test_functions:
                assert fn in file_fns, f"Unknown test function {fn} in {mapping.test_file}"
        else:
            assert mapping.mapping_scope in {"file", "naming"}


def test_deterministic_profile_base_commit_and_dirty_repo_handling(tmp_path: Path) -> None:
    repo = tmp_path / "det-repo"
    (repo / "src" / "calc").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "calc"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\naddopts = "-m \'not stress\'"\n',
        encoding="utf-8",
    )
    (repo / "src" / "calc" / "__init__.py").write_text("from .ops import add as add\n", encoding="utf-8")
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

    ws_root_a = tmp_path / "workspaces-a"
    ws_root_b = tmp_path / "workspaces-b"
    out_a = tmp_path / "out-a"
    out_b = tmp_path / "out-b"

    cfg_a = FactoryConfig(
        repository=RepositoryConfig(path=repo, expected_base_commit=base_sha, expected_version="0.1.0"),
        workspace=WorkspaceConfig(root_dir=ws_root_a),
        analyzer=AnalyzerConfig(use_isolated_workspace=True),
    )
    cfg_b = FactoryConfig(
        repository=RepositoryConfig(path=repo, expected_base_commit=base_sha, expected_version="0.1.0"),
        workspace=WorkspaceConfig(root_dir=ws_root_b),
        analyzer=AnalyzerConfig(use_isolated_workspace=True),
    )
    res_a = run_repository_analysis(cfg_a, output_dir=out_a)
    res_b = run_repository_analysis(cfg_b, output_dir=out_b)

    raw_a = Path(res_a.runtime.profile_path).read_text(encoding="utf-8")
    raw_b = Path(res_b.runtime.profile_path).read_text(encoding="utf-8")
    assert raw_a == raw_b
    parsed_a = json.loads(raw_a)
    assert parsed_a["base_commit"] == base_sha
    assert parsed_a["analysis_status"] == "complete"
    assert parsed_a["metadata"]["pytest_config"]["config_file"] == "pyproject.toml"
    assert str(ws_root_a) not in raw_a
    assert str(ws_root_b) not in raw_b
    assert list(ws_root_a.iterdir()) == []
    assert list(ws_root_b.iterdir()) == []

    # Introduce dirty/untracked file in source repo:
    (repo / "src" / "calc" / "dirty_untracked.py").write_text("BAD = 1\n", encoding="utf-8")
    with pytest.raises(RepositoryVerificationError):
        run_repository_analysis(cfg_a, output_dir=tmp_path / "out-fail")

    # Direct non-isolated analysis with dirty/allow_dirty must be rejected (Fix 4).
    cfg_no_iso = FactoryConfig(
        repository=RepositoryConfig(path=repo, expected_base_commit=base_sha, expected_version="0.1.0"),
        analyzer=AnalyzerConfig(use_isolated_workspace=False),
    )
    with pytest.raises(AnalysisError) as unsafe_err:
        run_repository_analysis(cfg_no_iso, output_dir=tmp_path / "out-unsafe", allow_dirty=True)
    assert unsafe_err.value.code == "ANALYSIS_UNSAFE_DIRECT_REPO"

    # With allow_dirty=True and isolated workspace, committed base_sha is analyzed cleanly.
    out_dirty = tmp_path / "out-dirty-allowed"
    res_dirty = run_repository_analysis(cfg_a, output_dir=out_dirty, allow_dirty=True)
    dirty_profile = json.loads(Path(res_dirty.runtime.profile_path).read_text(encoding="utf-8"))
    assert "src/calc/dirty_untracked.py" not in {f["path"] for f in dirty_profile["files"]}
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
        assert dirty_profile[section] == parsed_a[section]


def test_output_directory_inside_source_repository_and_symlink_are_rejected(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "protected-repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    sha = _git(repo, "rev-parse", "HEAD")

    for bad_out in (repo, repo / "artifacts", repo / ".git" / "out"):
        with pytest.raises(AnalysisError) as err:
            validate_analysis_output_dir(repo, bad_out)
        assert err.value.code == "ANALYSIS_OUTPUT_INSIDE_SOURCE_REPO"

    # Also reject a symlink pointing inside `repo` when symlinks are supported.
    symlink_out = tmp_path / "link-into-repo"
    try:
        os.symlink(repo / "src", symlink_out, target_is_directory=True)
    except OSError:
        symlink_out = None  # Windows without symlink privilege

    if symlink_out is not None:
        with pytest.raises(AnalysisError) as sym_err:
            validate_analysis_output_dir(repo, symlink_out / "analysis")
        assert sym_err.value.code == "ANALYSIS_OUTPUT_INSIDE_SOURCE_REPO"

    cfg = FactoryConfig(
        repository=RepositoryConfig(path=repo, expected_base_commit=sha, expected_version=None),
        workspace=WorkspaceConfig(root_dir=tmp_path / "ws"),
    )
    with pytest.raises(AnalysisError) as orch_err:
        run_repository_analysis(cfg, output_dir=repo / "artifacts")
    assert orch_err.value.code == "ANALYSIS_OUTPUT_INSIDE_SOURCE_REPO"
    assert not (repo / "artifacts").exists()


def test_honest_analysis_status_complete_partial_and_failed(tmp_path: Path) -> None:
    # 1. Partial status when 1 of 2 source modules has invalid syntax.
    partial_repo = tmp_path / "partial-repo"
    (partial_repo / "src" / "p").mkdir(parents=True)
    (partial_repo / "src" / "p" / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    (partial_repo / "src" / "p" / "ok.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    (partial_repo / "src" / "p" / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    _git(partial_repo, "init", "-b", "main")
    _git(partial_repo, "config", "user.name", "Test")
    _git(partial_repo, "config", "user.email", "t@example.com")
    _git(partial_repo, "add", ".")
    _git(partial_repo, "commit", "-m", "init")
    partial_sha = _git(partial_repo, "rev-parse", "HEAD")

    partial_cfg = FactoryConfig(
        repository=RepositoryConfig(path=partial_repo, expected_base_commit=partial_sha, expected_version=None),
        workspace=WorkspaceConfig(root_dir=tmp_path / "ws-partial"),
    )
    partial_res = run_repository_analysis(partial_cfg, output_dir=tmp_path / "out-partial")
    assert partial_res.status == "partial"
    assert partial_res.ok is True
    assert partial_res.profile.analysis_status == "partial"
    assert any(err.code == "AST_SYNTAX_ERROR" for err in partial_res.profile.errors)

    # 2. Failed status when all source Python modules fail syntax parsing -> CLI exits 7.
    failed_repo = tmp_path / "failed-repo"
    (failed_repo / "src" / "f").mkdir(parents=True)
    (failed_repo / "src" / "f" / "__init__.py").write_text("def broken(:\n", encoding="utf-8")
    _git(failed_repo, "init", "-b", "main")
    _git(failed_repo, "config", "user.name", "Test")
    _git(failed_repo, "config", "user.email", "t@example.com")
    _git(failed_repo, "add", ".")
    _git(failed_repo, "commit", "-m", "init")
    failed_sha = _git(failed_repo, "rev-parse", "HEAD")

    failed_out = tmp_path / "out-failed"
    stdout_buf = io.StringIO()
    exit_code = main(
        [
            "analyze",
            "--repo-path",
            str(failed_repo),
            "--expected-commit",
            failed_sha,
            "--expected-version",
            "",
            "--output-dir",
            str(failed_out),
            "--json",
        ],
        stdout=stdout_buf,
        stderr=io.StringIO(),
    )
    assert exit_code == 7
    payload = json.loads(stdout_buf.getvalue())
    assert payload["ok"] is False
    assert payload["status"] == "failed"


def test_cli_analyze_command_json_and_text(tmp_path: Path) -> None:
    repo = tmp_path / "cli-repo"
    (repo / "src" / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "app"\nversion = "2.0.0"\n',
        encoding="utf-8",
    )
    (repo / "src" / "app" / "__init__.py").write_text("from .core import ping as ping\n", encoding="utf-8")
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
    assert payload["status"] == "complete"
    assert payload["base_commit"] == sha
    assert (out_dir / "repository_profile.json").is_file()
    assert (out_dir / "repository_summary.md").is_file()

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
    assert "Analysis Status: COMPLETE" in text_out.getvalue()


def test_real_click_repository_analysis_integration_and_determinism(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    click_repo = (project_root / ".." / "pallets click repo" / "click").resolve()
    if not click_repo.is_dir():
        pytest.skip("Baseline pallets/click repository not present at expected relative path.")

    expected_sha = "cf19179e8e2fd54c601378cec9e0d21bb12b6fb1"
    out_dir_1 = tmp_path / "click-analysis-1"
    out_dir_2 = tmp_path / "click-analysis-2"
    ws_root_1 = tmp_path / "click-ws-1"
    ws_root_2 = tmp_path / "click-ws-2"

    cfg_1 = FactoryConfig(
        repository=RepositoryConfig(
            path=click_repo,
            expected_base_commit=expected_sha,
            expected_version="8.5.1",
        ),
        workspace=WorkspaceConfig(root_dir=ws_root_1),
    )
    cfg_2 = FactoryConfig(
        repository=RepositoryConfig(
            path=click_repo,
            expected_base_commit=expected_sha,
            expected_version="8.5.1",
        ),
        workspace=WorkspaceConfig(root_dir=ws_root_2),
    )
    res_1 = run_repository_analysis(cfg_1, output_dir=out_dir_1)
    res_2 = run_repository_analysis(cfg_2, output_dir=out_dir_2)
    profile = res_1.profile

    # Byte-for-byte deterministic profile across independent temporary workspaces (Fix 1)
    raw_1 = Path(res_1.runtime.profile_path).read_text(encoding="utf-8")
    raw_2 = Path(res_2.runtime.profile_path).read_text(encoding="utf-8")
    assert raw_1 == raw_2
    assert profile.metadata.pytest_config is not None
    assert profile.metadata.pytest_config["config_file"] == "pyproject.toml"
    assert str(ws_root_1) not in raw_1
    assert str(ws_root_2) not in raw_2

    # Uniqueness & referential integrity checks (Fix 2 & Fix 3)
    _assert_profile_referential_integrity(profile)
    assert profile.statistics.total_symbols == 671
    assert profile.statistics.unique_logical_symbols_count == 623
    assert profile.statistics.overload_definitions_count > 0

    # Documentation MyST parsing check (Fix 7)
    api_doc = [d for d in profile.documentation.documents if d.path == "docs/api.md"][0]
    assert "command" in api_doc.api_references
    assert "group" in api_doc.api_references
    assert api_doc.code_examples == ()

    # Status & metadata checks (Fix 8)
    assert profile.analysis_status == "complete"
    assert res_1.status == "complete"
    assert res_1.ok is True
    assert list(ws_root_1.iterdir()) == []
    assert list(ws_root_2.iterdir()) == []

    # Original Click repo must remain completely clean.
    assert _git(click_repo, "status", "--short") == ""
    assert _git(click_repo, "rev-parse", "HEAD") == expected_sha
