"""Unit tests for Phase 2 Repository Scanner and Metadata Analyzer."""

from __future__ import annotations

import subprocess
from pathlib import Path

from task_factory.analyzer.metadata_analyzer import analyze_metadata
from task_factory.analyzer.scanner import scan_repository


def _git(repo_dir: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_scanner_enumerates_git_tracked_files_excludes_untracked_and_detects_binary(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    (repo / "src" / "mypkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "docs").mkdir()
    (repo / "assets").mkdir()

    (repo / "pyproject.toml").write_text(
        '[project]\nname = "mypkg"\nversion = "1.2.3"\nrequires-python = ">=3.11"\n'
        'dependencies = ["httpx>=0.27"]\n'
        'license = "MIT"\n'
        '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n',
        encoding="utf-8",
    )
    (repo / "README.md").write_text("# MyPkg\n\nOverview paragraph.\n", encoding="utf-8")
    (repo / "src" / "mypkg" / "__init__.py").write_text("from .core import run\n", encoding="utf-8")
    (repo / "src" / "mypkg" / "core.py").write_text("def run() -> int:\n    return 1\n", encoding="utf-8")
    (repo / "tests" / "test_core.py").write_text("def test_run() -> None:\n    assert True\n", encoding="utf-8")
    (repo / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    (repo / "assets" / "logo.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")
    (repo / "src" / "mypkg" / "huge.py").write_text("x = 1\n" * 200, encoding="utf-8")

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    head = _git(repo, "rev-parse", "HEAD")

    # Add untracked files that must NOT appear in tracked scan.
    (repo / "untracked_temp.py").write_text("SECRET = 1\n", encoding="utf-8")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "mod.pyc").write_bytes(b"\x00\x01")

    scan = scan_repository(repo, max_file_size_bytes=500, exclude_globs=("docs/*",))
    paths = [f.path for f in scan.files]

    assert paths == sorted(paths)
    assert "untracked_temp.py" not in paths
    assert scan.project_layout == "src_layout"
    assert scan.source_roots == ("src",)
    assert scan.package_names == ("mypkg",)

    by_path = {f.path: f for f in scan.files}
    assert by_path["src/mypkg/core.py"].category == "source"
    assert by_path["src/mypkg/core.py"].line_count == 2
    assert by_path["tests/test_core.py"].category == "test"
    assert by_path["README.md"].category == "docs"
    assert by_path["pyproject.toml"].category == "config"
    assert by_path["assets/logo.bin"].is_binary is True
    assert by_path["assets/logo.bin"].line_count is None
    assert by_path["src/mypkg/huge.py"].skipped_reason == "exceeds_max_size"
    assert by_path["docs/guide.md"].skipped_reason == "excluded"
    assert len(scan.warnings) == 1

    meta, meta_warns = analyze_metadata(
        repo,
        scan,
        base_commit=head,
        repository_origin=None,
    )
    assert meta_warns == ()
    assert meta.package_name == "mypkg"
    assert meta.package_version == "1.2.3"
    assert meta.dependencies == ("httpx>=0.27",)
    assert meta.build_backend == "setuptools.build_meta"
    assert meta.license_text == "MIT"
    assert "repository_origin" in meta.unavailable_fields
    assert "pytest_config" in meta.unavailable_fields


def test_metadata_analyzer_reports_missing_metadata_explicitly(tmp_path: Path) -> None:
    repo = tmp_path / "bare-repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "mod.py").write_text("VALUE = 42\n", encoding="utf-8")

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "bare")
    head = _git(repo, "rev-parse", "HEAD")

    scan = scan_repository(repo)
    assert scan.project_layout == "flat_layout"

    meta, _ = analyze_metadata(repo, scan, base_commit=head, repository_origin=None)
    assert meta.package_name is None
    assert meta.package_version is None
    for missing_field in (
        "pyproject.toml",
        "package_name",
        "package_version",
        "requires_python",
        "build_backend",
        "license",
        "pytest_config",
        "repository_origin",
    ):
        assert missing_field in meta.unavailable_fields
