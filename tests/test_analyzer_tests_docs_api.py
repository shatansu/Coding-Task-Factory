"""Unit tests for Phase 2 Test Analyzer, Documentation Analyzer, and Public API Analyzer."""

from __future__ import annotations

import subprocess
from pathlib import Path

from task_factory.analyzer.api_analyzer import analyze_public_api
from task_factory.analyzer.ast_analyzer import analyze_python_sources
from task_factory.analyzer.documentation_analyzer import analyze_documentation
from task_factory.analyzer.scanner import scan_repository
from task_factory.analyzer.test_analyzer import analyze_tests
from task_factory.config import AnalyzerConfig


def _git_commit_all(repo: Path) -> None:
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], stdin=subprocess.DEVNULL, capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], stdin=subprocess.DEVNULL, capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], stdin=subprocess.DEVNULL, capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], stdin=subprocess.DEVNULL, capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], stdin=subprocess.DEVNULL, capture_output=True, check=True)


def test_test_doc_and_public_api_analyzers(tmp_path: Path) -> None:
    repo = tmp_path / "full-synth"
    pkg = repo / "src" / "mini"
    tests = repo / "tests"
    docs = repo / "docs"
    pkg.mkdir(parents=True)
    tests.mkdir()
    docs.mkdir()

    (pkg / "__init__.py").write_text(
        "from .engine import Engine as Engine\n"
        "from .helpers import build as build\n",
        encoding="utf-8",
    )
    (pkg / "engine.py").write_text(
        "class Engine:\n"
        "    def run(self) -> int:\n"
        "        return 1\n\n"
        "def inferred_helper() -> str:\n"
        '    return "ok"\n',
        encoding="utf-8",
    )
    (pkg / "helpers.py").write_text(
        '__all__ = ["build"]\n'
        "def build() -> None:\n    pass\n"
        "def _internal_only() -> None:\n    pass\n",
        encoding="utf-8",
    )
    (pkg / "_private.py").write_text("def hidden_fn() -> None:\n    pass\n", encoding="utf-8")

    (tests / "conftest.py").write_text(
        "import pytest\n\n"
        '@pytest.fixture(scope="module", autouse=True)\n'
        "def shared_engine():\n"
        "    return object()\n",
        encoding="utf-8",
    )
    (tests / "test_engine.py").write_text(
        "import pytest\n"
        "import mini\n"
        "from mini import Engine\n\n"
        "class TestEngine:\n"
        "    @pytest.mark.slow\n"
        '    @pytest.mark.parametrize("x", [1, 2, 3])\n'
        "    def test_run_values(self, shared_engine, x):\n"
        "        eng = Engine()\n"
        "        assert eng.run() == 1\n"
        "        assert x > 0\n\n"
        "@pytest.mark.smoke\n"
        "def test_attr_call():\n"
        "    assert mini.build() is None\n",
        encoding="utf-8",
    )

    (repo / "README.md").write_text(
        "# Mini Library\n\n"
        "Mini provides `Engine` and `build()` for fast workflows.\n\n"
        "```python\n"
        "from mini import Engine\n"
        "Engine().run()\n"
        "```\n",
        encoding="utf-8",
    )
    (docs / "api.rst").write_text(
        "API Reference\n"
        "=============\n\n"
        ".. autoclass:: mini.engine.Engine\n"
        ".. autofunction:: build\n",
        encoding="utf-8",
    )

    _git_commit_all(repo)
    scan = scan_repository(repo)
    ast_res = analyze_python_sources(scan)
    docs_inv = analyze_documentation(
        scan,
        ast_res,
        analyzer_config=AnalyzerConfig(max_excerpt_chars=120, max_doc_excerpts_per_file=5),
    )
    test_inv, mappings, test_errs = analyze_tests(scan, ast_res)
    api_inv = analyze_public_api(ast_res, docs_inv)

    assert test_errs == ()
    assert test_inv.total_test_files == 1
    assert test_inv.total_fixtures == 1
    assert test_inv.total_static_test_functions == 2
    assert test_inv.total_parametrized_tests == 1
    assert test_inv.marker_counts["slow"] == 1
    assert test_inv.marker_counts["smoke"] == 1

    t_file = [tf for tf in test_inv.test_files if not tf.is_conftest][0]
    run_tc = [tc for tc in t_file.test_functions if tc.name == "test_run_values"][0]
    # `x` comes from @pytest.mark.parametrize and must NOT be misclassified as a fixture.
    assert run_tc.fixtures_used == ("shared_engine",)
    assert run_tc.assertion_count == 2

    # Traceable mapping checks
    map_keys = {(m.source_module, m.source_symbol): m for m in mappings}
    assert ("mini.engine", "Engine") in map_keys
    assert map_keys[("mini.engine", "Engine")].confidence == "high"
    assert map_keys[("mini.engine", "Engine")].relationship_type == "extracted_import"
    assert ("mini.helpers", "build") in map_keys

    # Documentation checks
    assert docs_inv.total_documents == 2
    assert docs_inv.total_code_examples == 1
    assert "Engine" in docs_inv.documented_symbols
    assert "build" in docs_inv.documented_symbols

    # Public API distinguishes explicit vs inferred
    assert "mini.engine.Engine" in api_inv.explicit_exports
    assert "mini.helpers.build" in api_inv.explicit_exports
    assert "mini.engine.inferred_helper" in api_inv.inferred_public_apis
    assert "mini._private.hidden_fn" not in api_inv.explicit_exports
    assert "mini._private.hidden_fn" not in api_inv.inferred_public_apis
