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
        "from .helpers import build as build\n"
        "from .helpers import unaliased_pkg_import\n\n"
        "def __getattr__(name: str) -> object:\n"
        "    if name == 'LazyOnly':\n"
        "        from .helpers import _lazy_internal\n"
        "        return _lazy_internal\n"
        "    raise AttributeError(name)\n",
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
        "def unaliased_pkg_import() -> None:\n    pass\n"
        "def _lazy_internal() -> None:\n    pass\n"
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
        "from mini import Engine\n"
        "from mini.helpers import unaliased_pkg_import\n\n"
        "def _helper_only():\n"
        "    return unaliased_pkg_import()\n\n"
        "class TestEngine:\n"
        "    @pytest.mark.slow\n"
        '    @pytest.mark.parametrize("x", [1, 2, 3])\n'
        "    def test_run_values(self, shared_engine, x):\n"
        "        eng = Engine()\n"
        "        assert eng.run() == 1\n"
        "        assert x > 0\n\n"
        "    def test_unrelated_case(self):\n"
        "        assert True\n\n"
        "@pytest.mark.smoke\n"
        "def test_attr_call():\n"
        "    assert mini.build() is None\n",
        encoding="utf-8",
    )
    (tests / "test_helpers.py").write_text(
        "def test_smoke():\n    assert 1 == 1\n",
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
    (docs / "api.md").write_text(
        "# API Reference\n\n"
        "```{currentmodule} mini\n"
        "```\n\n"
        "```{contents}\n"
        ":depth: 1\n"
        "```\n\n"
        "```{eval-rst}\n"
        ".. autoclass:: Engine\n"
        "```\n\n"
        "```{eval-rst}\n"
        ".. autofunction:: build\n"
        "```\n\n"
        "```{code-block} python\n"
        "build()\n"
        "```\n",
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
    assert test_inv.total_test_files == 2
    assert test_inv.total_fixtures == 1
    assert test_inv.total_static_test_functions == 4
    assert test_inv.total_parametrized_tests == 1
    assert test_inv.marker_counts["slow"] == 1
    assert test_inv.marker_counts["smoke"] == 1

    t_file = [tf for tf in test_inv.test_files if tf.path == "tests/test_engine.py"][0]
    run_tc = [tc for tc in t_file.test_functions if tc.name == "test_run_values"][0]
    assert run_tc.fixtures_used == ("shared_engine",)
    assert run_tc.assertion_count == 2

    # Mapping precision checks (Fix 3):
    map_by_key = {(m.test_file, m.source_module, m.source_symbol): m for m in mappings}

    # Engine is directly called ONLY inside TestEngine.test_run_values (NOT test_unrelated_case / test_attr_call)
    eng_map = map_by_key[("tests/test_engine.py", "mini.engine", "Engine")]
    assert eng_map.mapping_scope == "function"
    assert eng_map.test_functions == ("TestEngine.test_run_values",)
    assert eng_map.confidence == "high"
    assert eng_map.relationship_type == "extracted_import"
    assert len(eng_map.target_definition_ids) == 1

    # unaliased_pkg_import is used ONLY in `_helper_only()`, NOT in any test_* function -> test_functions MUST be empty!
    helper_map = map_by_key[("tests/test_engine.py", "mini.helpers", "unaliased_pkg_import")]
    assert helper_map.mapping_scope == "file"
    assert helper_map.test_functions == ()

    # test_helpers.py only matches mini.helpers by filename -> mapping_scope=="naming", test_functions==()
    naming_map = map_by_key[("tests/test_helpers.py", "mini.helpers", None)]
    assert naming_map.mapping_scope == "naming"
    assert naming_map.test_functions == ()
    assert naming_map.relationship_type == "inferred_naming"

    # MyST Documentation checks (Fix 7):
    assert docs_inv.total_documents == 2
    api_doc = [d for d in docs_inv.documents if d.path == "docs/api.md"][0]
    assert "mini" in api_doc.api_references
    assert "Engine" in api_doc.api_references
    assert "mini.Engine" in api_doc.api_references
    assert "build" in api_doc.api_references
    assert "mini.build" in api_doc.api_references
    # Directive blocks `{currentmodule}`, `{contents}`, `{eval-rst}` must NOT appear as code examples,
    # whereas `{code-block} python` MUST appear!
    assert len(api_doc.code_examples) == 1
    assert api_doc.code_examples[0].language == "python"
    assert "build()" in api_doc.code_examples[0].snippet

    # Public API precision checks (Fix 6):
    api_entries = {f"{e.module_name}.{e.qualified_name}": e for e in api_inv.entries}
    assert api_entries["mini.engine.Engine"].is_explicitly_exported is True
    assert api_entries["mini.engine.Engine"].exposure_type == "package_reexport"
    assert api_entries["mini.helpers.build"].is_explicitly_exported is True
    assert api_entries["mini.helpers.build"].exposure_type == "explicit_all"

    # Unaliased import in __init__.py is NOT explicit!
    assert api_entries["mini.helpers.unaliased_pkg_import"].is_explicitly_exported is False
    assert api_entries["mini.helpers.unaliased_pkg_import"].exposure_type == "inferred_package_import"
    assert "mini.helpers.unaliased_pkg_import" in api_inv.inferred_public_apis
    assert "mini.helpers.unaliased_pkg_import" not in api_inv.explicit_exports

    # Function-scoped import inside __getattr__ must NOT become an exported/inferred package API!
    assert "mini.helpers._lazy_internal" not in api_entries
    assert "mini.engine.inferred_helper" in api_inv.inferred_public_apis
    assert "mini._private.hidden_fn" not in api_entries
