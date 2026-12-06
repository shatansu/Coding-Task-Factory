"""Unit tests for Phase 2 Python AST and Static Dependency Analyzers."""

from __future__ import annotations

import subprocess
from pathlib import Path

from task_factory.analyzer.ast_analyzer import analyze_python_sources
from task_factory.analyzer.dependency_analyzer import build_dependency_graph
from task_factory.analyzer.scanner import scan_repository


def _git_commit_all(repo: Path) -> None:
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], stdin=subprocess.DEVNULL, capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], stdin=subprocess.DEVNULL, capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], stdin=subprocess.DEVNULL, capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], stdin=subprocess.DEVNULL, capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], stdin=subprocess.DEVNULL, capture_output=True, check=True)


def test_ast_analyzer_extracts_nested_async_signatures_and_handles_syntax_errors(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "ast-repo"
    pkg = repo / "src" / "demo"
    pkg.mkdir(parents=True)

    (pkg / "__init__.py").write_text(
        '"""Demo package."""\n'
        "from .core import Outer\n"
        '__all__ = ["Outer"]\n',
        encoding="utf-8",
    )
    (pkg / "core.py").write_text(
        '"""Core module."""\n'
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Outer(object):\n"
        '    """Outer class doc."""\n'
        "    class Inner:\n"
        "        def inner_method(self) -> None:\n"
        "            pass\n\n"
        "    async def fetch(self, url: str, /, timeout: int = 5, *args: str, strict: bool = True, **kw: object) -> bytes:\n"
        '        """Fetch bytes."""\n'
        "        def _helper(x: int) -> int:\n"
        "            return x + 1\n"
        '        return b""\n\n'
        "async def top_async(flag: bool = False) -> str:\n"
        '    return ""\n\n'
        "def _private_fn() -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    (pkg / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")

    _git_commit_all(repo)
    scan = scan_repository(repo)
    ast_res = analyze_python_sources(scan)

    assert len(ast_res.errors) == 1
    assert ast_res.errors[0].code == "AST_SYNTAX_ERROR"
    assert ast_res.errors[0].path == "src/demo/broken.py"

    mods = {m.module_name: m for m in ast_res.modules}
    assert mods["demo"].all_exports == ("Outer",)
    assert mods["demo.broken"].syntax_error is not None

    syms = {s.qualified_name: s for s in ast_res.symbols if s.module_name == "demo.core"}
    assert syms["Outer"].kind == "class"
    assert syms["Outer"].bases == ("object",)
    assert syms["Outer"].decorators == ("dataclass",)
    assert syms["Outer"].docstring == "Outer class doc."
    assert syms["Outer"].is_nested is False

    assert syms["Outer.Inner"].kind == "class"
    assert syms["Outer.Inner"].is_nested is True
    assert syms["Outer.Inner"].parent_symbol == "Outer"
    assert syms["Outer.Inner.inner_method"].is_nested is True

    fetch_sym = syms["Outer.fetch"]
    assert fetch_sym.kind == "async_method"
    assert fetch_sym.return_annotation == "bytes"
    assert [p.kind for p in fetch_sym.parameters] == [
        "positional_only",
        "positional_only",
        "positional_or_keyword",
        "var_positional",
        "keyword_only",
        "var_keyword",
    ]
    assert fetch_sym.parameters[2].default == "5"
    assert fetch_sym.parameters[4].default == "True"
    assert "async def fetch" in (fetch_sym.signature_text or "")

    assert syms["Outer.fetch.<locals>._helper"].is_nested is True
    assert syms["Outer.fetch.<locals>._helper"].visibility == "private"
    assert syms["top_async"].kind == "async_function"
    assert syms["_private_fn"].visibility == "private"


def test_ast_analyzer_preserves_overloads_conditional_defs_and_unique_definition_ids(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "overload-repo"
    pkg = repo / "src" / "ov"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text(
        "import sys\n"
        "import typing as t\n"
        "from typing import overload\n\n"
        "class Box:\n"
        "    @t.overload\n"
        "    def parse(self, raw: bytes) -> bytes: ...\n\n"
        "    @overload\n"
        "    def parse(self, raw: str) -> str: ...\n\n"
        "    def parse(self, raw: bytes | str) -> bytes | str:\n"
        "        return raw\n\n"
        "if sys.platform == 'win32':\n"
        "    def platform_encoding() -> str:\n"
        "        return 'utf-8'\n"
        "else:\n"
        "    def platform_encoding() -> str:\n"
        "        return 'ascii'\n",
        encoding="utf-8",
    )
    _git_commit_all(repo)

    scan = scan_repository(repo)
    ast_res = analyze_python_sources(scan)
    mod_syms = [s for s in ast_res.symbols if s.module_name == "ov.mod"]

    # Must preserve all 3 `Box.parse` definitions + 2 conditional `platform_encoding` defs + `Box` = 6
    assert len(mod_syms) == 6
    def_ids = [s.definition_id for s in mod_syms]
    assert len(set(def_ids)) == len(mod_syms)

    parse_defs = [s for s in mod_syms if s.qualified_name == "Box.parse"]
    assert len(parse_defs) == 3
    assert {s.logical_symbol_id for s in parse_defs} == {"ov.mod:Box.parse"}
    assert [s.definition_kind for s in parse_defs] == ["overload", "overload", "implementation"]
    assert [s.is_overload for s in parse_defs] == [True, True, False]

    plat_defs = [s for s in mod_syms if s.qualified_name == "platform_encoding"]
    assert len(plat_defs) == 2
    assert {s.logical_symbol_id for s in plat_defs} == {"ov.mod:platform_encoding"}
    assert all(s.definition_kind == "implementation" for s in plat_defs)


def test_dependency_analyzer_classifies_relative_external_cycles_and_unresolved(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "dep-repo"
    pkg = repo / "src" / "graphpkg"
    sub = pkg / "sub"
    sub.mkdir(parents=True)

    (pkg / "__init__.py").write_text("from . import a\n", encoding="utf-8")
    (pkg / "a.py").write_text(
        "import json\n"
        "import requests\n"
        "from typing import TYPE_CHECKING\n"
        "from .b import func_b\n"
        "if TYPE_CHECKING:\n"
        "    from .c import OnlyType\n",
        encoding="utf-8",
    )
    (pkg / "b.py").write_text(
        "from .a import something\n"
        "def func_b() -> None:\n    pass\n",
        encoding="utf-8",
    )
    (pkg / "c.py").write_text(
        "from .a import OnlyRuntime\n"
        "from ...outside import bad\n"
        "from graphpkg.nonexistent import ghost\n"
        "class OnlyType:\n    pass\n",
        encoding="utf-8",
    )
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (sub / "leaf.py").write_text("from ..b import func_b\n", encoding="utf-8")

    _git_commit_all(repo)
    scan = scan_repository(repo)
    ast_res = analyze_python_sources(scan)
    graph = build_dependency_graph(ast_res)

    nodes = {n.module_name: n for n in graph.nodes}
    assert "graphpkg.b" in nodes["graphpkg.a"].internal_outgoing
    assert "requests" in nodes["graphpkg.a"].external_dependencies
    assert "json" in nodes["graphpkg.a"].stdlib_dependencies
    assert "graphpkg.b" in nodes["graphpkg.sub.leaf"].internal_outgoing

    # Runtime cycle between a and b detected; c is NOT part of runtime cycle because a->c is TYPE_CHECKING only.
    assert ("graphpkg.a", "graphpkg.b") in graph.circular_dependencies
    assert ("graphpkg.a", "graphpkg.b", "graphpkg.c") not in graph.circular_dependencies

    unresolved_targets = {u.target for u in graph.unresolved_imports}
    assert "...outside" in unresolved_targets
    assert "graphpkg.nonexistent" in unresolved_targets
    assert graph.external_packages == ("requests",)
