"""Deterministic Repository Intelligence Profile builder and Markdown summary renderer."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from task_factory.analyzer.ast_analyzer import AstAnalysisResult
from task_factory.analyzer.models import AnalysisIssue
from task_factory.analyzer.models import AnalysisStatistics
from task_factory.analyzer.models import AnalysisStatus
from task_factory.analyzer.models import DependencyGraph
from task_factory.analyzer.models import DocumentationInventory
from task_factory.analyzer.models import PublicApiInventory
from task_factory.analyzer.models import RepositoryMetadata
from task_factory.analyzer.models import RepositoryProfile
from task_factory.analyzer.models import SCHEMA_VERSION
from task_factory.analyzer.models import TestInventory
from task_factory.analyzer.models import TestToSourceMapping
from task_factory.analyzer.scanner import RepositoryScanResult

DEFAULT_LIMITATIONS: tuple[str, ...] = (
    "Static AST analysis only: target repository code is never imported or executed.",
    "Dynamic runtime imports (importlib), monkeypatching, and metaclass-generated methods are not resolved.",
    "Dynamic __all__ mutations or runtime-constructed exports cannot be statically enumerated.",
    "Static test counts represent test function/method definitions, not runtime parametrized cases or pytest deselections.",
    "Test-to-source mappings reflect static AST import/reference/naming evidence, not runtime test coverage; test_functions is empty when no function-level AST evidence exists.",
)


def build_repository_profile(
    *,
    repo_dir_name: str,
    base_commit: str,
    scan_result: RepositoryScanResult,
    metadata: RepositoryMetadata,
    ast_result: AstAnalysisResult,
    dependency_graph: DependencyGraph,
    public_api: PublicApiInventory,
    tests: TestInventory,
    test_mappings: tuple[TestToSourceMapping, ...],
    documentation: DocumentationInventory,
    warnings: tuple[AnalysisIssue, ...] = (),
    errors: tuple[AnalysisIssue, ...] = (),
) -> RepositoryProfile:
    """Assemble the deterministic `RepositoryProfile` from all analyzer outputs."""
    repo_name = metadata.package_name or repo_dir_name
    repo_id = f"{repo_name}@{base_commit[:12]}"

    cat_counts = Counter(f.category for f in scan_result.files)
    sym_counts = Counter(s.kind for s in ast_result.symbols)
    total_source_lines = sum(m.line_count for m in ast_result.modules)
    internal_edges = sum(
        1 for e in dependency_graph.edges if e.import_kind in {"internal", "relative"}
    )
    unique_logical_symbols = len({s.logical_symbol_id for s in ast_result.symbols})
    overload_defs = sum(1 for s in ast_result.symbols if s.is_overload)
    impl_defs = len(ast_result.symbols) - overload_defs

    stats = AnalysisStatistics(
        total_tracked_files=len(scan_result.files),
        files_by_category=dict(sorted(cat_counts.items())),
        binary_files=sum(1 for f in scan_result.files if f.is_binary),
        skipped_files=sum(1 for f in scan_result.files if f.skipped_reason is not None),
        total_source_lines=total_source_lines,
        total_modules=len(ast_result.modules),
        total_symbols=len(ast_result.symbols),
        unique_logical_symbols_count=unique_logical_symbols,
        overload_definitions_count=overload_defs,
        implementation_definitions_count=impl_defs,
        classes_count=sym_counts.get("class", 0),
        functions_count=sym_counts.get("function", 0),
        async_functions_count=sym_counts.get("async_function", 0),
        methods_count=sym_counts.get("method", 0),
        async_methods_count=sym_counts.get("async_method", 0),
        internal_dependency_edges=internal_edges,
        external_packages_count=len(dependency_graph.external_packages),
        circular_dependency_groups=len(dependency_graph.circular_dependencies),
        unresolved_imports_count=len(dependency_graph.unresolved_imports),
        explicit_public_api_count=len(public_api.explicit_exports),
        inferred_public_api_count=len(public_api.inferred_public_apis),
        test_files_count=tests.total_test_files,
        static_test_functions_count=tests.total_static_test_functions,
        fixtures_count=tests.total_fixtures,
        test_mappings_count=len(test_mappings),
        documentation_files_count=documentation.total_documents,
        syntax_error_files=sum(1 for m in ast_result.modules if m.syntax_error is not None)
        + sum(1 for tf in tests.test_files if tf.syntax_error is not None),
    )

    sorted_warnings = tuple(
        sorted(warnings, key=lambda w: (w.code, w.path or "", w.line or 0, w.message))
    )
    sorted_errors = tuple(
        sorted(errors, key=lambda e: (e.code, e.path or "", e.line or 0, e.message))
    )

    valid_source_modules = sum(1 for m in ast_result.modules if m.syntax_error is None)
    status = _determine_analysis_status(
        total_tracked_files=stats.total_tracked_files,
        total_source_modules=stats.total_modules,
        valid_source_modules=valid_source_modules,
        errors=sorted_errors,
        warnings=sorted_warnings,
    )

    return RepositoryProfile(
        schema_version=SCHEMA_VERSION,
        analysis_status=status,
        repository_id=repo_id,
        repository_name=repo_name,
        base_commit=base_commit.lower(),
        metadata=metadata,
        files=scan_result.files,
        modules=ast_result.modules,
        symbols=ast_result.symbols,
        dependency_graph=dependency_graph,
        public_api=public_api,
        tests=tests,
        test_mappings=test_mappings,
        documentation=documentation,
        statistics=stats,
        warnings=sorted_warnings,
        errors=sorted_errors,
        limitations=DEFAULT_LIMITATIONS,
    )


def _determine_analysis_status(
    *,
    total_tracked_files: int,
    total_source_modules: int,
    valid_source_modules: int,
    errors: tuple[AnalysisIssue, ...],
    warnings: tuple[AnalysisIssue, ...],
) -> AnalysisStatus:
    if total_tracked_files == 0 or total_source_modules == 0 or valid_source_modules == 0:
        return "failed"
    non_fatal_parse_warnings = any(
        w.code in {"PYPROJECT_PARSE_ERROR"} for w in warnings
    )
    if errors or non_fatal_parse_warnings:
        return "partial"
    return "complete"


def render_repository_summary_markdown(profile: RepositoryProfile) -> str:
    """Render a concise human-readable Markdown summary from measured profile stats."""
    meta = profile.metadata
    stats = profile.statistics
    lines: list[str] = [
        f"# Repository Intelligence Summary: `{profile.repository_name}`",
        "",
        f"- **Schema Version**: `{profile.schema_version}`",
        f"- **Analysis Status**: `{profile.analysis_status}`",
        f"- **Repository ID**: `{profile.repository_id}`",
        f"- **Base Commit**: `{profile.base_commit}`",
        f"- **Version**: `{meta.package_version or 'unavailable'}`",
        f"- **Origin**: `{meta.repository_origin or 'unavailable'}`",
        f"- **Layout**: `{meta.project_layout}` (source roots: `{list(meta.source_roots)}`)",
        f"- **Python Requirement**: `{meta.requires_python or 'unavailable'}`",
        f"- **Build Backend**: `{meta.build_backend or 'unavailable'}`",
        "",
        "## File Inventory",
        "",
        f"- **Total Git-tracked files**: {stats.total_tracked_files}",
        f"- **Binary files**: {stats.binary_files}",
        f"- **Skipped files**: {stats.skipped_files}",
        "",
        "| Category | Count |",
        "| --- | ---: |",
    ]
    for category, count in sorted(stats.files_by_category.items()):
        lines.append(f"| `{category}` | {count} |")

    lines.extend(
        [
            "",
            "## Python Source & Symbol Inventory",
            "",
            f"- **Source modules analyzed**: {stats.total_modules} ({stats.total_source_lines} lines)",
            f"- **Total extracted definitions**: {stats.total_symbols} "
            f"(unique logical symbols: {stats.unique_logical_symbols_count}, "
            f"overloads: {stats.overload_definitions_count}, "
            f"implementations: {stats.implementation_definitions_count})",
            f"  - Classes: {stats.classes_count}",
            f"  - Module/nested functions: {stats.functions_count}",
            f"  - Async functions: {stats.async_functions_count}",
            f"  - Methods: {stats.methods_count}",
            f"  - Async methods: {stats.async_methods_count}",
            "",
            "| Module | Lines | Symbols | Imports |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for mod in profile.modules:
        lines.append(
            f"| `{mod.module_name}` (`{mod.path}`) | {mod.line_count} | "
            f"{mod.symbol_count} | {len(mod.imports)} |"
        )

    lines.extend(
        [
            "",
            "## Static Dependency Graph",
            "",
            f"- **Internal dependency edges**: {stats.internal_dependency_edges}",
            f"- **External top-level packages**: {stats.external_packages_count} "
            f"({', '.join(profile.dependency_graph.external_packages) or 'none'})",
            f"- **Circular dependency groups (runtime non-TYPE_CHECKING)**: "
            f"{stats.circular_dependency_groups}",
            f"- **Unresolved imports**: {stats.unresolved_imports_count}",
            "",
            "### Top Modules by Incoming Dependencies",
            "",
            "| Module | Incoming | Outgoing |",
            "| --- | ---: | ---: |",
        ]
    )
    top_nodes = sorted(
        profile.dependency_graph.nodes,
        key=lambda n: (-n.incoming_count, -n.outgoing_count, n.module_name),
    )[:10]
    for node in top_nodes:
        lines.append(
            f"| `{node.module_name}` | {node.incoming_count} | {node.outgoing_count} |"
        )

    lines.extend(
        [
            "",
            "## Public API Surface",
            "",
            f"- **Explicitly exported APIs** (`__all__` or explicit re-export aliases): "
            f"{stats.explicit_public_api_count}",
            f"- **Inferred public APIs** (unaliased package imports & public definitions): "
            f"{stats.inferred_public_api_count}",
            f"- **Dynamic/unresolved export declarations**: "
            f"{len(profile.public_api.unresolved_dynamic_exports)}",
            "",
            "## Static Test Suite Inventory",
            "",
            f"- **Pytest test files**: {stats.test_files_count} "
            f"(plus {len(profile.tests.conftest_files)} `conftest.py`)",
            f"- **Non-test Python files under tests/**: "
            f"{len(profile.tests.non_test_files_under_tests)}",
            f"- **Static test function/method definitions**: {stats.static_test_functions_count}",
            f"- **Test classes**: {profile.tests.total_test_classes}",
            f"- **Fixtures**: {stats.fixtures_count}",
            f"- **Parametrized test definitions**: {profile.tests.total_parametrized_tests}",
            f"- **Test-to-source mappings**: {stats.test_mappings_count}",
            f"- **Collection note**: {profile.tests.collection_note}",
        ]
    )

    if meta.pytest_config:
        addopts = " ".join(meta.pytest_config.get("addopts", [])) or "<none>"
        lines.append(
            f"- **Preserved pytest config**: `addopts={addopts}`, "
            f"`deselects_stress_by_default={meta.pytest_config.get('deselects_stress_by_default')}`"
        )

    lines.extend(
        [
            "",
            "## Documentation Inventory",
            "",
            f"- **Analyzed documents**: {stats.documentation_files_count}",
            f"- **Extracted code examples**: {profile.documentation.total_code_examples}",
            f"- **Documented symbols referenced**: {len(profile.documentation.documented_symbols)}",
            "",
            "## Diagnostics & Limitations",
            "",
            f"- **Warnings**: {len(profile.warnings)}",
            f"- **Errors**: {len(profile.errors)}",
            f"- **Unavailable metadata fields**: "
            f"{', '.join(meta.unavailable_fields) if meta.unavailable_fields else 'none'}",
            "",
            "### Static Analysis Limitations",
            "",
        ]
    )
    for lim in profile.limitations:
        lines.append(f"- {lim}")

    lines.append("")
    return "\n".join(lines)


def write_profile_artifacts(
    profile: RepositoryProfile,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Atomically write `repository_profile.json` and `repository_summary.md`."""
    resolved_dir = output_dir.expanduser().resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)

    profile_path = resolved_dir / "repository_profile.json"
    summary_path = resolved_dir / "repository_summary.md"

    profile_json = json.dumps(profile.to_dict(), indent=2, ensure_ascii=False) + "\n"
    summary_md = render_repository_summary_markdown(profile)

    _atomic_write_text(profile_path, profile_json)
    _atomic_write_text(summary_path, summary_md)
    return profile_path, summary_path


def _atomic_write_text(target_path: Path, content: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_path, target_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
