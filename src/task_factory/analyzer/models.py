"""Typed, deterministic, JSON-serializable models for the Repository Intelligence Profile."""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Literal

SCHEMA_VERSION = "2.1.0"

FileCategory = Literal[
    "source",
    "test",
    "docs",
    "config",
    "example",
    "ci",
    "asset",
    "other",
]
SymbolKind = Literal["class", "function", "async_function", "method", "async_method"]
DefinitionKind = Literal["overload", "implementation"]
Visibility = Literal["public", "private"]
ParameterKind = Literal[
    "positional_only",
    "positional_or_keyword",
    "var_positional",
    "keyword_only",
    "var_keyword",
]
ImportKind = Literal["internal", "external", "stdlib", "relative", "unresolved"]
ImportScope = Literal["module", "class", "function"]
MappingConfidence = Literal["high", "medium", "low"]
MappingRelationship = Literal[
    "extracted_import",
    "inferred_reference",
    "inferred_naming",
]
MappingScope = Literal["function", "file", "naming"]
ExposureType = Literal[
    "explicit_all",
    "package_reexport",
    "inferred_package_import",
    "public_definition",
    "doc_referenced",
]
ProjectLayout = Literal["src_layout", "flat_layout", "mixed", "unknown"]
IssueSeverity = Literal["warning", "error"]
AnalysisStatus = Literal["complete", "partial", "failed"]


def _serialize(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {
            str(k): _serialize(v)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_serialize(item) for item in value]
    return value


@dataclass(frozen=True)
class AnalysisIssue:
    """Warning or non-fatal analysis error encountered during static inspection."""

    severity: IssueSeverity
    code: str
    message: str
    path: str | None = None
    line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrackedFileInfo:
    """Metadata and classification for a single Git-tracked repository file."""

    path: str
    category: FileCategory
    language: str | None
    size_bytes: int
    line_count: int | None
    is_binary: bool
    skipped_reason: str | None = None
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RepositoryMetadata:
    """Extracted packaging, layout, license, and test configuration metadata."""

    package_name: str | None
    package_version: str | None
    description: str | None
    requires_python: str | None
    build_backend: str | None
    build_requires: tuple[str, ...]
    dependencies: tuple[str, ...]
    optional_dependencies: dict[str, tuple[str, ...]]
    dependency_groups: dict[str, tuple[str, ...]]
    license_text: str | None
    license_files: tuple[str, ...]
    pytest_config: dict[str, Any] | None
    repository_commit: str
    repository_origin: str | None
    project_layout: ProjectLayout
    source_roots: tuple[str, ...]
    package_names: tuple[str, ...]
    unavailable_fields: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class ParameterInfo:
    """Typed representation of a single function or method parameter."""

    name: str
    kind: ParameterKind
    annotation: str | None
    default: str | None
    has_default: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SymbolInfo:
    """Extracted AST definition for a class, function, async function, or method."""

    definition_id: str
    logical_symbol_id: str
    name: str
    qualified_name: str
    kind: SymbolKind
    definition_kind: DefinitionKind
    is_overload: bool
    module_name: str
    path: str
    start_line: int
    end_line: int
    col_offset: int
    visibility: Visibility
    parent_symbol: str | None
    is_nested: bool
    decorators: tuple[str, ...]
    bases: tuple[str, ...]
    parameters: tuple[ParameterInfo, ...]
    return_annotation: str | None
    signature_text: str | None
    docstring: str | None

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class ImportStatement:
    """Static import statement extracted from Python AST."""

    module: str | None
    names: tuple[str, ...]
    aliases: dict[str, str]
    level: int
    is_relative: bool
    is_type_checking_only: bool
    scope: ImportScope
    line: int

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class ModuleAnalysis:
    """Module-level static AST summary."""

    module_name: str
    path: str
    is_package_init: bool
    is_primary_package: bool
    line_count: int
    docstring: str | None
    all_exports: tuple[str, ...] | None
    all_exports_dynamic: bool
    imports: tuple[ImportStatement, ...]
    syntax_error: str | None
    symbol_count: int

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class ModuleDependencyEdge:
    """Directed dependency edge from one module to an internal or external target."""

    source_module: str
    target_module: str
    import_kind: ImportKind
    imported_names: tuple[str, ...]
    is_relative: bool
    is_type_checking_only: bool
    line: int

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class ModuleDependencyNode:
    """Per-module incoming and outgoing dependency summary."""

    module_name: str
    path: str
    internal_outgoing: tuple[str, ...]
    internal_incoming: tuple[str, ...]
    external_dependencies: tuple[str, ...]
    stdlib_dependencies: tuple[str, ...]
    unresolved_imports: tuple[str, ...]
    outgoing_count: int
    incoming_count: int

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class UnresolvedImportRecord:
    """Explicit record of an import that could not be statically resolved."""

    source_module: str
    source_path: str
    target: str
    reason: str
    line: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DependencyGraph:
    """Complete static module dependency graph."""

    nodes: tuple[ModuleDependencyNode, ...]
    edges: tuple[ModuleDependencyEdge, ...]
    circular_dependencies: tuple[tuple[str, ...], ...]
    external_packages: tuple[str, ...]
    unresolved_imports: tuple[UnresolvedImportRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class TestCaseInfo:
    """Statically discovered pytest test function or method definition."""

    test_id: str
    name: str
    qualified_name: str
    path: str
    start_line: int
    end_line: int
    test_class: str | None
    is_async: bool
    fixtures_used: tuple[str, ...]
    markers: tuple[str, ...]
    parametrize_calls: tuple[str, ...]
    assertion_count: int
    referenced_symbols: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class FixtureInfo:
    """Statically extracted pytest fixture definition."""

    name: str
    path: str
    start_line: int
    end_line: int
    scope: str
    autouse: bool
    params_count: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TestFileAnalysis:
    """Static AST analysis of a single pytest test or conftest file."""

    path: str
    module_name: str
    is_conftest: bool
    test_classes: tuple[str, ...]
    test_functions: tuple[TestCaseInfo, ...]
    fixtures: tuple[FixtureInfo, ...]
    imported_source_modules: tuple[str, ...]
    imported_source_symbols: tuple[str, ...]
    referenced_source_symbols: tuple[str, ...]
    markers: tuple[str, ...]
    syntax_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class TestInventory:
    """Aggregated static test suite inventory."""

    test_files: tuple[TestFileAnalysis, ...]
    conftest_files: tuple[str, ...]
    non_test_files_under_tests: tuple[str, ...]
    total_test_files: int
    total_static_test_functions: int
    total_test_classes: int
    total_fixtures: int
    total_parametrized_tests: int
    marker_counts: dict[str, int]
    preserved_pytest_config: dict[str, Any] | None
    collection_note: str

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class TestToSourceMapping:
    """Traceable static mapping between a source module/symbol and a test file."""

    source_module: str
    source_symbol: str | None
    logical_symbol_id: str | None
    target_definition_ids: tuple[str, ...]
    test_file: str
    test_functions: tuple[str, ...]
    mapping_scope: MappingScope
    confidence: MappingConfidence
    relationship_type: MappingRelationship
    evidence: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class DocHeading:
    """Extracted section heading from documentation."""

    level: int
    text: str
    line: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocCodeExample:
    """Extracted code block from documentation or example README."""

    language: str | None
    line: int
    snippet: str
    referenced_symbols: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class DocExcerpt:
    """Bounded excerpt extracted from tracked documentation."""

    path: str
    start_line: int
    end_line: int
    heading: str | None
    text: str
    kind: Literal["overview", "feature_description", "api_reference", "changelog_entry"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocumentAnalysis:
    """Static summary of a single documentation file."""

    path: str
    doc_type: Literal["readme", "api_docs", "changelog", "guide", "example_doc", "other"]
    format: Literal["markdown", "rst", "plaintext"]
    line_count: int
    headings: tuple[DocHeading, ...]
    code_examples: tuple[DocCodeExample, ...]
    api_references: tuple[str, ...]
    referenced_symbols: tuple[str, ...]
    excerpts: tuple[DocExcerpt, ...]
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class DocumentationInventory:
    """Aggregated documentation inventory across the repository."""

    documents: tuple[DocumentAnalysis, ...]
    total_documents: int
    total_code_examples: int
    documented_symbols: tuple[str, ...]
    omitted_documents: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class PublicApiEntry:
    """Explicit or inferred public API surface entry."""

    name: str
    qualified_name: str
    logical_symbol_id: str | None
    definition_ids: tuple[str, ...]
    module_name: str
    source_path: str
    symbol_kind: Literal[
        "class",
        "function",
        "async_function",
        "method",
        "async_method",
        "reexport",
        "unknown",
    ]
    exposure_type: ExposureType
    is_explicitly_exported: bool
    exported_from: tuple[str, ...]
    doc_references: tuple[str, ...]
    evidence: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class PublicApiInventory:
    """Distinguished explicit exports and inferred public APIs."""

    entries: tuple[PublicApiEntry, ...]
    explicit_exports: tuple[str, ...]
    inferred_public_apis: tuple[str, ...]
    unresolved_dynamic_exports: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class AnalysisStatistics:
    """Measured quantitative counts across the repository."""

    total_tracked_files: int
    files_by_category: dict[str, int]
    binary_files: int
    skipped_files: int
    total_source_lines: int
    total_modules: int
    total_symbols: int
    unique_logical_symbols_count: int
    overload_definitions_count: int
    implementation_definitions_count: int
    classes_count: int
    functions_count: int
    async_functions_count: int
    methods_count: int
    async_methods_count: int
    internal_dependency_edges: int
    external_packages_count: int
    circular_dependency_groups: int
    unresolved_imports_count: int
    explicit_public_api_count: int
    inferred_public_api_count: int
    test_files_count: int
    static_test_functions_count: int
    fixtures_count: int
    test_mappings_count: int
    documentation_files_count: int
    syntax_error_files: int

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class RepositoryProfile:
    """Deterministic, JSON-serializable Repository Intelligence Profile."""

    schema_version: str
    analysis_status: AnalysisStatus
    repository_id: str
    repository_name: str
    base_commit: str
    metadata: RepositoryMetadata
    files: tuple[TrackedFileInfo, ...]
    modules: tuple[ModuleAnalysis, ...]
    symbols: tuple[SymbolInfo, ...]
    dependency_graph: DependencyGraph
    public_api: PublicApiInventory
    tests: TestInventory
    test_mappings: tuple[TestToSourceMapping, ...]
    documentation: DocumentationInventory
    statistics: AnalysisStatistics
    warnings: tuple[AnalysisIssue, ...]
    errors: tuple[AnalysisIssue, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class AnalysisRunMetadata:
    """Non-deterministic execution metadata separated from `RepositoryProfile`."""

    generated_at_utc: str
    duration_ms: float
    python_version: str
    platform: str
    isolated_workspace_used: bool
    profile_path: str
    summary_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisExecutionReport:
    """Combined return value of running the Phase 2 analysis orchestrator."""

    profile: RepositoryProfile
    runtime: AnalysisRunMetadata
    status: AnalysisStatus = "complete"
    ok: bool = field(default=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "profile": self.profile.to_dict(),
            "runtime_metadata": self.runtime.to_dict(),
        }
