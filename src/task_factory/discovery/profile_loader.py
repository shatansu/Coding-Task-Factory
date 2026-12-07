"""Validated loader and index builder for Phase 2 Repository Intelligence Profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from task_factory.errors import DiscoveryError

SUPPORTED_PROFILE_MAJOR_PREFIX = "2."


@dataclass
class LoadedRepositoryProfile:
    """Validated, indexed view over a Phase 2 `repository_profile.json` artifact."""

    profile_path: Path
    schema_version: str
    analysis_status: str
    base_commit: str
    repository_id: str
    repository_name: str
    metadata: dict[str, Any]
    statistics: dict[str, Any]
    tracked_files: list[dict[str, Any]]
    modules: list[dict[str, Any]]
    symbols: list[dict[str, Any]]
    dependency_edges: list[dict[str, Any]]
    circular_dependencies: list[list[str]]
    test_files: list[dict[str, Any]]
    test_mappings: list[dict[str, Any]]
    documents: list[dict[str, Any]]
    public_api_entries: list[dict[str, Any]]
    warnings: list[str]
    errors: list[str]
    profile_limitations: list[str]
    discovery_limitations: list[str] = field(default_factory=list)

    # Prebuilt lookup indices for validation, novelty search, and context retrieval.
    files_by_path: dict[str, dict[str, Any]] = field(default_factory=dict)
    modules_by_path: dict[str, dict[str, Any]] = field(default_factory=dict)
    modules_by_name: dict[str, dict[str, Any]] = field(default_factory=dict)
    symbols_by_definition_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    symbols_by_logical_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    symbols_by_module: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    symbols_by_name: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    public_api_by_logical_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    test_files_by_path: dict[str, dict[str, Any]] = field(default_factory=dict)
    mappings_by_source_module: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    mappings_by_logical_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    docs_by_path: dict[str, dict[str, Any]] = field(default_factory=dict)
    edges_by_source_module: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    edges_by_target_module: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def build_indices(self) -> None:
        self.files_by_path = {
            item["path"]: item for item in self.tracked_files if isinstance(item.get("path"), str)
        }
        self.modules_by_path = {
            item["path"]: item for item in self.modules if isinstance(item.get("path"), str)
        }
        self.modules_by_name = {
            item["module_name"]: item
            for item in self.modules
            if isinstance(item.get("module_name"), str)
        }

        self.symbols_by_definition_id = {}
        self.symbols_by_logical_id = {}
        self.symbols_by_module = {}
        self.symbols_by_name = {}
        for sym in self.symbols:
            def_id = sym.get("definition_id")
            if isinstance(def_id, str) and def_id:
                self.symbols_by_definition_id[def_id] = sym
            logical_id = sym.get("logical_symbol_id")
            if isinstance(logical_id, str) and logical_id:
                self.symbols_by_logical_id.setdefault(logical_id, []).append(sym)
            mod_name = sym.get("module_name")
            if isinstance(mod_name, str) and mod_name:
                self.symbols_by_module.setdefault(mod_name, []).append(sym)
            for key in (sym.get("qualified_name"), sym.get("name")):
                if isinstance(key, str) and key:
                    self.symbols_by_name.setdefault(key, []).append(sym)
            if isinstance(mod_name, str) and isinstance(sym.get("qualified_name"), str):
                full_qname = f"{mod_name}.{sym['qualified_name']}"
                self.symbols_by_name.setdefault(full_qname, []).append(sym)

        self.public_api_by_logical_id = {
            entry["logical_symbol_id"]: entry
            for entry in self.public_api_entries
            if isinstance(entry.get("logical_symbol_id"), str)
        }
        self.test_files_by_path = {
            item["path"]: item for item in self.test_files if isinstance(item.get("path"), str)
        }

        self.mappings_by_source_module = {}
        self.mappings_by_logical_id = {}
        for mapping in self.test_mappings:
            src_mod = mapping.get("source_module")
            if isinstance(src_mod, str) and src_mod:
                self.mappings_by_source_module.setdefault(src_mod, []).append(mapping)
            logical_id = mapping.get("logical_symbol_id")
            if isinstance(logical_id, str) and logical_id:
                self.mappings_by_logical_id.setdefault(logical_id, []).append(mapping)

        self.docs_by_path = {
            doc["path"]: doc for doc in self.documents if isinstance(doc.get("path"), str)
        }

        self.edges_by_source_module = {}
        self.edges_by_target_module = {}
        for edge in self.dependency_edges:
            src = edge.get("source_module")
            dst = edge.get("target_module")
            if isinstance(src, str) and src:
                self.edges_by_source_module.setdefault(src, []).append(edge)
            if isinstance(dst, str) and dst:
                self.edges_by_target_module.setdefault(dst, []).append(edge)

    def module_name_for_path(self, rel_path: str) -> str | None:
        mod = self.modules_by_path.get(rel_path)
        return str(mod["module_name"]) if mod and mod.get("module_name") else None

    def neighbor_modules(self, module_name: str) -> list[str]:
        neighbors: set[str] = set()
        for edge in self.edges_by_source_module.get(module_name, []):
            if edge.get("import_kind") == "internal" and isinstance(edge.get("target_module"), str):
                neighbors.add(edge["target_module"])
        for edge in self.edges_by_target_module.get(module_name, []):
            if edge.get("import_kind") == "internal" and isinstance(edge.get("source_module"), str):
                neighbors.add(edge["source_module"])
        neighbors.discard(module_name)
        return sorted(neighbors)


def load_repository_profile(
    profile_path: Path,
    *,
    expected_base_commit: str | None = None,
    allow_partial_profile: bool = False,
) -> LoadedRepositoryProfile:
    """Load, verify, and index a Phase 2 `repository_profile.json` artifact."""
    resolved_path = profile_path.resolve()
    if not resolved_path.is_file():
        raise DiscoveryError(
            f"Repository profile does not exist: {resolved_path}",
            hint="Run `python -m task_factory analyze` first to generate repository_profile.json.",
        )

    try:
        raw = json.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DiscoveryError(
            f"Failed to read repository profile JSON {resolved_path}: {exc}"
        ) from exc

    if not isinstance(raw, dict):
        raise DiscoveryError(
            f"Invalid repository profile format in {resolved_path}: expected top-level JSON object."
        )

    schema_version = str(raw.get("schema_version", "")).strip()
    if not schema_version.startswith(SUPPORTED_PROFILE_MAJOR_PREFIX):
        raise DiscoveryError(
            f"Incompatible repository profile schema_version {schema_version!r} in {resolved_path}.",
            details={"schema_version": schema_version, "expected_prefix": SUPPORTED_PROFILE_MAJOR_PREFIX},
            hint="Re-run Phase 2 `python -m task_factory analyze` to generate a compatible 2.x profile.",
        )

    base_commit = str(raw.get("base_commit", "")).strip()
    if not base_commit:
        raise DiscoveryError(
            f"Repository profile {resolved_path} is missing a valid `base_commit`."
        )
    if expected_base_commit and base_commit.lower() != expected_base_commit.strip().lower():
        raise DiscoveryError(
            (
                f"Repository profile base_commit mismatch: profile has {base_commit}, "
                f"configured base_commit is {expected_base_commit}."
            ),
            details={"profile_base_commit": base_commit, "expected_base_commit": expected_base_commit},
            hint="Re-run `python -m task_factory analyze` at the configured base commit.",
        )

    analysis_status = str(raw.get("analysis_status", "")).strip()
    if analysis_status == "failed":
        raise DiscoveryError(
            f"Repository profile {resolved_path} has `analysis_status: 'failed'` and cannot be used for feature discovery.",
            details={"errors": raw.get("errors", [])},
            hint="Resolve analyzer errors and regenerate the repository profile before running discovery.",
        )
    if analysis_status not in ("complete", "partial"):
        raise DiscoveryError(
            f"Repository profile {resolved_path} has unsupported `analysis_status`: {analysis_status!r}."
        )

    discovery_limitations: list[str] = []
    if analysis_status == "partial":
        if not allow_partial_profile:
            raise DiscoveryError(
                (
                    f"Repository profile {resolved_path} has `analysis_status: 'partial'`. "
                    "Discovery refuses partial profiles by default to preserve grounding rigor."
                ),
                details={"warnings": raw.get("warnings", []), "limitations": raw.get("limitations", [])},
                hint=(
                    "Fix partial-analysis issues or pass `--allow-partial-profile` / "
                    "CTF_DISCOVERY_ALLOW_PARTIAL_PROFILE=true to continue with explicit limitation warnings."
                ),
            )
        discovery_limitations.append(
            "Source repository profile had analysis_status='partial'; some modules, symbols, or documents may have incomplete coverage."
        )

    profile_limitations = [str(x) for x in raw.get("limitations", []) if isinstance(x, str)]
    for item in profile_limitations:
        discovery_limitations.append(f"Profile limitation: {item}")

    required_sections = ("metadata", "modules", "symbols", "tests", "documentation", "public_api")
    missing_sections = [key for key in required_sections if key not in raw]
    if missing_sections:
        raise DiscoveryError(
            f"Repository profile {resolved_path} is missing required sections: {', '.join(missing_sections)}."
        )

    tests_section = raw.get("tests") or {}
    docs_section = raw.get("documentation") or {}
    dep_section = raw.get("dependency_graph") or {}
    pub_section = raw.get("public_api") or {}

    loaded = LoadedRepositoryProfile(
        profile_path=resolved_path,
        schema_version=schema_version,
        analysis_status=analysis_status,
        base_commit=base_commit,
        repository_id=str(raw.get("repository_id", "")).strip() or str(raw.get("repository_name", "")),
        repository_name=str(raw.get("repository_name", "")).strip(),
        metadata=dict(raw.get("metadata") or {}),
        statistics=dict(raw.get("statistics") or {}),
        tracked_files=list(raw.get("files") or []),
        modules=list(raw.get("modules") or []),
        symbols=list(raw.get("symbols") or []),
        dependency_edges=list(dep_section.get("edges") or []),
        circular_dependencies=[
            list(cycle) for cycle in (dep_section.get("circular_dependencies") or [])
        ],
        test_files=list(tests_section.get("test_files") or []),
        test_mappings=list(raw.get("test_mappings") or []),
        documents=list(docs_section.get("documents") or []),
        public_api_entries=list(pub_section.get("entries") or []),
        warnings=[str(x) for x in raw.get("warnings", []) if isinstance(x, str)],
        errors=[str(x) for x in raw.get("errors", []) if isinstance(x, str)],
        profile_limitations=profile_limitations,
        discovery_limitations=discovery_limitations,
    )
    loaded.build_indices()
    return loaded
