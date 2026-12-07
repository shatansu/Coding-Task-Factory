"""Repository capability extractor combining deterministic analysis and optional AI synthesis."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from task_factory.discovery.context_retriever import WorkspaceContextRetriever
from task_factory.discovery.models import (
    DISCOVERY_SCHEMA_VERSION,
    CapabilityInventory,
    EvidenceReference,
    RepositoryCapability,
)
from task_factory.discovery.profile_loader import LoadedRepositoryProfile
from task_factory.discovery.prompts import build_capability_synthesis_prompt
from task_factory.errors import LLMProviderError
from task_factory.llm.base import LLMProvider
from task_factory.llm.models import LLMRequest
from task_factory.logging import get_logger, log_event

LOGGER = get_logger("task_factory.discovery.capabilities")


def _derive_area_id(module_name: str, is_package_init: bool, line_count: int) -> str:
    """Group Python modules generically without hardcoding any target library."""
    parts = [p for p in module_name.split(".") if p]
    if not parts:
        return "root"
    leaf = parts[-1]
    if leaf.startswith("_") and not (leaf.startswith("__") and leaf.endswith("__")):
        # Collapse small private helper modules into an internal/platform utilities area.
        return "internal_utilities" if line_count < 300 else f"{parts[0]}_{leaf}"
    if is_package_init and len(parts) == 1:
        return "package_entrypoint"
    if len(parts) >= 2:
        return parts[-1] if len(parts) == 2 else ".".join(parts[1:3])
    return module_name


def _first_sentence(text: str | None, fallback: str) -> str:
    if not text:
        return fallback
    cleaned = " ".join(line.strip() for line in text.strip().splitlines() if line.strip())
    if not cleaned:
        return fallback
    return cleaned[:220]


def extract_deterministic_capabilities(
    profile: LoadedRepositoryProfile,
    retriever: WorkspaceContextRetriever,
) -> CapabilityInventory:
    """Extract grounded capability areas directly from the verified Phase 2 profile."""
    grouped_modules: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for mod in sorted(profile.modules, key=lambda m: str(m.get("module_name", ""))):
        if mod.get("syntax_error"):
            continue
        mod_name = str(mod.get("module_name") or "").strip()
        if not mod_name:
            continue
        area_id = _derive_area_id(
            mod_name,
            bool(mod.get("is_package_init")),
            int(mod.get("line_count") or 0),
        )
        grouped_modules[area_id].append(mod)

    capabilities: list[RepositoryCapability] = []
    for area_id in sorted(grouped_modules):
        mods = grouped_modules[area_id]
        mod_names = sorted(str(m.get("module_name", "")) for m in mods if m.get("module_name"))
        mod_paths = [str(m.get("path", "")) for m in mods if m.get("path")]

        public_apis: list[str] = []
        def_ids: list[str] = []
        logical_ids: list[str] = []
        related_tests: set[str] = set()
        related_docs: set[str] = set()
        evidence: list[EvidenceReference] = []

        # Collect symbols deterministically for modules in this area.
        for mod_name in mod_names:
            mod_syms = sorted(
                profile.symbols_by_module.get(mod_name, []),
                key=lambda s: (int(s.get("start_line") or 0), str(s.get("definition_id", ""))),
            )
            for sym in mod_syms:
                if sym.get("is_nested"):
                    continue
                def_id = str(sym.get("definition_id") or "")
                log_id = str(sym.get("logical_symbol_id") or "")
                if def_id:
                    def_ids.append(def_id)
                if log_id and log_id not in logical_ids:
                    logical_ids.append(log_id)
                if log_id in profile.public_api_by_logical_id or (
                    sym.get("visibility") == "public" and not sym.get("is_overload")
                ):
                    qname = str(sym.get("qualified_name") or sym.get("name") or "")
                    full_api = f"{mod_name}.{qname}" if qname else mod_name
                    if full_api not in public_apis:
                        public_apis.append(full_api)

            for mapping in profile.mappings_by_source_module.get(mod_name, []):
                t_file = mapping.get("test_file")
                if isinstance(t_file, str):
                    related_tests.add(t_file)

        for entry in profile.public_api_entries:
            log_id = str(entry.get("logical_symbol_id") or "")
            if entry.get("module_name") in mod_names:
                for doc_ref in entry.get("doc_references") or []:
                    if isinstance(doc_ref, str):
                        related_docs.add(doc_ref)

        # Build verified evidence anchors directly from module/symbol spans on disk.
        for mod in mods[:2]:
            path = str(mod.get("path") or "")
            if not path:
                continue
            ok, snippet, s_line, e_line, _ = retriever.read_span(path, 1, 25, max_lines=25)
            if ok:
                evidence.append(
                    EvidenceReference(
                        file_path=path,
                        start_line=s_line,
                        end_line=e_line,
                        qualified_name=str(mod.get("module_name") or ""),
                        source_kind="source_code",
                        snippet=snippet[:300],
                        rationale=f"Module entrypoint defining part of capability area '{area_id}'.",
                        verified=True,
                        verification_note="Verified from Phase 2 module inventory and base-commit file.",
                    )
                )

        first_doc = next((m.get("docstring") for m in mods if m.get("docstring")), None)
        summary = _first_sentence(
            str(first_doc) if first_doc else None,
            fallback=(
                f"Subsystem covering {', '.join(mod_names[:3])}"
                + (f" (+{len(mod_names) - 3} more)" if len(mod_names) > 3 else "")
            ),
        )

        # Heuristic deterministic seams visible from public classes/functions.
        top_classes = [
            f"{s.get('module_name')}.{s.get('qualified_name')}"
            for m_name in mod_names
            for s in profile.symbols_by_module.get(m_name, [])
            if s.get("kind") == "class" and s.get("visibility") == "public" and not s.get("is_nested")
        ][:5]
        extension_seams = (
            [f"Class/method extensibility around {cls_name}" for cls_name in top_classes]
            if top_classes
            else [f"Module-level API extension in {', '.join(mod_names[:2])}"]
        )

        capabilities.append(
            RepositoryCapability(
                capability_id=f"cap-{area_id.replace('.', '-')}",
                name=area_id.replace("_", " ").replace(".", " / ").title(),
                area_id=area_id,
                summary=summary,
                provenance="deterministic_extraction",
                primary_modules=mod_names,
                public_apis=public_apis[:25],
                symbol_definition_ids=def_ids[:40],
                logical_symbol_ids=logical_ids[:40],
                related_test_files=sorted(related_tests)[:15],
                related_doc_paths=sorted(related_docs)[:10],
                extension_seams=extension_seams,
                evidence=evidence,
            )
        )

    return CapabilityInventory(
        schema_version=DISCOVERY_SCHEMA_VERSION,
        repository_name=profile.repository_name,
        base_commit=profile.base_commit,
        source_profile_schema_version=profile.schema_version,
        source_analysis_status=profile.analysis_status,
        extraction_note=(
            "Capabilities with provenance='deterministic_extraction' are derived purely from "
            "the static Phase 2 profile; AI-synthesized descriptions/seams (if present) are "
            "labeled 'ai_inferred' separately."
        ),
        capabilities=capabilities,
        llm_synthesis_used=False,
    )


def enrich_capabilities_with_llm(
    inventory: CapabilityInventory,
    *,
    retriever: WorkspaceContextRetriever,
    llm_provider: LLMProvider,
) -> CapabilityInventory:
    """Optionally add bounded AI-inferred capability summaries without mutating deterministic facts."""
    if not inventory.capabilities or llm_provider.budget.remaining_requests <= 0:
        return inventory

    bundle = retriever.retrieve(
        "architecture public api class hook option extensibility summary",
        focus_areas=[cap.area_id for cap in inventory.capabilities[:8]],
        source_kinds=("source_code", "documentation"),
    )
    messages = build_capability_synthesis_prompt(
        repository_name=inventory.repository_name,
        base_commit=inventory.base_commit,
        capabilities=inventory.capabilities[:12],
        context_bundle=bundle,
    )
    request = LLMRequest(
        messages=messages,
        purpose="capability_synthesis",
        response_format="json",
        json_required_keys=("synthesized_areas",),
    )

    try:
        response = llm_provider.generate(request)
    except LLMProviderError as exc:
        log_event(
            LOGGER,
            30,
            "discovery.capability_synthesis.skipped",
            "Skipping optional AI capability synthesis due to LLM error; retaining deterministic inventory.",
            category=exc.category,
        )
        return inventory

    payload = response.parsed_json if isinstance(response.parsed_json, dict) else {}
    synthesized = payload.get("synthesized_areas") or []
    by_area = {cap.area_id: cap for cap in inventory.capabilities}
    added_any = False

    if isinstance(synthesized, list):
        for item in synthesized:
            if not isinstance(item, dict):
                continue
            area_id = str(item.get("area_id") or "").strip()
            base_cap = by_area.get(area_id)
            if base_cap is None:
                continue
            arch_summary = str(item.get("architectural_summary") or "").strip()
            seams = [
                str(s).strip()
                for s in (item.get("extension_seams") or [])
                if isinstance(s, str) and s.strip()
            ]
            if not arch_summary and not seams:
                continue
            inventory.capabilities.append(
                RepositoryCapability(
                    capability_id=f"{base_cap.capability_id}-ai",
                    name=f"{base_cap.name} (AI Architectural Synthesis)",
                    area_id=area_id,
                    summary=arch_summary or base_cap.summary,
                    provenance="ai_inferred",
                    primary_modules=list(base_cap.primary_modules),
                    public_apis=list(base_cap.public_apis),
                    symbol_definition_ids=list(base_cap.symbol_definition_ids),
                    logical_symbol_ids=list(base_cap.logical_symbol_ids),
                    related_test_files=list(base_cap.related_test_files),
                    related_doc_paths=list(base_cap.related_doc_paths),
                    extension_seams=seams or list(base_cap.extension_seams),
                    evidence=list(base_cap.evidence),
                )
            )
            added_any = True

    inventory.llm_synthesis_used = added_any
    return inventory
