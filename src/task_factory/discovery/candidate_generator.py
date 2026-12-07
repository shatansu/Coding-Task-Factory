"""Diverse, budgeted, evidence-grounded feature candidate generation and regeneration."""

from __future__ import annotations

from typing import Any

from task_factory.discovery.context_retriever import WorkspaceContextRetriever
from task_factory.discovery.models import (
    CapabilityInventory,
    DifficultyLevel,
    EvidenceReference,
    EvidenceSourceKind,
    FeatureCandidate,
    RepositoryCapability,
)
from task_factory.discovery.prompts import build_candidate_generation_prompt
from task_factory.llm.base import LLMProvider
from task_factory.llm.models import LLMRequest
from task_factory.logging import get_logger, log_event

LOGGER = get_logger("task_factory.discovery.generator")

_VALID_SOURCE_KINDS = frozenset(
    {"source_code", "test_code", "documentation", "public_api", "dependency_graph"}
)
_VALID_DIFFICULTIES = frozenset({"easy", "medium", "hard"})


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _clamp_score(value: Any, default: float = 72.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(100.0, num))


def _parse_evidence(items: Any) -> list[EvidenceReference]:
    if not isinstance(items, list):
        return []
    refs: list[EvidenceReference] = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        file_path = str(raw.get("file_path") or "").strip().replace("\\", "/")
        if not file_path:
            continue
        start_line = raw.get("start_line")
        end_line = raw.get("end_line")
        try:
            s_int = int(start_line) if start_line is not None else None
        except (TypeError, ValueError):
            s_int = None
        try:
            e_int = int(end_line) if end_line is not None else None
        except (TypeError, ValueError):
            e_int = None
        src_kind_raw = str(raw.get("source_kind") or "source_code").strip()
        src_kind: EvidenceSourceKind = (
            src_kind_raw if src_kind_raw in _VALID_SOURCE_KINDS else "source_code"  # type: ignore[assignment]
        )
        refs.append(
            EvidenceReference(
                file_path=file_path,
                start_line=s_int,
                end_line=e_int,
                definition_id=(
                    str(raw.get("definition_id")).strip()
                    if raw.get("definition_id")
                    else None
                ),
                logical_symbol_id=(
                    str(raw.get("logical_symbol_id")).strip()
                    if raw.get("logical_symbol_id")
                    else None
                ),
                qualified_name=(
                    str(raw.get("qualified_name")).strip()
                    if raw.get("qualified_name")
                    else None
                ),
                source_kind=src_kind,
                snippet=str(raw.get("snippet") or "").strip()[:300],
                rationale=str(raw.get("rationale") or "").strip(),
                verified=False,
            )
        )
    return refs


def parse_generated_candidates(
    raw_candidates: Any,
    *,
    starting_index: int,
    generation_round: int,
    default_area_id: str,
) -> list[FeatureCandidate]:
    """Convert raw LLM JSON candidate dicts into typed `FeatureCandidate` objects."""
    if not isinstance(raw_candidates, list):
        return []

    parsed: list[FeatureCandidate] = []
    idx = starting_index
    for item in raw_candidates:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        proposed_behavior = str(item.get("proposed_behavior") or "").strip()
        if not title or not proposed_behavior:
            continue

        idx += 1
        diff_raw = str(item.get("difficulty") or "medium").strip().lower()
        difficulty: DifficultyLevel = (
            diff_raw if diff_raw in _VALID_DIFFICULTIES else "medium"  # type: ignore[assignment]
        )
        candidate_id = f"cand-{idx:03d}"

        parsed.append(
            FeatureCandidate(
                candidate_id=candidate_id,
                title=title,
                category=str(item.get("category") or "extensibility").strip(),
                repository_area=str(item.get("repository_area") or default_area_id).strip(),
                problem_statement=str(item.get("problem_statement") or "").strip(),
                proposed_behavior=proposed_behavior,
                why_new_feature=str(item.get("why_new_feature") or "").strip(),
                user_value=str(item.get("user_value") or "").strip(),
                affected_modules=_as_str_list(item.get("affected_modules")),
                affected_symbols=_as_str_list(item.get("affected_symbols")),
                affected_definition_ids=_as_str_list(item.get("affected_definition_ids")),
                affected_logical_symbol_ids=_as_str_list(
                    item.get("affected_logical_symbol_ids")
                ),
                evidence_references=_parse_evidence(item.get("evidence_references")),
                api_surface_impact=str(item.get("api_surface_impact") or "").strip(),
                backward_compatibility_notes=str(
                    item.get("backward_compatibility_notes") or ""
                ).strip(),
                acceptance_criteria=_as_str_list(item.get("acceptance_criteria")),
                edge_cases=_as_str_list(item.get("edge_cases")),
                proposed_test_strategy=str(item.get("proposed_test_strategy") or "").strip(),
                regression_risk_areas=_as_str_list(item.get("regression_risk_areas")),
                difficulty=difficulty,
                generation_round=generation_round,
                llm_useful_score=_clamp_score(item.get("practical_usefulness_score"), 72.0),
                llm_relevance_score=_clamp_score(item.get("repository_relevance_score"), 75.0),
                llm_difficulty_score=_clamp_score(item.get("evaluation_difficulty_score"), 72.0),
            )
        )
    return parsed


def _partition_capabilities_into_batches(
    capabilities: list[RepositoryCapability],
    *,
    target_total: int,
    max_batches: int,
) -> list[tuple[list[RepositoryCapability], int]]:
    """Distribute requested candidate generation evenly across distinct repository areas."""
    det_caps = [c for c in capabilities if c.provenance == "deterministic_extraction"]
    base_caps = det_caps or list(capabilities)
    if not base_caps:
        return []

    num_batches = min(max(1, max_batches), len(base_caps), max(1, (target_total + 4) // 5))
    groups: list[list[RepositoryCapability]] = [[] for _ in range(num_batches)]
    for i, cap in enumerate(base_caps):
        groups[i % num_batches].append(cap)

    per_batch = target_total // num_batches
    remainder = target_total % num_batches
    plan: list[tuple[list[RepositoryCapability], int]] = []
    for i, grp in enumerate(groups):
        count = per_batch + (1 if i < remainder else 0)
        if count > 0:
            plan.append((grp, count))
    return plan


def generate_candidate_batch(
    *,
    inventory: CapabilityInventory,
    retriever: WorkspaceContextRetriever,
    llm_provider: LLMProvider,
    focus_capabilities: list[RepositoryCapability],
    batch_count: int,
    starting_index: int,
    generation_round: int,
    existing_titles: list[str],
    rejected_titles_and_reasons: list[str] | None = None,
    purpose: str = "candidate_generation",
) -> list[FeatureCandidate]:
    """Generate a single context-grounded batch of feature candidates."""
    if not focus_capabilities or batch_count <= 0:
        return []

    focus_areas = [cap.area_id for cap in focus_capabilities]
    focus_modules = [mod for cap in focus_capabilities for mod in cap.primary_modules]
    query_terms = " ".join(
        [*focus_areas, *focus_modules, *(api for cap in focus_capabilities for api in cap.public_apis[:4])]
    )
    bundle = retriever.retrieve(
        query_terms or "public api extensibility options formatting parser",
        focus_areas=focus_areas,
        focus_modules=focus_modules,
        source_kinds=("source_code", "documentation"),
    )

    messages = build_candidate_generation_prompt(
        repository_name=inventory.repository_name,
        base_commit=inventory.base_commit,
        focus_capabilities=focus_capabilities,
        context_bundle=bundle,
        candidate_count=batch_count,
        existing_titles=existing_titles,
        rejected_titles_and_reasons=rejected_titles_and_reasons,
        generation_round=generation_round,
    )
    request = LLMRequest(
        messages=messages,
        purpose=purpose,
        response_format="json",
        json_required_keys=("candidates",),
    )
    response = llm_provider.generate(request)
    payload = response.parsed_json if isinstance(response.parsed_json, dict) else {}
    return parse_generated_candidates(
        payload.get("candidates"),
        starting_index=starting_index,
        generation_round=generation_round,
        default_area_id=focus_capabilities[0].area_id,
    )


def generate_initial_candidates(
    *,
    inventory: CapabilityInventory,
    retriever: WorkspaceContextRetriever,
    llm_provider: LLMProvider,
    target_pool_size: int,
) -> list[FeatureCandidate]:
    """Generate an initial diverse pool of 15-25 candidates across repository areas."""
    # Reserve enough request budget for verification and up to bounded regeneration rounds.
    available = max(1, llm_provider.budget.remaining_requests // 2)
    batch_plan = _partition_capabilities_into_batches(
        inventory.capabilities,
        target_total=target_pool_size,
        max_batches=min(4, available),
    )

    all_candidates: list[FeatureCandidate] = []
    seen_titles: list[str] = []
    for batch_idx, (caps, count) in enumerate(batch_plan, start=1):
        if llm_provider.budget.remaining_requests <= 0:
            break
        batch = generate_candidate_batch(
            inventory=inventory,
            retriever=retriever,
            llm_provider=llm_provider,
            focus_capabilities=caps,
            batch_count=count,
            starting_index=len(all_candidates),
            generation_round=1,
            existing_titles=seen_titles,
            purpose=f"candidate_generation:round1_batch{batch_idx}",
        )
        all_candidates.extend(batch)
        seen_titles.extend(c.title for c in batch)
        log_event(
            LOGGER,
            20,
            "discovery.candidates.batch_generated",
            "Generated initial candidate batch.",
            batch_index=batch_idx,
            generated_count=len(batch),
            areas=[c.area_id for c in caps],
        )
    return all_candidates
