"""Diverse, budgeted, strictly validated feature candidate generation and regeneration."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from task_factory.discovery.context_retriever import WorkspaceContextRetriever
from task_factory.discovery.models import (
    CandidateProvenance,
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

_REQUIRED_TEXT_FIELDS = (
    "title",
    "category",
    "repository_area",
    "problem_statement",
    "proposed_behavior",
    "why_new_feature",
    "user_value",
    "api_surface_impact",
    "backward_compatibility_notes",
    "proposed_test_strategy",
)


def compute_candidate_fingerprint(candidate: FeatureCandidate) -> str:
    """Compute a deterministic fingerprint over the immutable core specification fields."""
    payload = {
        "title": candidate.title.strip().lower(),
        "category": candidate.category.strip().lower(),
        "repository_area": candidate.repository_area.strip().lower(),
        "problem_statement": candidate.problem_statement.strip(),
        "proposed_behavior": candidate.proposed_behavior.strip(),
        "affected_modules": sorted(candidate.affected_modules),
        "affected_symbols": sorted(candidate.affected_symbols),
        "acceptance_criteria": list(candidate.acceptance_criteria),
        "edge_cases": list(candidate.edge_cases),
        "proposed_test_strategy": candidate.proposed_test_strategy.strip(),
        "api_surface_impact": candidate.api_surface_impact.strip(),
        "backward_compatibility_notes": candidate.backward_compatibility_notes.strip(),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _as_str_list(value: Any, *, field_name: str, errors: list[str]) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        errors.append(f"Field '{field_name}' must be a JSON list of strings.")
        return []
    cleaned = [str(item).strip() for item in value if isinstance(item, str) and item.strip()]
    if len(cleaned) != len(value):
        errors.append(f"Field '{field_name}' contains empty or non-string items.")
    return cleaned


def _parse_strict_score(
    raw_value: Any,
    *,
    field_name: str,
    errors: list[str],
) -> float | None:
    """Validate finite numeric score in [0, 100] without ever inventing defaults."""
    if raw_value is None:
        errors.append(f"Missing required numeric score field '{field_name}'.")
        return None
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        errors.append(
            f"Field '{field_name}' must be a finite number in [0, 100] (got {raw_value!r})."
        )
        return None
    num = float(raw_value)
    if not math.isfinite(num) or num < 0.0 or num > 100.0:
        errors.append(
            f"Field '{field_name}' out of valid range [0, 100] or non-finite (got {raw_value!r})."
        )
        return None
    return num


def _parse_evidence(items: Any, *, errors: list[str]) -> list[EvidenceReference]:
    if items is None:
        errors.append("Field 'evidence_references' is required.")
        return []
    if not isinstance(items, list):
        errors.append("Field 'evidence_references' must be a list of objects.")
        return []
    refs: list[EvidenceReference] = []
    for pos, raw in enumerate(items):
        if not isinstance(raw, dict):
            errors.append(f"evidence_references[{pos}] must be a JSON object.")
            continue
        file_path = str(raw.get("file_path") or "").strip().replace("\\", "/")
        if not file_path:
            errors.append(f"evidence_references[{pos}] is missing 'file_path'.")
            continue

        start_line = raw.get("start_line")
        end_line = raw.get("end_line")
        s_int: int | None = None
        e_int: int | None = None
        if start_line is not None:
            if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
                errors.append(f"evidence_references[{pos}].start_line invalid: {start_line!r}.")
            else:
                s_int = start_line
        if end_line is not None:
            if isinstance(end_line, bool) or not isinstance(end_line, int) or end_line < 1:
                errors.append(f"evidence_references[{pos}].end_line invalid: {end_line!r}.")
            else:
                e_int = end_line

        src_kind_raw = str(raw.get("source_kind") or "source_code").strip()
        if raw.get("source_kind") is not None and src_kind_raw not in _VALID_SOURCE_KINDS:
            errors.append(
                f"evidence_references[{pos}].source_kind unsupported: {src_kind_raw!r}."
            )
        src_kind: EvidenceSourceKind = (
            src_kind_raw if src_kind_raw in _VALID_SOURCE_KINDS else "source_code"  # type: ignore[assignment]
        )
        raw_snippet = str(raw.get("snippet") or "").strip()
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
                snippet=raw_snippet[:400],
                snippet_status="unverified" if raw_snippet else "unprovided",
                rationale=str(raw.get("rationale") or "").strip(),
                verified=False,
            )
        )
    return refs


def validate_candidate_schema_and_area(
    candidate: FeatureCandidate,
    *,
    valid_areas: set[str] | None = None,
    module_to_area: dict[str, str] | None = None,
) -> list[str]:
    """Validate structural completeness, finite score bounds, and valid repository_area."""
    errors = list(candidate.schema_validation_errors)

    for attr_name in _REQUIRED_TEXT_FIELDS:
        val = getattr(candidate, attr_name, "")
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Missing required non-empty field '{attr_name}'.")

    if not candidate.affected_modules:
        errors.append("Field 'affected_modules' must list at least one module.")
    if not candidate.acceptance_criteria:
        errors.append("Field 'acceptance_criteria' must contain concrete criteria.")
    if not candidate.edge_cases:
        errors.append("Field 'edge_cases' must list expected edge cases.")
    if not candidate.evidence_references:
        errors.append("Field 'evidence_references' must contain at least one grounded anchor.")
    if candidate.difficulty not in _VALID_DIFFICULTIES:
        errors.append(f"Invalid difficulty {candidate.difficulty!r}; expected easy, medium, or hard.")

    for score_attr in ("llm_useful_score", "llm_relevance_score", "llm_difficulty_score"):
        val = getattr(candidate, score_attr, None)
        if val is None:
            errors.append(f"Missing required score '{score_attr}'.")
        elif isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            errors.append(f"Non-finite or invalid '{score_attr}': {val!r}.")
        elif float(val) < 0.0 or float(val) > 100.0:
            errors.append(f"Score '{score_attr}'={val} outside [0, 100].")

    if valid_areas:
        area = candidate.repository_area.strip()
        if area not in valid_areas:
            mapped_areas = (
                {module_to_area[m] for m in candidate.affected_modules if module_to_area and m in module_to_area}
                if module_to_area
                else set()
            )
            if len(mapped_areas) == 1:
                inferred_area = next(iter(mapped_areas))
                candidate.evaluation_history.append(
                    f"repaired repository_area {area!r} -> {inferred_area!r} from verified affected_modules"
                )
                candidate.repository_area = inferred_area
            else:
                errors.append(
                    f"Unrecognized repository_area {area!r}; expected one of deterministic inventory areas."
                )

    candidate.schema_validation_errors = list(dict.fromkeys(errors))
    return candidate.schema_validation_errors


def parse_generated_candidates(
    raw_candidates: Any,
    *,
    starting_index: int,
    generation_round: int,
    max_candidates: int | None = None,
    valid_areas: set[str] | None = None,
    module_to_area: dict[str, str] | None = None,
) -> list[FeatureCandidate]:
    """Strictly parse and validate raw LLM candidate objects without silent score defaults."""
    if not isinstance(raw_candidates, list):
        return []

    provenance: CandidateProvenance = (
        "llm_regenerated" if generation_round >= 2 else "llm_generated"
    )
    items_to_parse = (
        raw_candidates[:max_candidates]
        if max_candidates is not None and max_candidates > 0
        else raw_candidates
    )
    if max_candidates is not None and len(raw_candidates) > max_candidates:
        log_event(
            LOGGER,
            30,
            "discovery.generator.truncated_excess_candidates",
            "Truncating LLM candidate response to configured generation limit.",
            returned_count=len(raw_candidates),
            max_candidates=max_candidates,
        )

    parsed: list[FeatureCandidate] = []
    idx = starting_index
    for item in items_to_parse:
        idx += 1
        candidate_id = f"cand-{idx:03d}"
        errors: list[str] = []

        if not isinstance(item, dict):
            stub = FeatureCandidate(
                candidate_id=candidate_id,
                title="<malformed non-object candidate>",
                category="invalid",
                repository_area="invalid",
                problem_statement="",
                proposed_behavior="",
                why_new_feature="",
                user_value="",
                affected_modules=[],
                affected_symbols=[],
                affected_definition_ids=[],
                affected_logical_symbol_ids=[],
                evidence_references=[],
                api_surface_impact="",
                backward_compatibility_notes="",
                acceptance_criteria=[],
                edge_cases=[],
                proposed_test_strategy="",
                regression_risk_areas=[],
                difficulty="medium",
                generation_round=generation_round,
                provenance=provenance,
                schema_validation_errors=["Candidate entry must be a JSON object."],
                evaluation_history=[f"round={generation_round}: rejected malformed non-object candidate"],
            )
            parsed.append(stub)
            continue

        title = str(item.get("title") or "").strip()
        proposed_behavior = str(item.get("proposed_behavior") or "").strip()
        raw_diff = item.get("difficulty")
        diff_str = str(raw_diff).strip().lower() if isinstance(raw_diff, str) else ""
        if diff_str not in _VALID_DIFFICULTIES:
            errors.append(
                f"Invalid or missing 'difficulty' ({raw_diff!r}); must be 'easy', 'medium', or 'hard'."
            )
        difficulty: DifficultyLevel = (
            diff_str if diff_str in _VALID_DIFFICULTIES else "medium"  # type: ignore[assignment]
        )

        useful_score = _parse_strict_score(
            item.get("practical_usefulness_score"),
            field_name="practical_usefulness_score",
            errors=errors,
        )
        relevance_score = _parse_strict_score(
            item.get("repository_relevance_score"),
            field_name="repository_relevance_score",
            errors=errors,
        )
        difficulty_score = _parse_strict_score(
            item.get("evaluation_difficulty_score"),
            field_name="evaluation_difficulty_score",
            errors=errors,
        )

        raw_area = str(item.get("repository_area") or "").strip()
        cand = FeatureCandidate(
            candidate_id=candidate_id,
            title=title or "<untitled malformed candidate>",
            category=str(item.get("category") or "").strip(),
            repository_area=raw_area,
            problem_statement=str(item.get("problem_statement") or "").strip(),
            proposed_behavior=proposed_behavior,
            why_new_feature=str(item.get("why_new_feature") or "").strip(),
            user_value=str(item.get("user_value") or "").strip(),
            affected_modules=_as_str_list(item.get("affected_modules"), field_name="affected_modules", errors=errors),
            affected_symbols=_as_str_list(item.get("affected_symbols"), field_name="affected_symbols", errors=errors),
            affected_definition_ids=_as_str_list(
                item.get("affected_definition_ids"), field_name="affected_definition_ids", errors=errors
            ),
            affected_logical_symbol_ids=_as_str_list(
                item.get("affected_logical_symbol_ids"), field_name="affected_logical_symbol_ids", errors=errors
            ),
            evidence_references=_parse_evidence(item.get("evidence_references"), errors=errors),
            api_surface_impact=str(item.get("api_surface_impact") or "").strip(),
            backward_compatibility_notes=str(
                item.get("backward_compatibility_notes") or ""
            ).strip(),
            acceptance_criteria=_as_str_list(
                item.get("acceptance_criteria"), field_name="acceptance_criteria", errors=errors
            ),
            edge_cases=_as_str_list(item.get("edge_cases"), field_name="edge_cases", errors=errors),
            proposed_test_strategy=str(item.get("proposed_test_strategy") or "").strip(),
            regression_risk_areas=_as_str_list(
                item.get("regression_risk_areas"), field_name="regression_risk_areas", errors=errors
            ),
            difficulty=difficulty,
            generation_round=generation_round,
            provenance=provenance,
            llm_useful_score=useful_score,
            llm_relevance_score=relevance_score,
            llm_difficulty_score=difficulty_score,
            schema_validation_errors=errors,
            evaluation_history=[f"round={generation_round}: parsed provenance={provenance}"],
        )
        validate_candidate_schema_and_area(
            cand,
            valid_areas=valid_areas,
            module_to_area=module_to_area,
        )
        cand.content_fingerprint = compute_candidate_fingerprint(cand)
        parsed.append(cand)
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
    """Generate a single context-grounded batch of strictly validated candidates."""
    if not focus_capabilities or batch_count <= 0:
        return []

    det_caps = [c for c in inventory.capabilities if c.provenance == "deterministic_extraction"]
    valid_areas = {c.area_id for c in (det_caps or inventory.capabilities)}
    module_to_area = {
        mod: c.area_id
        for c in (det_caps or inventory.capabilities)
        for mod in c.primary_modules
    }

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
        max_candidates=batch_count,
        valid_areas=valid_areas,
        module_to_area=module_to_area,
    )


def generate_initial_candidates(
    *,
    inventory: CapabilityInventory,
    retriever: WorkspaceContextRetriever,
    llm_provider: LLMProvider,
    target_pool_size: int,
) -> list[FeatureCandidate]:
    """Generate an initial bounded pool distributed across distinct repository areas."""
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
        remaining_quota = max(0, target_pool_size - len(all_candidates))
        capped_count = min(count, remaining_quota)
        if capped_count <= 0:
            break
        batch = generate_candidate_batch(
            inventory=inventory,
            retriever=retriever,
            llm_provider=llm_provider,
            focus_capabilities=caps,
            batch_count=capped_count,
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
