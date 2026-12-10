"""Behavioral contract, Python/dependency compatibility, and feasibility validation."""

from __future__ import annotations

import re
import sys
from typing import Any

from task_factory.config import DiscoveryConfig
from task_factory.discovery.context_retriever import WorkspaceContextRetriever
from task_factory.discovery.models import FeasibilityAssessment, FeatureCandidate
from task_factory.discovery.profile_loader import LoadedRepositoryProfile
from task_factory.discovery.prompts import build_feasibility_testability_review_prompt
from task_factory.errors import LLMProviderError
from task_factory.llm.base import LLMProvider
from task_factory.llm.models import LLMRequest
from task_factory.logging import get_logger, log_event

LOGGER = get_logger("task_factory.discovery.feasibility")

_PROHIBITED_CATEGORY_TOKENS = {
    "bug": "bug_fix",
    "bugfix": "bug_fix",
    "bug_fix": "bug_fix",
    "fix": "bug_fix",
    "regression": "bug_fix",
    "doc": "doc_only",
    "docs": "doc_only",
    "documentation": "doc_only",
    "rename": "cosmetic_or_rename",
    "cosmetic": "cosmetic_or_rename",
    "typo": "cosmetic_or_rename",
    "lint": "cosmetic_or_rename",
    "test": "test_only",
    "tests": "test_only",
    "test_only": "test_only",
    "trivial": "trivial_modification",
}

_BUGFIX_TEXT_RE = re.compile(
    r"\b(fix(?:es|ing)?\s+(?:a\s+)?(?:bug|crash|traceback|regression|issue)|resolve\s+bug|"
    r"prevent\s+unhandled\s+exception\s+when\s+broken|typo\s+fix|docstring\s+only|"
    r"rename\s+existing|reword\s+error\s+message\s+only)\b",
    re.IGNORECASE,
)
_EXTERNAL_INFRA_RE = re.compile(
    r"\b(requires?\s+(?:internet|live\s+http|remote\s+api|oauth|postgres|redis|docker\s+daemon|aws|gcp|s3)|"
    r"call\s+external\s+api|download\s+from\s+github)\b",
    re.IGNORECASE,
)
_REWRITE_RE = re.compile(
    r"\b(rewrite\s+(?:the\s+)?entire|replace\s+all\s+modules|breaking\s+api\s+redesign|"
    r"drop\s+backward\s+compatibility\s+completely)\b",
    re.IGNORECASE,
)
_CROSS_TASK_COUPLING_RE = re.compile(
    r"\b(depends\s+on\s+(?:cand-\d+|another\s+(?:task|candidate|feature))|"
    r"requires\s+(?:previous|prior)\s+candidate|builds\s+on\s+task\s+#?\d+)\b",
    re.IGNORECASE,
)
_EXPLICIT_THIRD_PARTY_RE = re.compile(
    r"\b(?:uses?|using|requires?|depends?\s+on|imports?)\s+`?([a-zA-Z_][a-zA-Z0-9_-]{2,})`?\s+"
    r"(?:package|library|dependency|module|client)\b",
    re.IGNORECASE,
)
_PLACEHOLDER_VALUES = frozenset({"none", "n/a", "na", "compatible", "compatible.", "todo", "tbd", "same"})


def _parse_min_python_version(requires_python: str | None) -> tuple[int, int] | None:
    if not requires_python:
        return None
    matches = re.findall(r"(?:>=|==|~=|>)\s*(\d+)\.(\d+)", requires_python)
    if not matches:
        return None
    versions = [(int(maj), int(min_)) for maj, min_ in matches]
    return max(versions)


def _normalize_pkg_name(raw: str) -> str:
    return re.split(r"[<>=!~;\[\s]", raw.strip(), maxsplit=1)[0].lower().replace("-", "_")


def _extract_declared_packages(profile: LoadedRepositoryProfile) -> set[str]:
    declared: set[str] = set()
    pkg_name = profile.metadata.get("package_name")
    if isinstance(pkg_name, str) and pkg_name:
        declared.add(_normalize_pkg_name(pkg_name))
    for item in profile.metadata.get("package_names") or []:
        if isinstance(item, str) and item:
            declared.add(_normalize_pkg_name(item))
    for item in profile.metadata.get("dependencies") or []:
        if isinstance(item, str) and item:
            declared.add(_normalize_pkg_name(item))
    opt_deps = profile.metadata.get("optional_dependencies") or {}
    if isinstance(opt_deps, dict):
        for deps in opt_deps.values():
            if isinstance(deps, list):
                for item in deps:
                    if isinstance(item, str) and item:
                        declared.add(_normalize_pkg_name(item))
    return declared


def assess_candidate_feasibility(
    candidate: FeatureCandidate,
    *,
    profile: LoadedRepositoryProfile,
) -> FeasibilityAssessment:
    """Validate behavioral contract completeness, compatibility, independence, and categories."""
    cat_key = candidate.category.strip().lower().replace("-", "_")
    prohibited: str | None = _PROHIBITED_CATEGORY_TOKENS.get(cat_key)
    issues: list[str] = []

    # 1. Behavioral contract & backward compatibility depth check.
    compat_notes = candidate.backward_compatibility_notes.strip()
    if len(compat_notes) < 12 or compat_notes.lower() in _PLACEHOLDER_VALUES:
        issues.append("Backward compatibility analysis is missing or trivial.")

    if len(candidate.proposed_behavior.strip()) < 20:
        issues.append("Proposed behavioral contract is too brief or underspecified.")

    if candidate.api_surface_impact.strip().lower() in _PLACEHOLDER_VALUES and len(candidate.proposed_behavior.strip()) < 30:
        prohibited = prohibited or "trivial_modification"

    combined_text = "\n".join(
        [
            candidate.title,
            candidate.problem_statement,
            candidate.proposed_behavior,
            candidate.why_new_feature,
            candidate.api_surface_impact,
        ]
    )

    if prohibited is None and _BUGFIX_TEXT_RE.search(f"{candidate.title}\n{candidate.problem_statement}"):
        if (
            "new feature" not in candidate.why_new_feature.lower()
            and "intentional" not in candidate.why_new_feature.lower()
            and "new parameter" not in candidate.proposed_behavior.lower()
            and "new method" not in candidate.proposed_behavior.lower()
            and "new option" not in candidate.proposed_behavior.lower()
            and "new api" not in candidate.proposed_behavior.lower()
        ):
            prohibited = "bug_fix"

    if prohibited is None and _EXTERNAL_INFRA_RE.search(combined_text):
        prohibited = "external_network_dependency"
    if prohibited is None and _REWRITE_RE.search(combined_text):
        prohibited = "unbounded_rewrite"
    if prohibited is None and candidate.evidence_references:
        kinds = {ev.source_kind for ev in candidate.evidence_references}
        if kinds == {"documentation"} and not candidate.affected_modules:
            prohibited = "doc_only"

    # 2. Independent base-commit implementation check.
    independent_ok = True
    if _CROSS_TASK_COUPLING_RE.search(combined_text):
        independent_ok = False
        issues.append("Proposal couples to another candidate instead of starting independently from base commit.")

    # 3. Python version compatibility check against repository requires-python.
    python_ok = True
    min_py = _parse_min_python_version(
        str(profile.metadata.get("requires_python") or "") or None
    )
    if min_py is not None:
        if min_py < (3, 11) and re.search(r"\b(?:tomllib|ExceptionGroup|Self)\b", combined_text):
            if "fallback" not in combined_text.lower() and "backport" not in combined_text.lower():
                python_ok = False
                issues.append(
                    f"Uses Python 3.11+ construct without fallback while repository requires Python {min_py[0]}.{min_py[1]}+."
                )
        if min_py < (3, 12) and re.search(r"\bPEP\s*695\b|\btype\s+[A-Z]\w*\s*=", combined_text):
            python_ok = False
            issues.append(
                f"Uses Python 3.12+ syntax while repository requires Python {min_py[0]}.{min_py[1]}+."
            )

    # 4. Dependency availability check (declared deps or Python stdlib).
    dep_ok = True
    declared_pkgs = _extract_declared_packages(profile)
    stdlib_mods = {m.lower() for m in sys.stdlib_module_names}
    for match in _EXPLICIT_THIRD_PARTY_RE.findall(f"{candidate.proposed_behavior}\n{candidate.api_surface_impact}"):
        norm = _normalize_pkg_name(match)
        if norm in {"standard", "builtin", "existing", "internal", "python", "pytest"}:
            continue
        if norm not in declared_pkgs and norm not in stdlib_mods:
            dep_ok = False
            issues.append(
                f"Introduces unavailable third-party dependency {match!r} not declared in repository dependencies."
            )

    # 5. Compute dependency & circular import context from Phase 2 graph.
    involved_cycles: list[list[str]] = []
    affected_set = set(candidate.affected_modules)
    for cycle in profile.circular_dependencies:
        if any(mod in affected_set for mod in cycle):
            involved_cycles.append(cycle)

    neighbor_count = sum(
        len(profile.neighbor_modules(mod)) for mod in candidate.affected_modules
    )
    dep_impact = (
        f"Touches {len(candidate.affected_modules)} module(s) with {neighbor_count} direct internal "
        f"dependency neighbor link(s)"
        + (f"; intersects {len(involved_cycles)} existing import cycle(s)." if involved_cycles else ".")
    )

    if prohibited is not None:
        return FeasibilityAssessment(
            feasible=False,
            complexity=candidate.difficulty,
            prohibited_category=prohibited,
            feasibility_score=15.0,
            dependency_impact=dep_impact,
            compatibility_notes=compat_notes or "Missing backward compatibility plan.",
            python_compatibility_ok=python_ok,
            dependency_availability_ok=dep_ok,
            independent_base_impl_ok=independent_ok,
            rationale=f"Rejected under prohibited category '{prohibited}'.",
        )

    if not (python_ok and dep_ok and independent_ok) or issues:
        return FeasibilityAssessment(
            feasible=False,
            complexity=candidate.difficulty,
            prohibited_category=None,
            feasibility_score=25.0,
            dependency_impact=dep_impact,
            compatibility_notes=compat_notes or "Insufficient backward compatibility analysis.",
            python_compatibility_ok=python_ok,
            dependency_availability_ok=dep_ok,
            independent_base_impl_ok=independent_ok,
            rationale="; ".join(issues),
        )

    score = 84.0
    if len(candidate.affected_modules) > 5:
        score -= 15.0
    if involved_cycles:
        score -= 5.0
    if candidate.difficulty == "hard":
        score -= 4.0

    return FeasibilityAssessment(
        feasible=score >= 50.0,
        complexity=candidate.difficulty,
        prohibited_category=None,
        feasibility_score=max(0.0, min(100.0, score)),
        dependency_impact=dep_impact,
        compatibility_notes=compat_notes,
        python_compatibility_ok=True,
        dependency_availability_ok=True,
        independent_base_impl_ok=True,
        rationale=(
            "Behavioral contract is additive, backward-compatible, dependency-safe, "
            "and independently implementable from the verified base commit."
        ),
    )


def apply_semantic_feasibility_and_testability_review(
    candidates: list[FeatureCandidate],
    *,
    retriever: WorkspaceContextRetriever,
    config: DiscoveryConfig,
    llm_provider: LLMProvider | None,
) -> None:
    """Optionally run bounded batched semantic review on candidates passing deterministic checks."""
    if (
        llm_provider is None
        or not config.enable_llm_semantic_checks
        or llm_provider.budget.remaining_requests <= 0
    ):
        return

    reviewable = [
        c
        for c in candidates
        if not c.schema_validation_errors
        and c.evidence_validation is not None
        and c.evidence_validation.passed
        and c.feasibility_assessment is not None
        and c.feasibility_assessment.feasible
        and c.testability_assessment is not None
        and c.testability_assessment.testable
        and not (c.feasibility_assessment.semantic_review_used and c.testability_assessment.semantic_review_used)
    ]
    if not reviewable:
        return

    batch = reviewable[:8]
    bundle = retriever.retrieve(
        " ".join(f"{c.title} {c.api_surface_impact}" for c in batch),
        focus_modules=[m for c in batch for m in c.affected_modules[:2]],
        source_kinds=("source_code", "test_code"),
        max_chunks=min(6, config.max_source_excerpts_per_query),
        budget_chars=min(8000, config.context_char_budget),
    )
    payload: list[dict[str, Any]] = [
        {
            "candidate_id": c.candidate_id,
            "title": c.title,
            "category": c.category,
            "proposed_behavior": c.proposed_behavior,
            "why_new_feature": c.why_new_feature,
            "backward_compatibility_notes": c.backward_compatibility_notes,
            "acceptance_criteria": c.acceptance_criteria,
            "proposed_test_strategy": c.proposed_test_strategy,
        }
        for c in batch
    ]
    req = LLMRequest(
        messages=build_feasibility_testability_review_prompt(
            candidates_payload=payload,
            context_bundle=bundle,
        ),
        purpose="feasibility_testability_review",
        response_format="json",
        json_required_keys=("reviews",),
    )
    try:
        resp = llm_provider.generate(req)
    except LLMProviderError as exc:
        log_event(
            LOGGER,
            30,
            "discovery.semantic_review.skipped",
            "Skipping optional semantic feasibility/testability review due to provider error.",
            category=exc.category,
        )
        return

    data = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
    by_id = {c.candidate_id: c for c in batch}
    for item in data.get("reviews") or []:
        if not isinstance(item, dict):
            continue
        cand = by_id.get(str(item.get("candidate_id") or ""))
        if cand is None or cand.feasibility_assessment is None or cand.testability_assessment is None:
            continue

        cand.feasibility_assessment.semantic_review_used = True
        cand.testability_assessment.semantic_review_used = True

        if item.get("is_bug_fix_or_trivial") is True:
            cand.feasibility_assessment.feasible = False
            cand.feasibility_assessment.prohibited_category = "bug_fix_or_trivial"
            cand.feasibility_assessment.feasibility_score = min(
                cand.feasibility_assessment.feasibility_score, 20.0
            )
            cand.feasibility_assessment.rationale = str(
                item.get("rationale") or "Semantic review identified disguised bug fix or trivial modification."
            )
        if item.get("feasible") is False:
            cand.feasibility_assessment.feasible = False
            cand.feasibility_assessment.feasibility_score = min(
                cand.feasibility_assessment.feasibility_score,
                float(item.get("feasibility_score", 30.0)),
            )
            if item.get("rationale"):
                cand.feasibility_assessment.rationale = str(item["rationale"])
        if item.get("independent_base_impl") is False:
            cand.feasibility_assessment.independent_base_impl_ok = False
            cand.feasibility_assessment.feasible = False
        if item.get("testable") is False:
            cand.testability_assessment.testable = False
            cand.testability_assessment.testability_score = min(
                cand.testability_assessment.testability_score,
                float(item.get("testability_score", 25.0)),
            )
            if item.get("rationale"):
                cand.testability_assessment.rationale = str(item["rationale"])
