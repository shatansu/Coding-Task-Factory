"""Technical feasibility, compatibility, and prohibited-category validator."""

from __future__ import annotations

import re

from task_factory.discovery.models import FeasibilityAssessment, FeatureCandidate
from task_factory.discovery.profile_loader import LoadedRepositoryProfile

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


def assess_candidate_feasibility(
    candidate: FeatureCandidate,
    *,
    profile: LoadedRepositoryProfile,
) -> FeasibilityAssessment:
    """Assess technical scope, dependency impact, Python compatibility, and prohibited categories."""
    cat_key = candidate.category.strip().lower().replace("-", "_")
    prohibited: str | None = _PROHIBITED_CATEGORY_TOKENS.get(cat_key)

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
        # Distinguish genuine new capability from pure defect repair when why_new_feature is weak.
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

    # Reject doc-only changes where every affected reference is documentation.
    if prohibited is None and candidate.evidence_references:
        kinds = {ev.source_kind for ev in candidate.evidence_references}
        if kinds == {"documentation"} and not candidate.affected_modules:
            prohibited = "doc_only"

    # Compute dependency & circular import risk context from Phase 2 graph.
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

    compat_notes = candidate.backward_compatibility_notes.strip()
    if not compat_notes:
        compat_notes = "No backward compatibility plan provided."

    if prohibited is not None:
        return FeasibilityAssessment(
            feasible=False,
            complexity=candidate.difficulty,
            prohibited_category=prohibited,
            feasibility_score=15.0,
            dependency_impact=dep_impact,
            compatibility_notes=compat_notes,
            rationale=f"Rejected under prohibited category '{prohibited}'.",
        )

    score = 82.0
    if len(candidate.affected_modules) > 5:
        score -= 15.0
    if involved_cycles:
        score -= 5.0
    if not candidate.backward_compatibility_notes.strip():
        score -= 10.0
    if candidate.difficulty == "hard":
        score -= 5.0

    return FeasibilityAssessment(
        feasible=score >= 50.0,
        complexity=candidate.difficulty,
        prohibited_category=None,
        feasibility_score=max(0.0, min(100.0, score)),
        dependency_impact=dep_impact,
        compatibility_notes=compat_notes,
        rationale="Feature scope is self-contained, additive, and compatible with repository dependencies.",
    )
