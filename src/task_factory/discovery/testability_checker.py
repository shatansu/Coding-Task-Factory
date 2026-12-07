"""Predicted testability analyzer checking determinism, local pytest fit, and assertions."""

from __future__ import annotations

import re

from task_factory.discovery.models import FeatureCandidate, TestabilityAssessment
from task_factory.discovery.profile_loader import LoadedRepositoryProfile

_UNTESTABLE_RE = re.compile(
    r"\b(requires?\s+(?:internet|live\s+server|external\s+api|real\s+tty|hardware\s+terminal|user\s+prompt\s+by\s+hand)|"
    r"manual\s+(?:visual|ui|human)\s+(?:inspection|verification)|non-deterministic|sleep\s*\(\s*[1-9]\d+)",
    re.IGNORECASE,
)


def assess_candidate_testability(
    candidate: FeatureCandidate,
    *,
    profile: LoadedRepositoryProfile,
) -> TestabilityAssessment:
    """Assess predicted local pytest suitability without implying executed test validation."""
    isolation_risks: list[str] = []
    reasons: list[str] = []

    if len(candidate.acceptance_criteria) < 2:
        reasons.append("Fewer than 2 observable acceptance criteria provided.")
    if len(candidate.edge_cases) < 1:
        reasons.append("No edge cases specified.")

    strategy = candidate.proposed_test_strategy.strip()
    if len(strategy) < 20:
        reasons.append("Proposed test strategy is missing or too vague for automated test authoring.")

    combined = f"{strategy}\n" + "\n".join(candidate.acceptance_criteria)
    untestable_match = _UNTESTABLE_RE.search(combined)
    if untestable_match:
        isolation_risks.append(f"Potentially non-local or flaky test dependency: {untestable_match.group(0)!r}")
        reasons.append("Proposed test strategy depends on external, manual, or timing-sensitive conditions.")

    related_tests: list[str] = []
    for mod in candidate.affected_modules:
        for mapping in profile.mappings_by_source_module.get(mod, []):
            t_file = mapping.get("test_file")
            if isinstance(t_file, str) and t_file not in related_tests:
                related_tests.append(t_file)

    if not related_tests:
        isolation_risks.append(
            "No direct Phase 2 test-to-source mapping found for affected modules; new tests will establish harness."
        )

    testable = len(reasons) == 0
    score = 84.0 if testable else 22.0
    if testable:
        if related_tests:
            score += 6.0
        if len(candidate.acceptance_criteria) >= 3:
            score += 4.0
        if len(candidate.edge_cases) >= 2:
            score += 4.0
        if "fail" in strategy.lower() and "pass" in strategy.lower():
            score += 2.0

    oracle_mechanism = (
        strategy
        or "Construct targeted pytest assertions verifying the new API signature, return values, and edge cases."
    )
    base_fail_mechanism = (
        f"On the unpatched base commit, tests exercising {candidate.title!r} will fail with "
        "missing parameter/attribute, TypeError, or unmet output/behavior assertion."
    )

    rationale = (
        "; ".join(reasons)
        if reasons
        else (
            f"Candidate specifies {len(candidate.acceptance_criteria)} acceptance criteria and "
            f"{len(candidate.edge_cases)} edge case(s) verifiable via local pytest assertions"
            + (f" alongside {len(related_tests)} mapped test file(s)." if related_tests else ".")
        )
    )

    return TestabilityAssessment(
        testable=testable,
        testability_score=max(0.0, min(100.0, score)),
        oracle_pass_mechanism=oracle_mechanism,
        base_commit_failure_mechanism=base_fail_mechanism,
        deterministic_assertions=list(candidate.acceptance_criteria),
        isolation_risks=isolation_risks,
        rationale=rationale,
    )
