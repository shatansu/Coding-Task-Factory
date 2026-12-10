"""Predicted testability analyzer validating observable contracts and local pytest mechanisms."""

from __future__ import annotations

import re

from task_factory.discovery.models import FeatureCandidate, TestabilityAssessment
from task_factory.discovery.profile_loader import LoadedRepositoryProfile

_UNTESTABLE_RE = re.compile(
    r"\b(requires?\s+(?:internet|live\s+server|external\s+api|real\s+tty|hardware\s+terminal|user\s+prompt\s+by\s+hand)|"
    r"manual\s+(?:visual|ui|human)\s+(?:inspection|verification)|non-deterministic|sleep\s*\(\s*[1-9]\d+|"
    r"api\s+credentials\s+required\s+at\s+runtime)\b",
    re.IGNORECASE,
)
_VAGUE_CRITERIA_TOKENS = frozenset(
    {"works", "works locally", "deterministic", "passes", "passes tests", "no crash", "none", "ok"}
)
_FAIL_BASE_HINT_RE = re.compile(
    r"\b(fail(?:s|ing)?\s+(?:on|against|without|before)|unpatched|base\s+commit|missing\s+|"
    r"TypeError|AttributeError|ValueError|ImportError|unsupported)\b",
    re.IGNORECASE,
)
_PASS_IMPL_HINT_RE = re.compile(
    r"\b(pass(?:es|ing)?\s+(?:on|after|with|verifying)|assert(?:s|ing)?|verify(?:ing)?|"
    r"reference\s+implementation|expected\s+|returns?|raises?)\b",
    re.IGNORECASE,
)


def assess_candidate_testability(
    candidate: FeatureCandidate,
    *,
    profile: LoadedRepositoryProfile,
) -> TestabilityAssessment:
    """Validate observable test contracts without ever claiming executed test validation."""
    isolation_risks: list[str] = []
    reasons: list[str] = []
    contract_specificity_ok = True

    if len(candidate.acceptance_criteria) < 2:
        reasons.append("Fewer than 2 observable acceptance criteria provided.")
        contract_specificity_ok = False
    else:
        weak_criteria = [
            ac
            for ac in candidate.acceptance_criteria
            if len(ac.strip()) < 15 or ac.strip().lower() in _VAGUE_CRITERIA_TOKENS
        ]
        if weak_criteria:
            reasons.append(
                f"Acceptance criteria lack observable specificity ({len(weak_criteria)} generic/short item(s))."
            )
            contract_specificity_ok = False

    if len(candidate.edge_cases) < 1 or any(len(ec.strip()) < 8 for ec in candidate.edge_cases):
        reasons.append("Edge cases missing or too vague to verify boundary behavior.")
        contract_specificity_ok = False

    strategy = candidate.proposed_test_strategy.strip()
    if len(strategy) < 25:
        reasons.append("Proposed test strategy is missing or too brief to identify test mechanisms.")
        contract_specificity_ok = False
    else:
        has_fail_mech = bool(_FAIL_BASE_HINT_RE.search(strategy))
        has_pass_mech = bool(_PASS_IMPL_HINT_RE.search(strategy))
        if not has_fail_mech:
            reasons.append(
                "Proposed test strategy does not specify how tests will fail against the unpatched base repository."
            )
        if not has_pass_mech:
            reasons.append(
                "Proposed test strategy does not specify how a correct implementation satisfies observable assertions."
            )

    combined = f"{strategy}\n" + "\n".join(candidate.acceptance_criteria)
    untestable_match = _UNTESTABLE_RE.search(combined)
    if untestable_match:
        isolation_risks.append(
            f"Non-local or unstable test dependency detected: {untestable_match.group(0)!r}"
        )
        reasons.append("Proposed test strategy depends on external infra, manual checks, or flaky timing.")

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
    score = 82.0 if testable else 20.0
    if testable:
        if related_tests:
            score += 6.0
        if len(candidate.acceptance_criteria) >= 3:
            score += 4.0
        if len(candidate.edge_cases) >= 2:
            score += 4.0
        score += 4.0  # verified explicit base-fail + oracle-pass contrast

    oracle_mechanism = (
        strategy
        if testable
        else f"Rejected test contract: {'; '.join(reasons)}"
    )
    base_fail_mechanism = (
        f"Predicted base failure mechanism from contract: {strategy[:220]}"
        if (testable and strategy)
        else "Unidentifiable or missing base-commit failure mechanism."
    )

    rationale = (
        "; ".join(reasons)
        if reasons
        else (
            f"Candidate provides {len(candidate.acceptance_criteria)} observable acceptance criteria, "
            f"{len(candidate.edge_cases)} edge case(s), and identifiable base-fail/pass assertions"
            + (f" aligned with {len(related_tests)} mapped test file(s)." if related_tests else ".")
        )
    )

    return TestabilityAssessment(
        testable=testable,
        testability_score=max(0.0, min(100.0, score)),
        oracle_pass_mechanism=oracle_mechanism,
        base_commit_failure_mechanism=base_fail_mechanism,
        deterministic_assertions=list(candidate.acceptance_criteria),
        isolation_risks=isolation_risks,
        contract_specificity_ok=contract_specificity_ok,
        rationale=rationale,
    )
