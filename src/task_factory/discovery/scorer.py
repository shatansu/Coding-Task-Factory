"""Weighted heuristic candidate scoring and mandatory validation gate enforcement."""

from __future__ import annotations

from task_factory.config import DiscoveryConfig
from task_factory.discovery.models import FeatureCandidate, ScoreBreakdown


def score_and_gate_candidates(
    candidates: list[FeatureCandidate],
    *,
    config: DiscoveryConfig,
) -> list[FeatureCandidate]:
    """Compute weighted scores and enforce all 6 mandatory admission gates."""
    weights = config.weights
    raw_weights = {
        "novelty": weights.novelty,
        "feasibility": weights.feasibility,
        "testability": weights.testability,
        "practical_usefulness": weights.practical_usefulness,
        "repository_relevance": weights.repository_relevance,
        "evaluation_difficulty": weights.evaluation_difficulty,
    }
    weight_sum = sum(raw_weights.values()) or 1.0
    norm_weights = {k: v / weight_sum for k, v in raw_weights.items()}

    for cand in candidates:
        nov_score = cand.novelty_assessment.novelty_score if cand.novelty_assessment else 0.0
        feas_score = (
            cand.feasibility_assessment.feasibility_score if cand.feasibility_assessment else 0.0
        )
        test_score = (
            cand.testability_assessment.testability_score if cand.testability_assessment else 0.0
        )
        useful_score = cand.llm_useful_score
        rel_score = cand.llm_relevance_score
        diff_score = cand.llm_difficulty_score

        weighted_total = (
            nov_score * norm_weights["novelty"]
            + feas_score * norm_weights["feasibility"]
            + test_score * norm_weights["testability"]
            + useful_score * norm_weights["practical_usefulness"]
            + rel_score * norm_weights["repository_relevance"]
            + diff_score * norm_weights["evaluation_difficulty"]
        )

        cand.score_breakdown = ScoreBreakdown(
            novelty=nov_score,
            feasibility=feas_score,
            testability=test_score,
            practical_usefulness=useful_score,
            repository_relevance=rel_score,
            evaluation_difficulty=diff_score,
            weighted_total=weighted_total,
            weights_used={k: round(v, 4) for k, v in norm_weights.items()},
        )

        gate_failures: list[str] = []
        rejection_reasons: list[str] = []

        # Gate 1: Verified evidence references & symbols.
        if cand.evidence_validation is None or not cand.evidence_validation.passed:
            gate_failures.append("evidence_grounding_failed")
            if cand.evidence_validation and cand.evidence_validation.invalid_reasons:
                rejection_reasons.extend(cand.evidence_validation.invalid_reasons)
            else:
                rejection_reasons.append("Evidence validation missing or failed.")

        # Gate 2: Strictly novel (reject existing_behavior & uncertain_novelty).
        if cand.novelty_assessment is None or cand.novelty_assessment.status != "novel":
            status = cand.novelty_assessment.status if cand.novelty_assessment else "unchecked"
            gate_failures.append(f"novelty_gate_failed:{status}")
            reason = (
                cand.novelty_assessment.rationale
                if cand.novelty_assessment
                else "Novelty check did not complete."
            )
            rejection_reasons.append(f"Novelty verdict={status!r}: {reason}")

        # Gate 3: Technical feasibility & prohibited category check.
        if (
            cand.feasibility_assessment is None
            or not cand.feasibility_assessment.feasible
            or cand.feasibility_assessment.prohibited_category is not None
        ):
            gate_failures.append("feasibility_gate_failed")
            reason = (
                cand.feasibility_assessment.rationale
                if cand.feasibility_assessment
                else "Feasibility check missing."
            )
            rejection_reasons.append(f"Feasibility failed: {reason}")

        # Gate 4: Predicted automated testability check.
        if cand.testability_assessment is None or not cand.testability_assessment.testable:
            gate_failures.append("testability_gate_failed")
            reason = (
                cand.testability_assessment.rationale
                if cand.testability_assessment
                else "Testability check missing."
            )
            rejection_reasons.append(f"Testability failed: {reason}")

        # Gate 5: Semantic duplicate exclusion.
        if cand.duplicate_decision is not None and cand.duplicate_decision.is_duplicate:
            gate_failures.append("duplicate_candidate")
            rejection_reasons.append(
                f"Duplicate of {cand.duplicate_decision.duplicate_of_candidate_id}: "
                f"{cand.duplicate_decision.rationale}"
            )

        # Gate 6: Minimum quality threshold.
        if weighted_total < config.min_quality_score:
            gate_failures.append("below_min_quality_score")
            rejection_reasons.append(
                f"Weighted score {weighted_total:.2f} is below configured minimum {config.min_quality_score:.2f}."
            )

        cand.gate_failures = gate_failures
        cand.mandatory_gates_passed = len(gate_failures) == 0
        cand.rejection_reasons = list(dict.fromkeys(rejection_reasons))
        if not cand.mandatory_gates_passed:
            cand.selection_status = "rejected"

    return candidates
