"""Diversity-aware top-K feature selection without compromising quality or novelty gates."""

from __future__ import annotations

from task_factory.discovery.models import DiscoveryStatus, FeatureCandidate


def select_diverse_features(
    candidates: list[FeatureCandidate],
    *,
    target_count: int = 5,
    source_analysis_status: str = "complete",
) -> tuple[list[FeatureCandidate], list[FeatureCandidate], DiscoveryStatus]:
    """Select up to `target_count` qualified, substantively distinct feature opportunities."""
    qualified = [c for c in candidates if c.mandatory_gates_passed]
    qualified.sort(key=lambda c: (-c.overall_score, c.candidate_id))

    selected: list[FeatureCandidate] = []
    remaining = list(qualified)
    used_areas: set[str] = set()
    used_categories: set[str] = set()
    used_modules: set[str] = set()
    used_difficulties: set[str] = set()

    while remaining and len(selected) < target_count:
        best_idx = 0
        best_priority = -1e9
        best_rationale = ""

        for idx, cand in enumerate(remaining):
            area_new = cand.repository_area not in used_areas
            cat_new = cand.category not in used_categories
            mods = set(cand.affected_modules)
            mod_new = bool(mods) and mods.isdisjoint(used_modules)
            diff_new = cand.difficulty not in used_difficulties

            diversity_bonus = (
                (14.0 if area_new else 0.0)
                + (8.0 if cat_new else 0.0)
                + (6.0 if mod_new else 0.0)
                + (3.0 if diff_new else 0.0)
            )
            priority = cand.overall_score + diversity_bonus
            if priority > best_priority:
                best_priority = priority
                best_idx = idx
                parts = []
                if area_new:
                    parts.append(f"introduces repository area '{cand.repository_area}'")
                else:
                    parts.append(f"adds second orthogonal capability in '{cand.repository_area}'")
                if cat_new:
                    parts.append(f"new category '{cand.category}'")
                if mod_new:
                    parts.append(f"disjoint modules ({', '.join(sorted(mods)[:3])})")
                if diff_new:
                    parts.append(f"difficulty '{cand.difficulty}'")
                best_rationale = "; ".join(parts) + "."

        chosen = remaining.pop(best_idx)
        chosen.selection_status = "selected"
        chosen.diversity_rationale = best_rationale
        selected.append(chosen)
        used_areas.add(chosen.repository_area)
        used_categories.add(chosen.category)
        used_modules.update(chosen.affected_modules)
        used_difficulties.add(chosen.difficulty)

    for runner_up in remaining:
        runner_up.selection_status = "not_selected"
        runner_up.diversity_rationale = (
            "Qualified candidate excluded from final set due to top-K capacity or lower diversity-adjusted rank."
        )

    rejected = [c for c in candidates if not c.mandatory_gates_passed]
    for rej in rejected:
        rej.selection_status = "rejected"

    if len(selected) < target_count:
        status: DiscoveryStatus = "insufficient_candidates"
    elif source_analysis_status == "partial":
        status = "partial_profile_complete"
    else:
        status = "complete"

    return selected, rejected, status
