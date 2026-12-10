"""Cross-pool semantic duplicate detector preventing rejected candidates from blocking valid ones."""

from __future__ import annotations

import re
from typing import Any

from task_factory.config import DiscoveryConfig
from task_factory.discovery.models import DuplicateDecision, FeatureCandidate
from task_factory.discovery.prompts import build_duplicate_check_prompt
from task_factory.errors import LLMProviderError
from task_factory.llm.base import LLMProvider
from task_factory.llm.models import LLMRequest
from task_factory.logging import get_logger, log_event

LOGGER = get_logger("task_factory.discovery.duplicates")

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "when",
        "user",
        "add",
        "new",
        "support",
        "feature",
        "allow",
        "method",
        "option",
        "command",
        "should",
        "without",
        "existing",
    }
)
_WORD_RE = re.compile(r"[a-z0-9_]{2,}")


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _is_pre_duplicate_eligible(candidate: FeatureCandidate) -> bool:
    """Only candidates passing schema, evidence, novelty, feasibility, and testability may win canonically."""
    if candidate.schema_validation_errors:
        return False
    if candidate.evidence_validation is None or not candidate.evidence_validation.passed:
        return False
    if candidate.novelty_assessment is None or candidate.novelty_assessment.status != "novel":
        return False
    if candidate.feasibility_assessment is None or not candidate.feasibility_assessment.feasible:
        return False
    if candidate.testability_assessment is None or not candidate.testability_assessment.testable:
        return False
    return True


def _preliminary_rank_key(candidate: FeatureCandidate) -> tuple[int, float, int, str]:
    eligible = 1 if _is_pre_duplicate_eligible(candidate) else 0
    useful = candidate.llm_useful_score if candidate.llm_useful_score is not None else 0.0
    rel = candidate.llm_relevance_score if candidate.llm_relevance_score is not None else 0.0
    diff = candidate.llm_difficulty_score if candidate.llm_difficulty_score is not None else 0.0
    avg_hint = (useful + rel + diff) / 3.0
    return (-eligible, -avg_hint, candidate.generation_round, candidate.candidate_id)


def detect_duplicates(
    candidates: list[FeatureCandidate],
    *,
    config: DiscoveryConfig,
    llm_provider: LLMProvider | None = None,
    pair_decision_cache: dict[tuple[str, str], tuple[bool, str]] | None = None,
) -> list[FeatureCandidate]:
    """Identify cross-pool duplicates without letting rejected candidates eliminate valid ones."""
    cache = pair_decision_cache if pair_decision_cache is not None else {}

    eligible_pool = sorted(
        [c for c in candidates if _is_pre_duplicate_eligible(c)],
        key=_preliminary_rank_key,
    )
    ineligible_pool = sorted(
        [c for c in candidates if not _is_pre_duplicate_eligible(c)],
        key=_preliminary_rank_key,
    )

    accepted_canonical: list[FeatureCandidate] = []
    borderline_pairs: list[tuple[FeatureCandidate, FeatureCandidate, float, float, float]] = []

    def _compare_pair(cand: FeatureCandidate, prev: FeatureCandidate) -> tuple[float, float, float, float]:
        title_tokens = _content_tokens(cand.title)
        behavior_tokens = _content_tokens(
            f"{cand.title} {cand.proposed_behavior} {cand.api_surface_impact} "
            + " ".join(cand.acceptance_criteria)
        )
        sym_set = set(cand.affected_logical_symbol_ids) or set(cand.affected_symbols)

        prev_title = _content_tokens(prev.title)
        prev_behavior = _content_tokens(
            f"{prev.title} {prev.proposed_behavior} {prev.api_surface_impact} "
            + " ".join(prev.acceptance_criteria)
        )
        prev_syms = set(prev.affected_logical_symbol_ids) or set(prev.affected_symbols)

        title_sim = _jaccard(title_tokens, prev_title)
        behav_sim = _jaccard(behavior_tokens, prev_behavior)
        sym_overlap = _jaccard(sym_set, prev_syms)
        combined = 0.40 * title_sim + 0.50 * behav_sim + 0.10 * sym_overlap
        return title_sim, sym_overlap, behav_sim, combined

    # Phase 1: Deduplicate ONLY among pre-gate-eligible candidates so rejected ones cannot block valid ones.
    for cand in eligible_pool:
        matched_dup: tuple[FeatureCandidate, float, float, float, float] | None = None
        best_borderline: tuple[FeatureCandidate, float, float, float, float] | None = None

        for prev in accepted_canonical:
            title_sim, sym_overlap, behav_sim, combined = _compare_pair(cand, prev)
            if title_sim >= 0.62 or behav_sim >= 0.55 or combined >= 0.58:
                matched_dup = (prev, title_sim, sym_overlap, behav_sim, combined)
                break
            if behav_sim >= 0.30 or (title_sim >= 0.35 and sym_overlap >= 0.50):
                if best_borderline is None or behav_sim > best_borderline[3]:
                    best_borderline = (prev, title_sim, sym_overlap, behav_sim, combined)

        if matched_dup is not None:
            prev, title_sim, sym_overlap, behav_sim, combined = matched_dup
            cand.duplicate_decision = DuplicateDecision(
                is_duplicate=True,
                duplicate_of_candidate_id=prev.candidate_id,
                similarity_score=combined,
                lexical_similarity=title_sim,
                symbol_overlap=sym_overlap,
                behavioral_similarity=behav_sim,
                llm_semantic_overlap=None,
                rationale=(
                    f"Substantial title/behavioral overlap with canonical candidate {prev.candidate_id} "
                    f"({prev.title!r})."
                ),
            )
            continue

        if best_borderline is not None:
            prev, title_sim, sym_overlap, behav_sim, combined = best_borderline
            fp_pair = tuple(sorted((cand.content_fingerprint or cand.candidate_id, prev.content_fingerprint or prev.candidate_id)))
            if fp_pair in cache:
                is_dup_cached, cached_reason = cache[fp_pair]
                cand.duplicate_decision = DuplicateDecision(
                    is_duplicate=is_dup_cached,
                    duplicate_of_candidate_id=prev.candidate_id if is_dup_cached else None,
                    similarity_score=combined,
                    lexical_similarity=title_sim,
                    symbol_overlap=sym_overlap,
                    behavioral_similarity=behav_sim,
                    llm_semantic_overlap=is_dup_cached,
                    rationale=cached_reason,
                )
                if not is_dup_cached:
                    accepted_canonical.append(cand)
                continue

            borderline_pairs.append((cand, prev, title_sim, sym_overlap, behav_sim))
            cand.duplicate_decision = DuplicateDecision(
                is_duplicate=False,
                similarity_score=combined,
                lexical_similarity=title_sim,
                symbol_overlap=sym_overlap,
                behavioral_similarity=behav_sim,
                llm_semantic_overlap=None,
                rationale=(
                    f"Moderate overlap with {prev.candidate_id}, below deterministic duplicate threshold."
                ),
            )
        else:
            cand.duplicate_decision = DuplicateDecision(
                is_duplicate=False,
                rationale="Distinct behavioral proposal across eligible candidates.",
            )
        accepted_canonical.append(cand)

    # Optional batched LLM arbitration for newly seen borderline eligible pairs.
    if (
        llm_provider is not None
        and config.enable_llm_semantic_checks
        and borderline_pairs
        and llm_provider.budget.remaining_requests > 0
    ):
        batch = borderline_pairs[:10]
        pairs_payload: list[dict[str, Any]] = []
        pair_map: dict[str, tuple[FeatureCandidate, FeatureCandidate, float, float, float]] = {}
        for idx, item in enumerate(batch, start=1):
            cand, prev, t_sim, s_ov, b_sim = item
            pair_id = f"pair-{idx}"
            pair_map[pair_id] = item
            pairs_payload.append(
                {
                    "pair_id": pair_id,
                    "candidate_a": {
                        "candidate_id": prev.candidate_id,
                        "title": prev.title,
                        "repository_area": prev.repository_area,
                        "proposed_behavior": prev.proposed_behavior,
                        "acceptance_criteria": prev.acceptance_criteria[:3],
                    },
                    "candidate_b": {
                        "candidate_id": cand.candidate_id,
                        "title": cand.title,
                        "repository_area": cand.repository_area,
                        "proposed_behavior": cand.proposed_behavior,
                        "acceptance_criteria": cand.acceptance_criteria[:3],
                    },
                }
            )
        req = LLMRequest(
            messages=build_duplicate_check_prompt(candidate_pairs=pairs_payload),
            purpose="duplicate_check:batch_1",
            response_format="json",
            json_required_keys=("pair_decisions",),
        )
        try:
            resp = llm_provider.generate(req)
            data = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
            for dec in data.get("pair_decisions") or []:
                if not isinstance(dec, dict):
                    continue
                mapped = pair_map.get(str(dec.get("pair_id") or ""))
                if mapped is None:
                    continue
                cand, prev, t_sim, s_ov, b_sim = mapped
                is_dup = bool(dec.get("is_duplicate", False))
                reason = str(dec.get("rationale") or "")
                combined = 0.40 * t_sim + 0.50 * b_sim + 0.10 * s_ov
                fp_pair = tuple(
                    sorted((cand.content_fingerprint or cand.candidate_id, prev.content_fingerprint or prev.candidate_id))
                )
                cache[fp_pair] = (is_dup, reason)
                cand.duplicate_decision = DuplicateDecision(
                    is_duplicate=is_dup,
                    duplicate_of_candidate_id=prev.candidate_id if is_dup else None,
                    similarity_score=combined,
                    lexical_similarity=t_sim,
                    symbol_overlap=s_ov,
                    behavioral_similarity=b_sim,
                    llm_semantic_overlap=is_dup,
                    rationale=reason,
                )
        except LLMProviderError as exc:
            log_event(
                LOGGER,
                30,
                "discovery.duplicates.llm_skipped",
                "Skipping optional LLM duplicate check due to provider/budget error.",
                category=exc.category,
            )

    # Phase 2: Annotate ineligible/rejected candidates against canonical accepted ones for clean reporting.
    canonical_for_rejected = [
        c for c in eligible_pool if c.duplicate_decision is None or not c.duplicate_decision.is_duplicate
    ]
    for cand in ineligible_pool:
        matched: tuple[FeatureCandidate, float, float, float, float] | None = None
        for prev in canonical_for_rejected:
            title_sim, sym_overlap, behav_sim, combined = _compare_pair(cand, prev)
            if title_sim >= 0.62 or behav_sim >= 0.55 or combined >= 0.58:
                matched = (prev, title_sim, sym_overlap, behav_sim, combined)
                break
        if matched is not None:
            prev, title_sim, sym_overlap, behav_sim, combined = matched
            cand.duplicate_decision = DuplicateDecision(
                is_duplicate=True,
                duplicate_of_candidate_id=prev.candidate_id,
                similarity_score=combined,
                lexical_similarity=title_sim,
                symbol_overlap=sym_overlap,
                behavioral_similarity=behav_sim,
                rationale=f"Overlaps accepted candidate {prev.candidate_id} ({prev.title!r}).",
            )
        else:
            cand.duplicate_decision = DuplicateDecision(
                is_duplicate=False,
                rationale="Already rejected on upstream validation gates (not compared canonically against other rejected items).",
            )

    return candidates
