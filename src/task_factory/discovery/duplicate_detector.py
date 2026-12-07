"""Hybrid lexical, structural, and optional LLM semantic duplicate detector."""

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
    return {
        tok
        for tok in _WORD_RE.findall(text.lower())
        if tok not in _STOPWORDS
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _preliminary_rank_key(candidate: FeatureCandidate) -> tuple[int, float, int, str]:
    ev_ok = 1 if (candidate.evidence_validation and candidate.evidence_validation.passed) else 0
    nov_ok = 1 if (candidate.novelty_assessment and candidate.novelty_assessment.status == "novel") else 0
    feas_ok = 1 if (candidate.feasibility_assessment and candidate.feasibility_assessment.feasible) else 0
    test_ok = 1 if (candidate.testability_assessment and candidate.testability_assessment.testable) else 0
    gate_count = ev_ok + nov_ok + feas_ok + test_ok
    avg_hint = (
        candidate.llm_useful_score
        + candidate.llm_relevance_score
        + candidate.llm_difficulty_score
    ) / 3.0
    return (-gate_count, -avg_hint, candidate.generation_round, candidate.candidate_id)


def detect_duplicates(
    candidates: list[FeatureCandidate],
    *,
    config: DiscoveryConfig,
    llm_provider: LLMProvider | None = None,
) -> list[FeatureCandidate]:
    """Identify semantic duplicates without penalizing distinct features in the same module."""
    ordered = sorted(candidates, key=_preliminary_rank_key)
    accepted_canonical: list[FeatureCandidate] = []
    borderline_pairs: list[tuple[FeatureCandidate, FeatureCandidate, float, float, float]] = []

    for cand in ordered:
        title_tokens = _content_tokens(cand.title)
        behavior_tokens = _content_tokens(
            f"{cand.title} {cand.proposed_behavior} {cand.api_surface_impact} "
            + " ".join(cand.acceptance_criteria)
        )
        sym_set = set(cand.affected_logical_symbol_ids) or set(cand.affected_symbols)

        matched_dup: tuple[FeatureCandidate, float, float, float] | None = None
        best_borderline: tuple[FeatureCandidate, float, float, float] | None = None

        for prev in accepted_canonical:
            prev_title = _content_tokens(prev.title)
            prev_behavior = _content_tokens(
                f"{prev.title} {prev.proposed_behavior} {prev.api_surface_impact} "
                + " ".join(prev.acceptance_criteria)
            )
            prev_syms = set(prev.affected_logical_symbol_ids) or set(prev.affected_symbols)

            title_sim = _jaccard(title_tokens, prev_title)
            behav_sim = _jaccard(behavior_tokens, prev_behavior)
            sym_overlap = _jaccard(sym_set, prev_syms)

            # Combined similarity emphasizes title + proposed behavior rather than module identity alone.
            combined = 0.40 * title_sim + 0.50 * behav_sim + 0.10 * sym_overlap

            if title_sim >= 0.62 or behav_sim >= 0.55 or combined >= 0.58:
                matched_dup = (prev, title_sim, sym_overlap, behav_sim)
                break
            if (behav_sim >= 0.30 or (title_sim >= 0.35 and sym_overlap >= 0.50)):
                if best_borderline is None or behav_sim > best_borderline[3]:
                    best_borderline = (prev, title_sim, sym_overlap, behav_sim)

        if matched_dup is not None:
            prev, title_sim, sym_overlap, behav_sim = matched_dup
            combined = 0.40 * title_sim + 0.50 * behav_sim + 0.10 * sym_overlap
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
            prev, title_sim, sym_overlap, behav_sim = best_borderline
            borderline_pairs.append((cand, prev, title_sim, sym_overlap, behav_sim))
            # Provisionally treat as non-duplicate unless LLM confirms semantic overlap.
            cand.duplicate_decision = DuplicateDecision(
                is_duplicate=False,
                similarity_score=0.40 * title_sim + 0.50 * behav_sim + 0.10 * sym_overlap,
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
                rationale="Distinct behavioral proposal across accepted candidates.",
            )
        accepted_canonical.append(cand)

    # Optional single batched LLM arbitration for borderline pairs.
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
        messages = build_duplicate_check_prompt(candidate_pairs=pairs_payload)
        req = LLMRequest(
            messages=messages,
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
                pair_id = str(dec.get("pair_id") or "")
                mapped = pair_map.get(pair_id)
                if mapped is None:
                    continue
                cand, prev, t_sim, s_ov, b_sim = mapped
                is_dup = bool(dec.get("is_duplicate", False))
                combined = 0.40 * t_sim + 0.50 * b_sim + 0.10 * s_ov
                cand.duplicate_decision = DuplicateDecision(
                    is_duplicate=is_dup,
                    duplicate_of_candidate_id=prev.candidate_id if is_dup else None,
                    similarity_score=combined,
                    lexical_similarity=t_sim,
                    symbol_overlap=s_ov,
                    behavioral_similarity=b_sim,
                    llm_semantic_overlap=is_dup,
                    rationale=str(dec.get("rationale") or ""),
                )
        except LLMProviderError as exc:
            log_event(
                LOGGER,
                30,
                "discovery.duplicates.llm_skipped",
                "Skipping optional LLM duplicate check due to provider/budget error.",
                category=exc.category,
            )

    return candidates
