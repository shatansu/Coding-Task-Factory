"""Multi-signal novelty checker combining deterministic search, upstream checks, and LLM review."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from task_factory.config import DiscoveryConfig
from task_factory.discovery.context_retriever import WorkspaceContextRetriever
from task_factory.discovery.models import (
    FeatureCandidate,
    NoveltyAssessment,
    NoveltyStatus,
    UpstreamCheckStatus,
    UpstreamVerificationSummary,
)
from task_factory.discovery.profile_loader import LoadedRepositoryProfile
from task_factory.discovery.prompts import build_novelty_check_prompt
from task_factory.errors import LLMProviderError
from task_factory.llm.base import LLMProvider
from task_factory.llm.models import LLMRequest
from task_factory.logging import get_logger, log_event
from task_factory.command_runner import CommandRunner

LOGGER = get_logger("task_factory.discovery.novelty")

_PARAM_ASSIGN_RE = re.compile(r"\b([a-z][a-z0-9_]{2,})\s*=")
_BACKTICK_IDENT_RE = re.compile(r"`([a-zA-Z_][a-zA-Z0-9_.]*)(?:\([^`]*\))?`")


def _extract_proposed_new_identifiers(candidate: FeatureCandidate) -> set[str]:
    """Extract explicit parameter/method names proposed as *new* additions in behavior/impact."""
    text = f"{candidate.api_surface_impact}\n{candidate.proposed_behavior}"
    identifiers: set[str] = set()
    for match in _PARAM_ASSIGN_RE.findall(text):
        identifiers.add(match)
    for match in _BACKTICK_IDENT_RE.findall(text):
        leaf = match.rsplit(".", 1)[-1]
        if len(leaf) >= 3:
            identifiers.add(leaf)
    return identifiers


def _check_existing_parameters_and_members(
    candidate: FeatureCandidate,
    profile: LoadedRepositoryProfile,
) -> tuple[list[str], list[str]]:
    """Detect direct signature/member collisions inside cited existing symbols."""
    proposed = _extract_proposed_new_identifiers(candidate)
    if not proposed:
        return [], []

    matching_symbols: list[str] = []
    evidence: list[str] = []
    target_mods = set(candidate.affected_modules)

    for def_id in candidate.affected_definition_ids:
        sym = profile.symbols_by_definition_id.get(def_id)
        if not sym:
            continue
        params: set[str] = set()
        for raw_param in sym.get("parameters") or []:
            if isinstance(raw_param, dict) and raw_param.get("name"):
                params.add(str(raw_param["name"]).lstrip("*"))
            else:
                params.add(str(raw_param).lstrip("*"))
        for ident in sorted(proposed):
            if ident in params and f"{ident}=" in f"{candidate.api_surface_impact} {candidate.proposed_behavior}":
                matching_symbols.append(f"{sym.get('module_name')}.{sym.get('qualified_name')}({ident})")
                evidence.append(
                    f"Parameter `{ident}` already exists on {sym.get('qualified_name')} ({sym.get('definition_id')})."
                )

    for mod in target_mods:
        for sym in profile.symbols_by_module.get(mod, []):
            name = str(sym.get("name") or "")
            qname = str(sym.get("qualified_name") or "")
            for ident in sorted(proposed):
                if ident == name or ident == qname:
                    if f"new `{ident}`" in candidate.proposed_behavior.lower() or f"add `{ident}`" in candidate.proposed_behavior.lower() or f"add {ident}" in candidate.title.lower():
                        full = f"{mod}.{qname}"
                        if full not in matching_symbols:
                            matching_symbols.append(full)
                        evidence.append(f"Symbol `{full}` already exists in base commit.")

    return matching_symbols, evidence


def _search_upstream_snapshot(
    candidate: FeatureCandidate,
    snapshot_path: Path,
) -> tuple[UpstreamCheckStatus, str]:
    """Deterministically search a pinned local upstream snapshot/checkout for proposed symbols."""
    if not snapshot_path.exists():
        return "check_failed", f"Configured upstream snapshot path does not exist: {snapshot_path}"

    proposed = _extract_proposed_new_identifiers(candidate)
    if not proposed:
        return "not_found_in_upstream", f"Checked upstream snapshot {snapshot_path.name}; no exact identifier collision detected."

    corpus_text = ""
    if snapshot_path.is_file():
        corpus_text = snapshot_path.read_text(encoding="utf-8", errors="replace")
    elif snapshot_path.is_dir():
        parts: list[str] = []
        for pattern in ("CHANGES*", "CHANGELOG*", "src/**/*.py"):
            for path in sorted(snapshot_path.glob(pattern))[:80]:
                if path.is_file():
                    parts.append(path.read_text(encoding="utf-8", errors="replace")[:40_000])
        corpus_text = "\n".join(parts)

    hits: list[str] = []
    for ident in sorted(proposed):
        if len(ident) >= 4 and re.search(rf"\b(?:def\s+{re.escape(ident)}|{re.escape(ident)}\s*=)\b", corpus_text):
            hits.append(ident)
    if hits:
        return (
            "found_in_upstream",
            f"Proposed identifier(s) {', '.join(hits)} already appear in pinned upstream snapshot {snapshot_path.name}.",
        )
    return (
        "not_found_in_upstream",
        f"Proposed identifiers not found in pinned upstream snapshot {snapshot_path.name}.",
    )


def _check_upstream_remote_ref(
    candidate: FeatureCandidate,
    *,
    remote_url: str,
    remote_ref: str,
    workspace_root: Path,
) -> tuple[UpstreamCheckStatus, str]:
    """Inspect a locally cached upstream git ref if explicitly configured and fetchable without hanging."""
    runner = CommandRunner(default_timeout_seconds=15)
    # Check if the remote_ref is already an object/ref locally or check ls-remote conservatively.
    res = runner.run(
        ["git", "rev-parse", "--verify", "--quiet", remote_ref],
        cwd=workspace_root,
        check=False,
    )
    if not res.ok:
        return (
            "check_failed",
            f"Upstream ref {remote_ref!r} from {remote_url} is not present in isolated local git object store.",
        )
    proposed = _extract_proposed_new_identifiers(candidate)
    for ident in sorted(proposed):
        if len(ident) < 4:
            continue
        grep_res = runner.run(
            ["git", "grep", "-n", ident, remote_ref, "--", "src/", "CHANGES*"],
            cwd=workspace_root,
            check=False,
        )
        if grep_res.ok and grep_res.stdout.strip():
            return (
                "found_in_upstream",
                f"Identifier {ident!r} matches upstream ref {remote_ref!r}.",
            )
    return "not_found_in_upstream", f"Checked local git ref {remote_ref!r}; no match found."


def build_upstream_summary(config: DiscoveryConfig) -> UpstreamVerificationSummary:
    """Describe the configured upstream verification policy and explicit limitations."""
    if config.upstream_snapshot_path is not None:
        return UpstreamVerificationSummary(
            configured=True,
            mode="local_snapshot",
            source_reference=str(config.upstream_snapshot_path),
            verified_against_ref=config.upstream_snapshot_path.name,
            limitation=None,
        )
    if config.upstream_remote_url and config.upstream_ref:
        return UpstreamVerificationSummary(
            configured=True,
            mode="remote_ref",
            source_reference=config.upstream_remote_url,
            verified_against_ref=config.upstream_ref,
            limitation=(
                "Remote ref inspection relies on fetched git objects or reachable refs; "
                "offline environments cannot fetch uncached upstream commits."
            ),
        )
    return UpstreamVerificationSummary(
        configured=False,
        mode="disabled",
        source_reference=None,
        verified_against_ref=None,
        limitation=(
            "Upstream repository novelty check is NOT configured (no `upstream_snapshot_path` or "
            "`upstream_remote_url` + `upstream_ref`). Features that landed upstream after the "
            "base commit cannot be ruled out automatically without an upstream reference."
        ),
    )


def assess_candidates_novelty(
    candidates: list[FeatureCandidate],
    *,
    profile: LoadedRepositoryProfile,
    retriever: WorkspaceContextRetriever,
    config: DiscoveryConfig,
    workspace_root: Path,
    llm_provider: LLMProvider | None = None,
) -> list[FeatureCandidate]:
    """Run multi-query deterministic novelty search and optional batched LLM verification."""
    upstream_summary = build_upstream_summary(config)
    pending_llm: list[FeatureCandidate] = []

    for candidate in candidates:
        matching_syms, collision_evidence = _check_existing_parameters_and_members(candidate, profile)
        doc_matches: list[str] = []

        # Query code + changelog/docs + tests to spot already-documented behavior.
        query = f"{candidate.title} {candidate.proposed_behavior} {candidate.api_surface_impact}"
        bundle = retriever.retrieve(
            query,
            focus_areas=[candidate.repository_area],
            focus_modules=candidate.affected_modules,
            source_kinds=("source_code", "documentation", "test_code"),
            max_chunks=4,
            budget_chars=min(6000, config.context_char_budget),
        )
        for chunk in bundle.chunks:
            if chunk.source_kind == "documentation":
                doc_matches.append(f"{chunk.file_path}:{chunk.start_line}-{chunk.end_line}")

        upstream_status: UpstreamCheckStatus = "not_checked"
        upstream_notes = upstream_summary.limitation or "Not checked."
        if config.upstream_snapshot_path is not None:
            upstream_status, upstream_notes = _search_upstream_snapshot(
                candidate,
                config.upstream_snapshot_path,
            )
        elif config.upstream_remote_url and config.upstream_ref:
            upstream_status, upstream_notes = _check_upstream_remote_ref(
                candidate,
                remote_url=config.upstream_remote_url,
                remote_ref=config.upstream_ref,
                workspace_root=workspace_root,
            )

        status: NoveltyStatus = "novel"
        score = 84.0
        rationale = "No direct parameter/symbol collision found in static base-commit search."
        if upstream_status == "found_in_upstream":
            status = "existing_behavior"
            score = 10.0
            rationale = upstream_notes
        elif collision_evidence:
            status = "existing_behavior"
            score = 15.0
            rationale = "; ".join(collision_evidence)
        elif not candidate.why_new_feature or len(candidate.why_new_feature.strip()) < 15:
            status = "uncertain_novelty"
            score = 40.0
            rationale = "Candidate lacks clear justification explaining why it is a new feature."

        candidate.novelty_assessment = NoveltyAssessment(
            status=status,
            novelty_score=score,
            rationale=rationale,
            matching_symbols=matching_syms,
            matching_docs_or_changelog=doc_matches[:6],
            evidence_against_existing=collision_evidence,
            upstream_status=upstream_status,
            upstream_notes=upstream_notes,
            llm_semantic_check_used=False,
        )
        if status == "novel":
            pending_llm.append(candidate)

    # Optional bounded batched LLM novelty confirmation (skipped if disabled or out of budget).
    if (
        llm_provider is not None
        and config.enable_llm_semantic_checks
        and pending_llm
        and llm_provider.budget.remaining_requests > 0
    ):
        batch_size = 8
        for start in range(0, len(pending_llm), batch_size):
            if llm_provider.budget.remaining_requests <= 0:
                break
            chunk_cands = pending_llm[start : start + batch_size]
            combined_query = " ".join(
                f"{c.title} {c.api_surface_impact}" for c in chunk_cands
            )
            bundle = retriever.retrieve(
                combined_query,
                focus_modules=[m for c in chunk_cands for m in c.affected_modules[:2]],
                source_kinds=("source_code", "documentation"),
                max_chunks=min(8, config.max_source_excerpts_per_query + 2),
                budget_chars=config.context_char_budget,
            )
            payload = [
                {
                    "candidate_id": c.candidate_id,
                    "title": c.title,
                    "proposed_behavior": c.proposed_behavior,
                    "api_surface_impact": c.api_surface_impact,
                    "affected_modules": c.affected_modules,
                    "affected_symbols": c.affected_symbols,
                }
                for c in chunk_cands
            ]
            messages = build_novelty_check_prompt(
                candidates_payload=payload,
                context_bundle=bundle,
            )
            req = LLMRequest(
                messages=messages,
                purpose=f"novelty_check:batch_{(start // batch_size) + 1}",
                response_format="json",
                json_required_keys=("assessments",),
            )
            try:
                resp = llm_provider.generate(req)
            except LLMProviderError as exc:
                log_event(
                    LOGGER,
                    30,
                    "discovery.novelty.llm_skipped",
                    "Skipping LLM semantic novelty batch due to provider/budget error.",
                    category=exc.category,
                )
                break

            resp_data = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
            by_id = {c.candidate_id: c for c in chunk_cands}
            for item in resp_data.get("assessments") or []:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("candidate_id") or "")
                cand = by_id.get(cid)
                if cand is None or cand.novelty_assessment is None:
                    continue
                verdict_raw = str(item.get("status") or "uncertain_novelty").strip()
                verdict: NoveltyStatus = (
                    verdict_raw
                    if verdict_raw in ("novel", "existing_behavior", "uncertain_novelty")
                    else "uncertain_novelty"
                )
                try:
                    llm_score = max(0.0, min(100.0, float(item.get("novelty_score", 75.0))))
                except (TypeError, ValueError):
                    llm_score = 75.0

                cand.novelty_assessment.llm_semantic_check_used = True
                if verdict != "novel":
                    cand.novelty_assessment.status = verdict
                    cand.novelty_assessment.novelty_score = min(
                        cand.novelty_assessment.novelty_score,
                        llm_score if verdict == "existing_behavior" else min(llm_score, 45.0),
                    )
                    cand.novelty_assessment.rationale = str(
                        item.get("rationale") or cand.novelty_assessment.rationale
                    )
                    for m_sym in item.get("matching_symbols") or []:
                        if str(m_sym) and str(m_sym) not in cand.novelty_assessment.matching_symbols:
                            cand.novelty_assessment.matching_symbols.append(str(m_sym))
                else:
                    cand.novelty_assessment.novelty_score = llm_score
                    if item.get("rationale"):
                        cand.novelty_assessment.rationale = str(item["rationale"])

    return candidates
