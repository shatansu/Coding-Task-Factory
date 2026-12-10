"""Strict multi-signal base-commit and upstream novelty validation engine."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import tempfile
from typing import Any

from task_factory.command_runner import CommandRunner
from task_factory.config import DiscoveryConfig
from task_factory.discovery.context_retriever import WorkspaceContextRetriever
from task_factory.discovery.models import (
    FeatureCandidate,
    NoveltyAssessment,
    NoveltyClassificationDetail,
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

LOGGER = get_logger("task_factory.discovery.novelty")

_PARAM_ASSIGN_RE = re.compile(r"\b([a-z][a-z0-9_]{2,})\s*=")
_BACKTICK_IDENT_RE = re.compile(r"`([a-zA-Z_][a-zA-Z0-9_.]*)(?:\([^`]*\))?`")
_WORD_RE = re.compile(r"[a-z0-9_]{3,}")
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
        "return",
        "returns",
        "value",
        "values",
        "default",
        "parameter",
        "class",
        "function",
        "module",
        "capability",
    }
)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _behavior_tokens(text: str) -> set[str]:
    return {tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _extract_proposed_new_identifiers(candidate: FeatureCandidate) -> set[str]:
    """Extract explicit parameter/method names proposed as additions in behavior/impact."""
    text = f"{candidate.api_surface_impact}\n{candidate.proposed_behavior}"
    identifiers: set[str] = set()
    for match in _PARAM_ASSIGN_RE.findall(text):
        identifiers.add(match)
    for match in _BACKTICK_IDENT_RE.findall(text):
        leaf = match.rsplit(".", 1)[-1]
        if len(leaf) >= 3:
            identifiers.add(leaf)
    return identifiers


def _check_existing_signatures_and_behavior(
    candidate: FeatureCandidate,
    profile: LoadedRepositoryProfile,
) -> tuple[list[str], list[str], bool]:
    """Detect direct signature collisions AND close existing symbol/docstring behavioral overlap."""
    proposed = _extract_proposed_new_identifiers(candidate)
    matching_symbols: list[str] = []
    evidence: list[str] = []
    partial_signal = False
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
                    lowered_beh = candidate.proposed_behavior.lower()
                    lowered_title = candidate.title.lower()
                    if (
                        f"new `{ident}`" in lowered_beh
                        or f"add `{ident}`" in lowered_beh
                        or f"new {ident}" in lowered_beh
                        or f"add {ident}" in lowered_title
                    ):
                        full = f"{mod}.{qname}"
                        if full not in matching_symbols:
                            matching_symbols.append(full)
                        evidence.append(f"Symbol `{full}` already exists in base commit.")

    # Behavioral token comparison across docstrings of existing symbols (catches renamed duplicates).
    cand_tokens = _behavior_tokens(f"{candidate.title} {candidate.proposed_behavior}")
    if cand_tokens:
        for sym in profile.symbols:
            if sym.get("visibility") != "public" or sym.get("is_nested"):
                continue
            sym_doc = str(sym.get("docstring") or "")
            if len(sym_doc) < 20:
                continue
            sym_tokens = _behavior_tokens(
                f"{sym.get('qualified_name') or ''} {sym_doc}"
            )
            if not sym_tokens:
                continue
            overlap = len(cand_tokens & sym_tokens) / max(1, min(len(cand_tokens), len(sym_tokens)))
            if overlap >= 0.70 and len(cand_tokens & sym_tokens) >= 4:
                full = f"{sym.get('module_name')}.{sym.get('qualified_name')}"
                if full not in matching_symbols:
                    matching_symbols.append(full)
                evidence.append(
                    f"Existing public symbol `{full}` already describes closely matching behavior (overlap {overlap:.2f})."
                )
            elif overlap >= 0.50 and len(cand_tokens & sym_tokens) >= 3:
                full = f"{sym.get('module_name')}.{sym.get('qualified_name')}"
                if full not in matching_symbols:
                    matching_symbols.append(full)
                partial_signal = True

    return matching_symbols, evidence, partial_signal


def _search_upstream_corpus(
    *,
    candidates: list[FeatureCandidate],
    source_root: Path,
    source_label: str,
    commit_sha: str | None,
    retrieved_at: str,
) -> dict[str, tuple[UpstreamCheckStatus, str, list[str]]]:
    """Scan an upstream snapshot/clone strictly read-only using identifier AND behavioral search."""
    results: dict[str, tuple[UpstreamCheckStatus, str, list[str]]] = {}
    corpus_parts: list[tuple[str, str]] = []
    partial_scan = False

    if source_root.is_file():
        corpus_parts.append(
            (source_root.name, source_root.read_text(encoding="utf-8", errors="replace")[:200_000])
        )
    elif source_root.is_dir():
        matched_paths: list[Path] = []
        for pattern in ("CHANGES*", "CHANGELOG*", "src/**/*.py", "**/*.py"):
            for path in sorted(source_root.glob(pattern)):
                if path.is_file() and ".git" not in path.parts and path not in matched_paths:
                    matched_paths.append(path)
        if len(matched_paths) > 120:
            partial_scan = True
            matched_paths = matched_paths[:120]
        for path in matched_paths:
            rel = str(path.relative_to(source_root)).replace("\\", "/")
            corpus_parts.append((rel, path.read_text(encoding="utf-8", errors="replace")[:50_000]))
    else:
        for c in candidates:
            results[c.candidate_id] = (
                "unavailable",
                f"Upstream source path is invalid or unreadable: {source_root}",
                [],
            )
        return results

    if not corpus_parts:
        for c in candidates:
            results[c.candidate_id] = (
                "partial_search",
                f"Upstream snapshot {source_label} contained no searchable source/changelog files.",
                [],
            )
        return results

    for cand in candidates:
        proposed = _extract_proposed_new_identifiers(cand)
        cand_tokens = _behavior_tokens(
            f"{cand.title} {cand.proposed_behavior} {cand.api_surface_impact}"
        )
        id_hits: list[str] = []
        beh_hits: list[str] = []

        for rel, content in corpus_parts:
            for ident in sorted(proposed):
                if len(ident) >= 4 and re.search(
                    rf"\b(?:def\s+{re.escape(ident)}|class\s+{re.escape(ident)}|{re.escape(ident)}\s*=)\b",
                    content,
                ):
                    id_hits.append(f"{rel}: definition/arg `{ident}`")

            # Check behavioral token matches across changelog lines & docstrings.
            if len(cand_tokens) >= 3:
                for line in content.splitlines():
                    line_stripped = line.strip()
                    if len(line_stripped) < 20:
                        continue
                    line_tokens = _behavior_tokens(line_stripped)
                    shared = cand_tokens & line_tokens
                    if len(shared) >= max(4, len(cand_tokens) // 2 + 1):
                        beh_hits.append(f"{rel}: {line_stripped[:120]}")
                        break

        all_hits = list(dict.fromkeys([*id_hits, *beh_hits]))[:5]
        if all_hits:
            results[cand.candidate_id] = (
                "found_in_upstream",
                (
                    f"Matching behavior/identifier detected in upstream {source_label} "
                    f"(ref={commit_sha or 'snapshot'}): {all_hits[0]}"
                ),
                all_hits,
            )
        elif partial_scan:
            results[cand.candidate_id] = (
                "partial_search",
                (
                    f"Partial scan of upstream {source_label} (file cap reached) found no match; "
                    "cannot confirm upstream novelty conclusively."
                ),
                [],
            )
        else:
            results[cand.candidate_id] = (
                "not_found_in_upstream",
                (
                    f"No matching identifier or behavioral signature found in upstream {source_label} "
                    f"(checked at {retrieved_at})."
                ),
                [],
            )
    return results


def _run_upstream_verification(
    candidates: list[FeatureCandidate],
    *,
    config: DiscoveryConfig,
    workspace_root: Path,
    runner: CommandRunner | None = None,
) -> tuple[UpstreamVerificationSummary, dict[str, tuple[UpstreamCheckStatus, str, list[str]]]]:
    """Verify upstream state cleanly via local snapshot or isolated temporary remote clone."""
    retrieved_at = _now_utc_iso()
    cmd_runner = runner or CommandRunner()

    if config.upstream_snapshot_path is not None:
        snap = config.upstream_snapshot_path.expanduser().resolve()
        if not snap.exists():
            note = f"Configured upstream_snapshot_path does not exist: {snap}"
            per_cand = {c.candidate_id: ("unavailable", note, []) for c in candidates}
            summary = UpstreamVerificationSummary(
                configured=True,
                mode="local_snapshot",
                verification_status="unavailable",
                source_reference=str(snap),
                verified_against_ref=snap.name,
                retrieved_at=retrieved_at,
                limitation=note,
            )
            return summary, per_cand

        commit_sha: str | None = None
        if snap.is_dir():
            git_res = cmd_runner.run_local(
                ["git", "-C", str(snap), "rev-parse", "HEAD"],
                timeout=15,
                check=False,
            )
            if git_res.succeeded and git_res.stdout.strip():
                commit_sha = git_res.stdout.strip().lower()
        elif snap.is_file():
            commit_sha = hashlib.sha256(snap.read_bytes()).hexdigest()[:16]

        per_cand = _search_upstream_corpus(
            candidates=candidates,
            source_root=snap,
            source_label=snap.name,
            commit_sha=commit_sha,
            retrieved_at=retrieved_at,
        )
        statuses = {val[0] for val in per_cand.values()}
        ver_status = (
            "partial_search"
            if "partial_search" in statuses
            else ("unavailable" if "unavailable" in statuses else "verified")
        )
        summary = UpstreamVerificationSummary(
            configured=True,
            mode="local_snapshot",
            verification_status=ver_status,  # type: ignore[arg-type]
            source_reference=str(snap),
            verified_against_ref=snap.name,
            resolved_commit_sha=commit_sha,
            retrieved_at=retrieved_at,
            evidence=[ev for val in per_cand.values() for ev in val[2]][:8],
            limitation=(
                "Partial upstream directory scan reached file limit."
                if ver_status == "partial_search"
                else None
            ),
        )
        return summary, per_cand

    if config.upstream_remote_url and config.upstream_ref:
        remote_url = config.upstream_remote_url.strip()
        remote_ref = config.upstream_ref.strip()
        safe_parent = workspace_root.parent if workspace_root.parent.exists() else Path(tempfile.gettempdir())

        # Always clone into an isolated temporary checkout outside both base workspace and target repo.
        with tempfile.TemporaryDirectory(prefix="upstream-check-", dir=str(safe_parent)) as tmp_dir:
            clone_dir = Path(tmp_dir) / "upstream_repo"
            clone_res = cmd_runner.run_local(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--branch",
                    remote_ref,
                    "--single-branch",
                    "--quiet",
                    remote_url,
                    str(clone_dir),
                ],
                timeout=30,
                check=False,
            )
            if not clone_res.succeeded:
                # Try resolving a remote ref / SHA locally inside an empty isolated repo if --branch rejected a commit SHA.
                init_res = cmd_runner.run_local(["git", "init", "--quiet", str(clone_dir)], timeout=10, check=False)
                fetch_ok = False
                if init_res.succeeded:
                    fetch_res = cmd_runner.run_local(
                        ["git", "-C", str(clone_dir), "fetch", "--depth", "1", remote_url, remote_ref],
                        timeout=30,
                        check=False,
                    )
                    if fetch_res.succeeded:
                        chk_res = cmd_runner.run_local(
                            ["git", "-C", str(clone_dir), "checkout", "--quiet", "FETCH_HEAD"],
                            timeout=15,
                            check=False,
                        )
                        fetch_ok = chk_res.succeeded
                    else:
                        err_msg = (fetch_res.stderr or clone_res.stderr or "git fetch failed").strip()[:220]
                else:
                    err_msg = (clone_res.stderr or "git clone failed").strip()[:220]

                if not fetch_ok:
                    note = (
                        f"Upstream remote retrieval failed for {remote_url!r} ref {remote_ref!r}: {err_msg}"
                    )
                    per_cand = {c.candidate_id: ("unavailable", note, []) for c in candidates}
                    summary = UpstreamVerificationSummary(
                        configured=True,
                        mode="remote_ref",
                        verification_status="unavailable",
                        source_reference=remote_url,
                        verified_against_ref=remote_ref,
                        retrieved_at=retrieved_at,
                        limitation=note,
                    )
                    return summary, per_cand

            sha_res = cmd_runner.run_local(
                ["git", "-C", str(clone_dir), "rev-parse", "HEAD"],
                timeout=10,
                check=False,
            )
            resolved_sha = sha_res.stdout.strip().lower() if sha_res.succeeded else None
            per_cand = _search_upstream_corpus(
                candidates=candidates,
                source_root=clone_dir,
                source_label=f"{remote_url}@{remote_ref}",
                commit_sha=resolved_sha,
                retrieved_at=retrieved_at,
            )
            statuses = {val[0] for val in per_cand.values()}
            ver_status = "partial_search" if "partial_search" in statuses else "verified"
            summary = UpstreamVerificationSummary(
                configured=True,
                mode="remote_ref",
                verification_status=ver_status,  # type: ignore[arg-type]
                source_reference=remote_url,
                verified_against_ref=remote_ref,
                resolved_commit_sha=resolved_sha,
                retrieved_at=retrieved_at,
                evidence=[ev for val in per_cand.values() for ev in val[2]][:8],
                limitation=(
                    "Remote verification is read-only inside a separate temporary checkout."
                    if ver_status == "verified"
                    else "Partial remote repository scan reached file cap."
                ),
            )
            return summary, per_cand

    summary = build_upstream_summary(config)
    per_cand = {
        c.candidate_id: ("not_checked", summary.limitation or "Upstream check disabled.", [])
        for c in candidates
    }
    return summary, per_cand


def build_upstream_summary(config: DiscoveryConfig) -> UpstreamVerificationSummary:
    """Describe the configured upstream verification policy and explicit limitations."""
    if config.upstream_snapshot_path is not None:
        return UpstreamVerificationSummary(
            configured=True,
            mode="local_snapshot",
            verification_status="verified",
            source_reference=str(config.upstream_snapshot_path),
            verified_against_ref=config.upstream_snapshot_path.name,
            limitation=None,
        )
    if config.upstream_remote_url and config.upstream_ref:
        return UpstreamVerificationSummary(
            configured=True,
            mode="remote_ref",
            verification_status="verified",
            source_reference=config.upstream_remote_url,
            verified_against_ref=config.upstream_ref,
            limitation=(
                "Remote ref verification runs inside an isolated temporary checkout without modifying "
                "the original target repository."
            ),
        )
    return UpstreamVerificationSummary(
        configured=False,
        mode="disabled",
        verification_status="disabled",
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
    runner: CommandRunner | None = None,
) -> tuple[list[FeatureCandidate], UpstreamVerificationSummary]:
    """Perform strict base-commit + upstream novelty validation defaulting to uncertain_novelty."""
    if not candidates:
        return candidates, build_upstream_summary(config)

    upstream_summary, upstream_results = _run_upstream_verification(
        candidates,
        config=config,
        workspace_root=workspace_root,
        runner=runner,
    )

    pending_llm: list[FeatureCandidate] = []
    min_conf = float(config.min_novelty_confidence)

    for candidate in candidates:
        matching_syms, collision_evidence, partial_sig = _check_existing_signatures_and_behavior(
            candidate, profile
        )

        # Multiple targeted searches across source, tests, and docs/changelogs.
        queries_run: list[str] = []
        base_query = f"{candidate.title} {candidate.proposed_behavior} {candidate.api_surface_impact}"
        src_bundle = retriever.retrieve(
            base_query,
            focus_areas=[candidate.repository_area],
            focus_modules=candidate.affected_modules,
            source_kinds=("source_code",),
            max_chunks=3,
            budget_chars=min(4000, config.context_char_budget),
        )
        queries_run.append(f"source_code: {candidate.title} ({len(src_bundle.chunks)} hit(s))")

        test_bundle = retriever.retrieve(
            f"{candidate.title} {candidate.proposed_behavior} {' '.join(candidate.acceptance_criteria[:2])}",
            focus_modules=candidate.affected_modules,
            source_kinds=("test_code",),
            max_chunks=2,
            budget_chars=min(3000, config.context_char_budget),
        )
        queries_run.append(f"test_code: {candidate.title} ({len(test_bundle.chunks)} hit(s))")

        doc_bundle = retriever.retrieve(
            f"{candidate.title} {candidate.api_surface_impact} changelog release",
            source_kinds=("documentation",),
            max_chunks=3,
            budget_chars=min(3000, config.context_char_budget),
        )
        queries_run.append(f"documentation: {candidate.title} ({len(doc_bundle.chunks)} hit(s))")

        doc_matches = [
            f"{chunk.file_path}:{chunk.start_line}-{chunk.end_line}"
            for chunk in doc_bundle.chunks
        ]

        up_status, up_notes, up_evidence = upstream_results.get(
            candidate.candidate_id,
            ("not_checked", upstream_summary.limitation or "Not checked.", []),
        )

        # Conservative initialization: NEVER assume novelty merely from absent collisions.
        base_status: NoveltyStatus = "uncertain_novelty"
        detail: NoveltyClassificationDetail = (
            "partial_existing_capability" if partial_sig else "uncertain_novelty"
        )
        score = 40.0
        confidence = 40.0
        rationale = (
            "Base deterministic search found partial related capability; awaiting semantic confirmation."
            if partial_sig
            else "Deterministic search found no exact identifier collision; awaiting grounded semantic confirmation."
        )

        if collision_evidence:
            base_status = "existing_behavior"
            detail = "existing_behavior"
            score = 15.0
            confidence = 90.0
            rationale = "; ".join(collision_evidence)
        elif not candidate.why_new_feature or len(candidate.why_new_feature.strip()) < 20:
            base_status = "uncertain_novelty"
            detail = "uncertain_novelty"
            score = 25.0
            confidence = 25.0
            rationale = "Candidate lacks substantive justification distinguishing proposed feature from baseline."

        overall_status: NoveltyStatus = base_status
        if up_status == "found_in_upstream":
            overall_status = "existing_behavior"
            detail = "existing_behavior"
            score = min(score, 10.0)
        elif up_status in ("unavailable", "check_failed", "partial_search") and overall_status == "novel":
            overall_status = "uncertain_novelty"

        candidate.novelty_assessment = NoveltyAssessment(
            status=overall_status,
            base_commit_status=base_status,
            classification_detail=detail,
            confidence=confidence,
            novelty_score=score,
            rationale=rationale,
            targeted_queries_run=queries_run,
            matching_symbols=matching_syms,
            matching_docs_or_changelog=doc_matches[:6],
            evidence_against_existing=collision_evidence,
            upstream_status=up_status,
            upstream_commit_sha=upstream_summary.resolved_commit_sha,
            upstream_retrieved_at=upstream_summary.retrieved_at,
            upstream_evidence=up_evidence,
            upstream_notes=up_notes,
            llm_semantic_check_used=False,
        )
        candidate.evaluation_history.append(
            f"novelty_deterministic: base={base_status} upstream={up_status}"
        )

        if base_status != "existing_behavior" and up_status != "found_in_upstream":
            pending_llm.append(candidate)

    # Mandatory semantic behavioral check for unresolved candidates when enabled & budgeted.
    if pending_llm:
        if llm_provider is None or not config.enable_llm_semantic_checks:
            reason_suffix = (
                "LLM semantic novelty verification was skipped or disabled; "
                "cannot approve novelty without grounded semantic analysis."
            )
            for cand in pending_llm:
                if cand.novelty_assessment is not None:
                    cand.novelty_assessment.status = "uncertain_novelty"
                    cand.novelty_assessment.base_commit_status = "uncertain_novelty"
                    cand.novelty_assessment.rationale = f"{cand.novelty_assessment.rationale} {reason_suffix}"
        else:
            batch_size = 6
            for start in range(0, len(pending_llm), batch_size):
                chunk_cands = pending_llm[start : start + batch_size]
                if llm_provider.budget.remaining_requests <= 0:
                    for unresolved in pending_llm[start:]:
                        if unresolved.novelty_assessment is not None:
                            unresolved.novelty_assessment.status = "uncertain_novelty"
                            unresolved.novelty_assessment.base_commit_status = "uncertain_novelty"
                            unresolved.novelty_assessment.rationale = (
                                "LLM API request budget exhausted before semantic novelty check completed; "
                                "retaining uncertain_novelty."
                            )
                    break

                combined_query = " ".join(
                    f"{c.title} {c.proposed_behavior} {c.api_surface_impact}" for c in chunk_cands
                )
                bundle = retriever.retrieve(
                    combined_query,
                    focus_modules=[m for c in chunk_cands for m in c.affected_modules[:2]],
                    source_kinds=("source_code", "test_code", "documentation"),
                    max_chunks=min(9, config.max_source_excerpts_per_query + 3),
                    budget_chars=config.context_char_budget,
                )
                payload = [
                    {
                        "candidate_id": c.candidate_id,
                        "title": c.title,
                        "proposed_behavior": c.proposed_behavior,
                        "api_surface_impact": c.api_surface_impact,
                        "why_new_feature": c.why_new_feature,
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
                        "discovery.novelty.llm_failed",
                        "Semantic novelty verification failed; keeping unresolved candidates uncertain.",
                        category=exc.category,
                    )
                    for unresolved in pending_llm[start:]:
                        if unresolved.novelty_assessment is not None:
                            unresolved.novelty_assessment.status = "uncertain_novelty"
                            unresolved.novelty_assessment.base_commit_status = "uncertain_novelty"
                            unresolved.novelty_assessment.rationale = (
                                f"Semantic novelty verification failed ({exc.category}); retaining uncertain_novelty."
                            )
                    break

                resp_data = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
                by_id = {c.candidate_id: c for c in chunk_cands}
                verified_cids: set[str] = set()

                for item in resp_data.get("assessments") or []:
                    if not isinstance(item, dict):
                        continue
                    cid = str(item.get("candidate_id") or "")
                    cand = by_id.get(cid)
                    if cand is None or cand.novelty_assessment is None:
                        continue
                    verified_cids.add(cid)
                    cand.novelty_assessment.llm_semantic_check_used = True

                    verdict_raw = str(item.get("status") or "uncertain_novelty").strip()
                    class_raw = str(item.get("classification") or "").strip()
                    rationale_text = str(item.get("rationale") or "").strip()

                    try:
                        llm_score = float(item.get("novelty_score", 0.0))
                    except (TypeError, ValueError):
                        llm_score = 0.0
                    try:
                        llm_conf = float(item.get("confidence", llm_score))
                    except (TypeError, ValueError):
                        llm_conf = llm_score

                    for m_sym in item.get("matching_symbols") or []:
                        if str(m_sym) and str(m_sym) not in cand.novelty_assessment.matching_symbols:
                            cand.novelty_assessment.matching_symbols.append(str(m_sym))

                    if verdict_raw == "existing_behavior" or class_raw == "existing_behavior":
                        cand.novelty_assessment.base_commit_status = "existing_behavior"
                        cand.novelty_assessment.status = "existing_behavior"
                        cand.novelty_assessment.classification_detail = "existing_behavior"
                        cand.novelty_assessment.novelty_score = min(20.0, max(0.0, llm_score))
                        cand.novelty_assessment.confidence = max(0.0, min(100.0, llm_conf))
                        cand.novelty_assessment.rationale = (
                            rationale_text or "Semantic novelty review identified equivalent existing functionality."
                        )
                        continue

                    # Require explicit novel verdict + substantive rationale + confidence >= threshold.
                    meaningful_rationale = len(rationale_text) >= 20
                    if (
                        verdict_raw == "novel"
                        and meaningful_rationale
                        and llm_conf >= min_conf
                        and llm_score >= min_conf
                    ):
                        cand.novelty_assessment.base_commit_status = "novel"
                        cand.novelty_assessment.classification_detail = (
                            class_raw
                            if class_raw in ("novel_extension", "partial_existing_capability")
                            else "novel_extension"
                        )  # type: ignore[assignment]
                        cand.novelty_assessment.novelty_score = min(100.0, llm_score)
                        cand.novelty_assessment.confidence = min(100.0, llm_conf)
                        cand.novelty_assessment.rationale = rationale_text

                        # Keep upstream failures/partial checks separate from base status,
                        # and reject configured-upstream uncertainty rather than silently approving.
                        up_stat = cand.novelty_assessment.upstream_status
                        if up_stat in ("unavailable", "check_failed", "partial_search"):
                            cand.novelty_assessment.status = "uncertain_novelty"
                            cand.novelty_assessment.rationale += (
                                f" Configured upstream check returned '{up_stat}'; overall status kept uncertain."
                            )
                        else:
                            cand.novelty_assessment.status = "novel"
                    else:
                        cand.novelty_assessment.base_commit_status = "uncertain_novelty"
                        cand.novelty_assessment.status = "uncertain_novelty"
                        cand.novelty_assessment.classification_detail = (
                            "partial_existing_capability"
                            if class_raw == "partial_existing_capability"
                            else "uncertain_novelty"
                        )
                        cand.novelty_assessment.novelty_score = min(45.0, max(0.0, llm_score))
                        cand.novelty_assessment.confidence = max(0.0, min(100.0, llm_conf))
                        fail_reasons = []
                        if verdict_raw != "novel":
                            fail_reasons.append(f"verdict={verdict_raw!r}")
                        if not meaningful_rationale:
                            fail_reasons.append("insufficient rationale")
                        if llm_conf < min_conf or llm_score < min_conf:
                            fail_reasons.append(
                                f"confidence/score ({llm_conf:.1f}/{llm_score:.1f}) below minimum {min_conf:.1f}"
                            )
                        cand.novelty_assessment.rationale = (
                            f"{rationale_text} " if rationale_text else ""
                        ) + f"[Retained uncertain_novelty: {', '.join(fail_reasons)}]"

                # Any candidate omitted by an incomplete LLM assessment response MUST remain uncertain!
                for cid, cand in by_id.items():
                    if cid not in verified_cids and cand.novelty_assessment is not None:
                        cand.novelty_assessment.status = "uncertain_novelty"
                        cand.novelty_assessment.base_commit_status = "uncertain_novelty"
                        cand.novelty_assessment.confidence = 0.0
                        cand.novelty_assessment.novelty_score = min(cand.novelty_assessment.novelty_score, 35.0)
                        cand.novelty_assessment.rationale = (
                            "Semantic novelty assessment omitted this candidate; retaining uncertain_novelty."
                        )

    return candidates, upstream_summary
