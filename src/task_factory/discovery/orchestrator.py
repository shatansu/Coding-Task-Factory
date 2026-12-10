"""End-to-end orchestration of the Phase 3 AI-Powered Feature Discovery Engine."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
from uuid import uuid4

from task_factory.analyzer.orchestrator import validate_analysis_output_dir
from task_factory.command_runner import CommandRunner
from task_factory.config import FactoryConfig
from task_factory.discovery.capability_analyzer import (
    enrich_capabilities_with_llm,
    extract_deterministic_capabilities,
)
from task_factory.discovery.candidate_generator import (
    compute_candidate_fingerprint,
    generate_candidate_batch,
    generate_initial_candidates,
    validate_candidate_schema_and_area,
)
from task_factory.discovery.context_retriever import WorkspaceContextRetriever
from task_factory.discovery.duplicate_detector import detect_duplicates
from task_factory.discovery.evidence_validator import validate_and_repair_candidate_evidence
from task_factory.discovery.feasibility_checker import (
    apply_semantic_feasibility_and_testability_review,
    assess_candidate_feasibility,
)
from task_factory.discovery.models import (
    DISCOVERY_SCHEMA_VERSION,
    DiscoveryExecutionReport,
    DiscoveryRunMetadata,
    FeatureCandidate,
    UpstreamVerificationSummary,
)
from task_factory.discovery.novelty_checker import (
    assess_candidates_novelty,
    build_upstream_summary,
)
from task_factory.discovery.profile_loader import LoadedRepositoryProfile, load_repository_profile
from task_factory.discovery.reporting import write_discovery_artifacts
from task_factory.discovery.scorer import score_and_gate_candidates
from task_factory.discovery.selector import select_diverse_features
from task_factory.discovery.testability_checker import assess_candidate_testability
from task_factory.errors import AnalysisError, DiscoveryError
from task_factory.llm.base import LLMProvider
from task_factory.llm.factory import create_llm_provider
from task_factory.logging import get_logger, log_event
from task_factory.repo_verifier import assert_repository_verified
from task_factory.workspace import create_isolated_workspace

LOGGER = get_logger("task_factory.discovery.orchestrator")


def _evaluate_new_candidates_incremental(
    new_candidates: list[FeatureCandidate],
    *,
    profile: LoadedRepositoryProfile,
    retriever: WorkspaceContextRetriever,
    config: FactoryConfig,
    workspace_root: Path,
    llm_provider: LLMProvider,
    valid_areas: set[str],
    module_to_area: dict[str, str],
    cmd_runner: CommandRunner,
    evaluated_fingerprints: set[str],
) -> UpstreamVerificationSummary:
    """Evaluate only newly generated or previously unevaluated candidates, avoiding repeated API work."""
    to_evaluate: list[FeatureCandidate] = []
    for cand in new_candidates:
        if not cand.content_fingerprint:
            cand.content_fingerprint = compute_candidate_fingerprint(cand)
        if cand.content_fingerprint in evaluated_fingerprints and cand.evidence_validation is not None:
            continue
        to_evaluate.append(cand)

    if not to_evaluate:
        return build_upstream_summary(config.discovery)

    for cand in to_evaluate:
        validate_candidate_schema_and_area(
            cand,
            valid_areas=valid_areas,
            module_to_area=module_to_area,
        )
        cand.evidence_validation = validate_and_repair_candidate_evidence(
            cand,
            profile=profile,
            retriever=retriever,
        )
        cand.feasibility_assessment = assess_candidate_feasibility(
            cand,
            profile=profile,
        )
        cand.testability_assessment = assess_candidate_testability(
            cand,
            profile=profile,
        )

    _, upstream_summary = assess_candidates_novelty(
        to_evaluate,
        profile=profile,
        retriever=retriever,
        config=config.discovery,
        workspace_root=workspace_root,
        llm_provider=llm_provider,
        runner=cmd_runner,
    )

    apply_semantic_feasibility_and_testability_review(
        to_evaluate,
        retriever=retriever,
        config=config.discovery,
        llm_provider=llm_provider,
    )

    for cand in to_evaluate:
        evaluated_fingerprints.add(cand.content_fingerprint)
    return upstream_summary


def run_discovery_pipeline(
    config: FactoryConfig,
    *,
    llm_provider: LLMProvider | None = None,
    profile_path_override: Path | None = None,
    output_dir_override: Path | None = None,
    allow_mock: bool = False,
    allow_dirty: bool = False,
    env_file: Path | None = None,
    runner: CommandRunner | None = None,
) -> DiscoveryExecutionReport:
    """Execute Phase 3 feature discovery against a verified base-commit isolate."""
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    started_mono = time.monotonic()
    cmd_runner = runner or CommandRunner()

    output_dir = (output_dir_override or (config.artifacts_dir / "discovery")).resolve()
    try:
        validate_analysis_output_dir(config.repository.path, output_dir)
    except AnalysisError as exc:
        raise DiscoveryError(
            f"Discovery output directory ({output_dir}) must not be located inside the target repository ({config.repository.path.resolve()}).",
            code="DISCOVERY_OUTPUT_INSIDE_SOURCE_REPO",
            details=exc.details,
            hint=exc.hint,
        ) from exc

    profile_path = (profile_path_override or config.discovery.profile_path).resolve()
    repo_report = assert_repository_verified(
        config.repository,
        runner=cmd_runner,
        allow_dirty=allow_dirty,
    )
    base_commit = config.repository.expected_base_commit or repo_report.head_commit or ""
    profile = load_repository_profile(
        profile_path,
        expected_base_commit=base_commit or None,
        allow_partial_profile=config.discovery.allow_partial_profile,
    )

    effective_env_file = env_file or config.env_file
    provider = llm_provider or create_llm_provider(
        config.llm,
        env_file=effective_env_file,
        allow_mock=allow_mock,
    )
    upstream_summary = build_upstream_summary(config.discovery)

    log_event(
        LOGGER,
        20,
        "discovery.run.started",
        "Starting Phase 3 feature discovery pipeline.",
        repository=profile.repository_name,
        base_commit=profile.base_commit,
        provider=provider.provider_id,
        protocol=provider.protocol,
        profile=provider.profile_name or config.llm.profile_name,
        model=provider.default_model,
        candidate_pool_size=config.discovery.candidate_pool_size,
        selected_count=config.discovery.selected_count,
    )

    with create_isolated_workspace(
        config.repository.path,
        base_commit=base_commit or profile.base_commit,
        workspace_root=config.workspace.root_dir,
        strategy=config.workspace.isolation_strategy,
        cleanup_on_exit=config.workspace.cleanup_on_exit,
        prefix="discovery-",
        runner=cmd_runner,
    ) as workspace:
        retriever = WorkspaceContextRetriever(
            profile=profile,
            workspace_root=workspace.repo_dir,
            default_char_budget=config.discovery.context_char_budget,
            max_lines_per_excerpt=config.discovery.max_lines_per_excerpt,
            max_chunks_per_query=config.discovery.max_source_excerpts_per_query,
        )

        inventory = extract_deterministic_capabilities(profile, retriever)
        det_caps = [c for c in inventory.capabilities if c.provenance == "deterministic_extraction"]
        valid_areas = {c.area_id for c in (det_caps or inventory.capabilities)}
        module_to_area = {
            mod: c.area_id
            for c in (det_caps or inventory.capabilities)
            for mod in c.primary_modules
        }

        if config.discovery.enable_llm_semantic_checks and provider.budget.remaining_requests > 2:
            inventory = enrich_capabilities_with_llm(
                inventory,
                retriever=retriever,
                llm_provider=provider,
            )

        all_candidates = generate_initial_candidates(
            inventory=inventory,
            retriever=retriever,
            llm_provider=provider,
            target_pool_size=config.discovery.candidate_pool_size,
        )

        evaluated_fingerprints: set[str] = set()
        pair_decision_cache: dict[tuple[str, str], tuple[bool, str]] = {}

        if all_candidates:
            upstream_summary = _evaluate_new_candidates_incremental(
                all_candidates,
                profile=profile,
                retriever=retriever,
                config=config,
                workspace_root=workspace.repo_dir,
                llm_provider=provider,
                valid_areas=valid_areas,
                module_to_area=module_to_area,
                cmd_runner=cmd_runner,
                evaluated_fingerprints=evaluated_fingerprints,
            )

        detect_duplicates(
            all_candidates,
            config=config.discovery,
            llm_provider=provider,
            pair_decision_cache=pair_decision_cache,
        )
        score_and_gate_candidates(all_candidates, config=config.discovery)
        selected, rejected, status = select_diverse_features(
            all_candidates,
            target_count=config.discovery.selected_count,
            source_analysis_status=profile.analysis_status,
        )

        # Bounded incremental regeneration when < selected_count qualify or diversity falls short.
        regeneration_rounds_used = 0
        for round_num in range(2, 2 + config.discovery.max_regeneration_rounds):
            distinct_selected_areas = {c.repository_area for c in selected}
            target_diversity = min(config.discovery.selected_count, max(1, len(det_caps)))
            needs_more = len(selected) < config.discovery.selected_count
            needs_diversity = len(distinct_selected_areas) < target_diversity
            if not (needs_more or needs_diversity):
                break
            if provider.budget.remaining_requests <= 0:
                break

            underrepresented = [c for c in det_caps if c.area_id not in distinct_selected_areas] or det_caps
            focus_caps = underrepresented[: min(4, len(underrepresented))]
            needed_count = max(4, (config.discovery.selected_count - len(selected)) * 2 + 2)
            rejected_notes = [
                f"{r.title} -> {', '.join(r.gate_failures)}"
                for r in rejected
            ]
            new_batch = generate_candidate_batch(
                inventory=inventory,
                retriever=retriever,
                llm_provider=provider,
                focus_capabilities=focus_caps,
                batch_count=needed_count,
                starting_index=len(all_candidates),
                generation_round=round_num,
                existing_titles=[c.title for c in all_candidates],
                rejected_titles_and_reasons=rejected_notes,
                purpose=f"candidate_generation:regen_round_{round_num}",
            )
            if not new_batch:
                break
            regeneration_rounds_used += 1
            all_candidates.extend(new_batch)

            # Evaluate ONLY newly generated candidates incrementally, preserving existing assessments.
            batch_upstream = _evaluate_new_candidates_incremental(
                new_batch,
                profile=profile,
                retriever=retriever,
                config=config,
                workspace_root=workspace.repo_dir,
                llm_provider=provider,
                valid_areas=valid_areas,
                module_to_area=module_to_area,
                cmd_runner=cmd_runner,
                evaluated_fingerprints=evaluated_fingerprints,
            )
            if batch_upstream.configured:
                upstream_summary = batch_upstream

            # Cross-pool deduplication & selection preserving completed candidate evaluations.
            detect_duplicates(
                all_candidates,
                config=config.discovery,
                llm_provider=provider,
                pair_decision_cache=pair_decision_cache,
            )
            score_and_gate_candidates(all_candidates, config=config.discovery)
            selected, rejected, status = select_diverse_features(
                all_candidates,
                target_count=config.discovery.selected_count,
                source_analysis_status=profile.analysis_status,
            )

    limitations = list(profile.discovery_limitations)
    if upstream_summary.limitation:
        limitations.append(upstream_summary.limitation)
    if status == "insufficient_candidates":
        limitations.append(
            f"Only {len(selected)} of {config.discovery.selected_count} requested candidates passed all "
            "mandatory schema, evidence, novelty, feasibility, testability, duplicate, and quality gates."
        )
    if provider.budget.remaining_requests == 0:
        limitations.append(
            f"LLM transport request budget ({provider.budget.max_requests}) was fully utilized during discovery."
        )

    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    duration = time.monotonic() - started_mono
    qualified_count = sum(1 for c in all_candidates if c.mandatory_gates_passed)

    targets_invoked = list(provider.budget.per_target_attempts.values())
    fallback_used = len(targets_invoked) > 1 or any(
        item.get("profile_name")
        and provider.profile_name
        and item.get("profile_name") != provider.profile_name
        for item in targets_invoked
    )
    run_metadata = DiscoveryRunMetadata(
        schema_version=DISCOVERY_SCHEMA_VERSION,
        run_id=uuid4().hex[:12],
        status=status,
        started_at=started_at,
        finished_at=finished_at,
        duration_seconds=duration,
        provider=provider.provider_id,
        provider_id=provider.provider_id,
        protocol=provider.protocol,
        profile_name=provider.profile_name or config.llm.profile_name,
        cost_policy=provider.cost_policy or config.llm.resolved_cost_policy,
        model=provider.default_model,
        fallback_used=fallback_used,
        fallback_profiles_configured=list(config.llm.fallback_profiles)
        if config.llm.fallback_enabled
        else [],
        providers_invoked=targets_invoked,
        repository_name=profile.repository_name,
        base_commit=profile.base_commit,
        profile_path=str(profile_path),
        output_dir=str(output_dir),
        profile_analysis_status=profile.analysis_status,
        total_candidates_generated=len(all_candidates),
        qualified_candidates_count=qualified_count,
        rejected_candidates_count=len(rejected),
        selected_candidates_count=len(selected),
        regeneration_rounds_used=regeneration_rounds_used,
        llm_budget=provider.budget.to_dict(),
        upstream_verification=upstream_summary,
        limitations=limitations,
    )

    emitted_files = write_discovery_artifacts(
        output_dir=output_dir,
        inventory=inventory,
        all_candidates=all_candidates,
        rejected_candidates=rejected,
        selected_candidates=selected,
        run_metadata=run_metadata,
        requested_selected_count=config.discovery.selected_count,
    )

    log_event(
        LOGGER,
        20,
        "discovery.run.finished",
        "Completed Phase 3 feature discovery pipeline.",
        status=status,
        generated=len(all_candidates),
        qualified=qualified_count,
        selected=len(selected),
        rejected=len(rejected),
        duration_seconds=round(duration, 2),
    )

    return DiscoveryExecutionReport(
        status=status,
        capability_inventory=inventory,
        all_candidates=all_candidates,
        rejected_candidates=rejected,
        selected_candidates=selected,
        run_metadata=run_metadata,
        emitted_files=emitted_files,
        limitations=limitations,
    )
