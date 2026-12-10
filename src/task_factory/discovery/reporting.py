"""Atomic artifact writers and Markdown report generation for Phase 3 discovery."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

from task_factory.analyzer.profile_builder import _atomic_write_text
from task_factory.discovery.models import (
    DISCOVERY_SCHEMA_VERSION,
    CapabilityInventory,
    DiscoveryRunMetadata,
    DiscoveryStatus,
    FeatureCandidate,
)


def _json_dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def build_candidate_pool_payload(
    *,
    repository_name: str,
    base_commit: str,
    status: DiscoveryStatus,
    candidates: list[FeatureCandidate],
) -> dict[str, Any]:
    qualified = sum(1 for c in candidates if c.mandatory_gates_passed)
    selected = sum(1 for c in candidates if c.selection_status == "selected")
    rejected = sum(1 for c in candidates if not c.mandatory_gates_passed)
    return {
        "schema_version": DISCOVERY_SCHEMA_VERSION,
        "repository_name": repository_name,
        "base_commit": base_commit,
        "discovery_status": status,
        "candidate_count": len(candidates),
        "qualified_count": qualified,
        "selected_count": selected,
        "rejected_count": rejected,
        "candidates": [c.to_dict() for c in candidates],
    }


def build_rejected_payload(
    *,
    repository_name: str,
    base_commit: str,
    rejected_candidates: list[FeatureCandidate],
) -> dict[str, Any]:
    gate_counts: Counter[str] = Counter()
    for cand in rejected_candidates:
        for failure in cand.gate_failures:
            gate_counts[failure] += 1
    return {
        "schema_version": DISCOVERY_SCHEMA_VERSION,
        "repository_name": repository_name,
        "base_commit": base_commit,
        "rejected_count": len(rejected_candidates),
        "gate_failure_summary": dict(sorted(gate_counts.items())),
        "rejected_candidates": [c.to_dict() for c in rejected_candidates],
    }


def build_selected_payload(
    *,
    repository_name: str,
    base_commit: str,
    status: DiscoveryStatus,
    requested_selected_count: int,
    selected_candidates: list[FeatureCandidate],
) -> dict[str, Any]:
    distinct_areas = sorted({c.repository_area for c in selected_candidates})
    distinct_categories = sorted({c.category for c in selected_candidates})
    return {
        "schema_version": DISCOVERY_SCHEMA_VERSION,
        "repository_name": repository_name,
        "base_commit": base_commit,
        "discovery_status": status,
        "requested_selected_count": requested_selected_count,
        "actual_selected_count": len(selected_candidates),
        "distinct_areas": distinct_areas,
        "distinct_categories": distinct_categories,
        "selected_features": [c.to_dict() for c in selected_candidates],
    }


def render_discovery_markdown(
    *,
    inventory: CapabilityInventory,
    all_candidates: list[FeatureCandidate],
    rejected_candidates: list[FeatureCandidate],
    selected_candidates: list[FeatureCandidate],
    run_metadata: DiscoveryRunMetadata,
) -> str:
    """Render an inspection-ready human summary without overstating static predictions."""
    lines: list[str] = [
        f"# Feature Discovery Report: {run_metadata.repository_name}",
        "",
        "## Overview",
        f"- **Discovery Status**: `{run_metadata.status}`",
        f"- **Base Commit**: `{run_metadata.base_commit}`",
        f"- **Source Profile Status**: `{run_metadata.profile_analysis_status}` (`{run_metadata.profile_path}`)",
        (
            f"- **LLM Profile / Provider / Model**: "
            f"`{run_metadata.profile_name or 'direct'}` / "
            f"`{run_metadata.provider_id or run_metadata.provider}` "
            f"(`{run_metadata.protocol or 'unknown'}`) / `{run_metadata.model}`"
        ),
        f"- **Cost Policy / Fallback Used**: `{run_metadata.cost_policy or 'unknown'}` / `{run_metadata.fallback_used}`",
        f"- **Candidates Generated**: {len(all_candidates)} (Qualified: {run_metadata.qualified_candidates_count}, Rejected: {len(rejected_candidates)}, Selected: {len(selected_candidates)})",
        f"- **Regeneration Rounds Used**: {run_metadata.regeneration_rounds_used}",
        f"- **Runtime Telemetry**: See `discovery_run.json` (duration: {run_metadata.duration_seconds:.2f}s)",
        "",
        "## Epistemic & Upstream Limitations",
        "- Testability verdicts reflect **predicted testability** based on static profile inspection and acceptance criteria, NOT executed test validation.",
        "- Candidate scores reflect heuristic weighted rankings used to compare proposals, NOT objective complexity measurements.",
        "- Token budgets limit estimated/measured tokens consumed and do NOT represent a guaranteed monetary spending limit.",
    ]

    for limitation in run_metadata.limitations:
        lines.append(f"- {limitation}")

    lines.extend(["", "## Repository Capability Map Summary"])
    det_caps = [c for c in inventory.capabilities if c.provenance == "deterministic_extraction"]
    ai_caps = [c for c in inventory.capabilities if c.provenance == "ai_inferred"]
    lines.append(
        f"- Deterministic extracted areas: **{len(det_caps)}** | AI-inferred synthesis records: **{len(ai_caps)}**"
    )
    lines.append("")
    lines.append("| Area | Modules | Public APIs | Mapped Test Files |")
    lines.append("| --- | --- | --- | --- |")
    for cap in det_caps:
        lines.append(
            f"| `{cap.area_id}` | {', '.join(f'`{m}`' for m in cap.primary_modules[:3])} | "
            f"{len(cap.public_apis)} | {len(cap.related_test_files)} |"
        )

    lines.extend(["", f"## Selected Feature Specifications ({len(selected_candidates)})"])
    if not selected_candidates:
        lines.append("_No candidates passed all mandatory gates._")
    for idx, cand in enumerate(selected_candidates, start=1):
        score = cand.overall_score
        lines.extend(
            [
                "",
                f"### {idx}. [{cand.candidate_id}] {cand.title}",
                f"- **Area**: `{cand.repository_area}` | **Category**: `{cand.category}` | **Difficulty**: `{cand.difficulty}` | **Weighted Score**: `{score:.2f}`",
                f"- **Diversity Rationale**: {cand.diversity_rationale or 'N/A'}",
                f"- **Why New Feature**: {cand.why_new_feature}",
                f"- **Problem Statement**: {cand.problem_statement}",
                f"- **Proposed Behavior**: {cand.proposed_behavior}",
                f"- **API Surface Impact**: {cand.api_surface_impact}",
                f"- **Backward Compatibility**: {cand.backward_compatibility_notes}",
                f"- **Affected Modules**: {', '.join(f'`{m}`' for m in cand.affected_modules) or 'None'}",
                f"- **Affected Definition IDs**: {', '.join(f'`{d}`' for d in cand.affected_definition_ids) or 'None'}",
                "- **Acceptance Criteria**:",
            ]
        )
        for ac in cand.acceptance_criteria:
            lines.append(f"  - {ac}")
        lines.append("- **Evidence Anchors**:")
        for ev in cand.evidence_references:
            span = (
                f"{ev.start_line}-{ev.end_line}"
                if ev.start_line is not None and ev.end_line is not None
                else "n/a"
            )
            lines.append(
                f"  - `{ev.file_path}` (lines {span}, verified={ev.verified}): {ev.rationale}"
            )
        lines.append(f"- **Proposed Test Strategy**: {cand.proposed_test_strategy}")

    lines.extend(["", f"## Rejected Candidates Summary ({len(rejected_candidates)})"])
    if not rejected_candidates:
        lines.append("_No rejected candidates._")
    else:
        lines.append("| Candidate ID | Title | Area | Gate Failures | Primary Reason |")
        lines.append("| --- | --- | --- | --- | --- |")
        for rej in rejected_candidates:
            first_reason = (rej.rejection_reasons[0] if rej.rejection_reasons else "").replace("|", "\\|")[:140]
            title_clean = rej.title.replace("|", "\\|")
            lines.append(
                f"| `{rej.candidate_id}` | {title_clean} | `{rej.repository_area}` | "
                f"{', '.join(rej.gate_failures)} | {first_reason} |"
            )

    lines.append("")
    return "\n".join(lines)


def write_discovery_artifacts(
    *,
    output_dir: Path,
    inventory: CapabilityInventory,
    all_candidates: list[FeatureCandidate],
    rejected_candidates: list[FeatureCandidate],
    selected_candidates: list[FeatureCandidate],
    run_metadata: DiscoveryRunMetadata,
    requested_selected_count: int,
) -> dict[str, str]:
    """Atomically write all Phase 3 discovery JSON and Markdown artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "capability_inventory": output_dir / "capability_inventory.json",
        "candidate_features": output_dir / "candidate_features.json",
        "rejected_features": output_dir / "rejected_features.json",
        "selected_features": output_dir / "selected_features.json",
        "discovery_report": output_dir / "discovery_report.md",
        "discovery_run": output_dir / "discovery_run.json",
    }

    emitted_map = {k: str(v) for k, v in paths.items()}
    run_metadata.emitted_files = emitted_map

    _atomic_write_text(paths["capability_inventory"], _json_dumps(inventory.to_dict()))
    _atomic_write_text(
        paths["candidate_features"],
        _json_dumps(
            build_candidate_pool_payload(
                repository_name=run_metadata.repository_name,
                base_commit=run_metadata.base_commit,
                status=run_metadata.status,
                candidates=all_candidates,
            )
        ),
    )
    _atomic_write_text(
        paths["rejected_features"],
        _json_dumps(
            build_rejected_payload(
                repository_name=run_metadata.repository_name,
                base_commit=run_metadata.base_commit,
                rejected_candidates=rejected_candidates,
            )
        ),
    )
    _atomic_write_text(
        paths["selected_features"],
        _json_dumps(
            build_selected_payload(
                repository_name=run_metadata.repository_name,
                base_commit=run_metadata.base_commit,
                status=run_metadata.status,
                requested_selected_count=requested_selected_count,
                selected_candidates=selected_candidates,
            )
        ),
    )
    _atomic_write_text(
        paths["discovery_report"],
        render_discovery_markdown(
            inventory=inventory,
            all_candidates=all_candidates,
            rejected_candidates=rejected_candidates,
            selected_candidates=selected_candidates,
            run_metadata=run_metadata,
        ),
    )
    _atomic_write_text(paths["discovery_run"], _json_dumps(run_metadata.to_dict()))
    return emitted_map
