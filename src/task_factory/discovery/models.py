"""Typed domain models for Phase 3 Feature Discovery artifacts and verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

DISCOVERY_SCHEMA_VERSION = "3.0.0"

DiscoveryStatus = Literal[
    "complete",
    "partial_profile_complete",
    "insufficient_candidates",
]
EvidenceSourceKind = Literal[
    "source_code",
    "test_code",
    "documentation",
    "public_api",
    "dependency_graph",
]
NoveltyStatus = Literal["novel", "existing_behavior", "uncertain_novelty"]
NoveltyClassificationDetail = Literal[
    "novel_extension",
    "partial_existing_capability",
    "existing_behavior",
    "uncertain_novelty",
]
UpstreamCheckStatus = Literal[
    "not_checked",
    "not_found_in_upstream",
    "found_in_upstream",
    "partial_search",
    "unavailable",
    "check_failed",
]
SnippetStatus = Literal[
    "unprovided",
    "matched_source",
    "repaired_from_source",
    "rejected_fabricated",
    "unverified",
]
CandidateProvenance = Literal[
    "llm_generated",
    "llm_regenerated",
    "manual_or_test_fixture",
]
DifficultyLevel = Literal["easy", "medium", "hard"]
SelectionStatus = Literal["pending", "selected", "not_selected", "rejected"]


@dataclass
class EvidenceReference:
    """Grounded citation linking a discovery claim to verified repository facts."""

    file_path: str
    start_line: int | None = None
    end_line: int | None = None
    definition_id: str | None = None
    logical_symbol_id: str | None = None
    qualified_name: str | None = None
    source_kind: EvidenceSourceKind = "source_code"
    snippet: str = ""
    canonical_snippet: str = ""
    snippet_status: SnippetStatus = "unverified"
    referenced_symbol_verified: bool = False
    rationale: str = ""
    verified: bool = False
    verification_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "definition_id": self.definition_id,
            "logical_symbol_id": self.logical_symbol_id,
            "qualified_name": self.qualified_name,
            "source_kind": self.source_kind,
            "snippet": self.snippet,
            "canonical_snippet": self.canonical_snippet,
            "snippet_status": self.snippet_status,
            "referenced_symbol_verified": self.referenced_symbol_verified,
            "rationale": self.rationale,
            "verified": self.verified,
            "verification_note": self.verification_note,
        }


@dataclass(frozen=True)
class ContextChunk:
    """Bounded, retrieval-ranked excerpt from the base-commit workspace."""

    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    source_kind: EvidenceSourceKind
    text: str
    bm25_score: float
    qualified_name: str | None = None
    definition_id: str | None = None
    logical_symbol_id: str | None = None
    truncated: bool = False

    @property
    def char_count(self) -> int:
        return len(self.text)

    def to_prompt_tag(self) -> str:
        attrs = [
            f'path="{self.file_path}"',
            f'lines="{self.start_line}-{self.end_line}"',
            f'kind="{self.source_kind}"',
        ]
        if self.definition_id:
            attrs.append(f'definition_id="{self.definition_id}"')
        if self.logical_symbol_id:
            attrs.append(f'logical_symbol_id="{self.logical_symbol_id}"')
        header = " ".join(attrs)
        return f"<untrusted_repo_excerpt {header}>\n{self.text}\n</untrusted_repo_excerpt>"

    def to_evidence(self, *, rationale: str = "") -> EvidenceReference:
        return EvidenceReference(
            file_path=self.file_path,
            start_line=self.start_line,
            end_line=self.end_line,
            definition_id=self.definition_id,
            logical_symbol_id=self.logical_symbol_id,
            qualified_name=self.qualified_name,
            source_kind=self.source_kind,
            snippet=self.text[:300],
            rationale=rationale,
            verified=True,
            verification_note="Extracted directly from base-commit workspace excerpt.",
        )


@dataclass
class ContextBundle:
    """Budgeted retrieval output delivered to discovery prompts."""

    query: str
    focus_areas: list[str]
    budget_chars: int
    total_chars: int
    chunks: list[ContextChunk] = field(default_factory=list)
    related_test_files: list[str] = field(default_factory=list)
    related_doc_paths: list[str] = field(default_factory=list)
    used_cache: bool = False

    def render_prompt_block(self) -> str:
        sections = [chunk.to_prompt_tag() for chunk in self.chunks]
        if self.related_test_files:
            sections.append(
                "<related_test_files>\n"
                + "\n".join(self.related_test_files)
                + "\n</related_test_files>"
            )
        if self.related_doc_paths:
            sections.append(
                "<related_doc_paths>\n"
                + "\n".join(self.related_doc_paths)
                + "\n</related_doc_paths>"
            )
        return "\n\n".join(sections)


@dataclass
class RepositoryCapability:
    """Structured capability grouping extracted from the Repository Intelligence Profile."""

    capability_id: str
    name: str
    area_id: str
    summary: str
    provenance: Literal["deterministic_extraction", "ai_inferred"]
    primary_modules: list[str] = field(default_factory=list)
    public_apis: list[str] = field(default_factory=list)
    symbol_definition_ids: list[str] = field(default_factory=list)
    logical_symbol_ids: list[str] = field(default_factory=list)
    related_test_files: list[str] = field(default_factory=list)
    related_doc_paths: list[str] = field(default_factory=list)
    extension_seams: list[str] = field(default_factory=list)
    evidence: list[EvidenceReference] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "name": self.name,
            "area_id": self.area_id,
            "summary": self.summary,
            "provenance": self.provenance,
            "primary_modules": list(self.primary_modules),
            "public_apis": list(self.public_apis),
            "symbol_definition_ids": list(self.symbol_definition_ids),
            "logical_symbol_ids": list(self.logical_symbol_ids),
            "related_test_files": list(self.related_test_files),
            "related_doc_paths": list(self.related_doc_paths),
            "extension_seams": list(self.extension_seams),
            "evidence": [ev.to_dict() for ev in self.evidence],
        }


@dataclass
class CapabilityInventory:
    """Repository capability map separating deterministic extraction from AI synthesis."""

    schema_version: str
    repository_name: str
    base_commit: str
    source_profile_schema_version: str
    source_analysis_status: str
    extraction_note: str
    capabilities: list[RepositoryCapability] = field(default_factory=list)
    llm_synthesis_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "repository_name": self.repository_name,
            "base_commit": self.base_commit,
            "source_profile_schema_version": self.source_profile_schema_version,
            "source_analysis_status": self.source_analysis_status,
            "llm_synthesis_used": self.llm_synthesis_used,
            "extraction_note": self.extraction_note,
            "capability_count": len(self.capabilities),
            "capabilities": [cap.to_dict() for cap in self.capabilities],
        }


@dataclass
class NoveltyAssessment:
    """Outcome of checking base-commit novelty separately from upstream repository novelty."""

    status: NoveltyStatus
    novelty_score: float
    rationale: str
    base_commit_status: NoveltyStatus = "uncertain_novelty"
    classification_detail: NoveltyClassificationDetail = "uncertain_novelty"
    confidence: float = 0.0
    targeted_queries_run: list[str] = field(default_factory=list)
    matching_symbols: list[str] = field(default_factory=list)
    matching_docs_or_changelog: list[str] = field(default_factory=list)
    evidence_against_existing: list[str] = field(default_factory=list)
    upstream_status: UpstreamCheckStatus = "not_checked"
    upstream_commit_sha: str | None = None
    upstream_retrieved_at: str | None = None
    upstream_evidence: list[str] = field(default_factory=list)
    upstream_notes: str = (
        "No pinned upstream snapshot or remote reference configured; "
        "novelty is verified against the configured base commit only."
    )
    llm_semantic_check_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "base_commit_status": self.base_commit_status,
            "classification_detail": self.classification_detail,
            "confidence": round(self.confidence, 2),
            "novelty_score": round(self.novelty_score, 2),
            "rationale": self.rationale,
            "targeted_queries_run": list(self.targeted_queries_run),
            "matching_symbols": list(self.matching_symbols),
            "matching_docs_or_changelog": list(self.matching_docs_or_changelog),
            "evidence_against_existing": list(self.evidence_against_existing),
            "upstream_status": self.upstream_status,
            "upstream_commit_sha": self.upstream_commit_sha,
            "upstream_retrieved_at": self.upstream_retrieved_at,
            "upstream_evidence": list(self.upstream_evidence),
            "upstream_notes": self.upstream_notes,
            "llm_semantic_check_used": self.llm_semantic_check_used,
        }


@dataclass
class FeasibilityAssessment:
    """Technical scope, compatibility, and category compliance assessment."""

    feasible: bool
    complexity: DifficultyLevel
    feasibility_score: float
    dependency_impact: str
    compatibility_notes: str
    rationale: str
    prohibited_category: str | None = None
    python_compatibility_ok: bool = True
    dependency_availability_ok: bool = True
    independent_base_impl_ok: bool = True
    semantic_review_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "complexity": self.complexity,
            "prohibited_category": self.prohibited_category,
            "feasibility_score": round(self.feasibility_score, 2),
            "dependency_impact": self.dependency_impact,
            "compatibility_notes": self.compatibility_notes,
            "python_compatibility_ok": self.python_compatibility_ok,
            "dependency_availability_ok": self.dependency_availability_ok,
            "independent_base_impl_ok": self.independent_base_impl_ok,
            "semantic_review_used": self.semantic_review_used,
            "rationale": self.rationale,
        }


@dataclass
class TestabilityAssessment:
    """Predicted testability check based on static repository and pytest constraints."""

    testable: bool
    testability_score: float
    oracle_pass_mechanism: str
    base_commit_failure_mechanism: str
    rationale: str
    deterministic_assertions: list[str] = field(default_factory=list)
    isolation_risks: list[str] = field(default_factory=list)
    contract_specificity_ok: bool = True
    semantic_review_used: bool = False
    prediction_disclaimer: str = (
        "Predicted testability derived from static code inspection and acceptance criteria; "
        "not executed test validation."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "testable": self.testable,
            "testability_score": round(self.testability_score, 2),
            "oracle_pass_mechanism": self.oracle_pass_mechanism,
            "base_commit_failure_mechanism": self.base_commit_failure_mechanism,
            "deterministic_assertions": list(self.deterministic_assertions),
            "isolation_risks": list(self.isolation_risks),
            "contract_specificity_ok": self.contract_specificity_ok,
            "semantic_review_used": self.semantic_review_used,
            "prediction_disclaimer": self.prediction_disclaimer,
            "rationale": self.rationale,
        }


@dataclass
class EvidenceValidationResult:
    """Result of cross-checking candidate citations against the base-commit profile and repo."""

    passed: bool
    valid_evidence_count: int
    invalid_reasons: list[str] = field(default_factory=list)
    repaired_fields: list[str] = field(default_factory=list)
    verified_file_paths: list[str] = field(default_factory=list)
    verified_definition_ids: list[str] = field(default_factory=list)
    validated_test_references: list[str] = field(default_factory=list)
    ambiguous_symbols: list[str] = field(default_factory=list)
    epistemic_note: str = (
        "Structural reference verification confirms cited files, line bounds, snippets, and symbols "
        "exist at base commit; it does not prove semantic correctness of proposed behavioral claims."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "valid_evidence_count": self.valid_evidence_count,
            "invalid_reasons": list(self.invalid_reasons),
            "repaired_fields": list(self.repaired_fields),
            "verified_file_paths": list(self.verified_file_paths),
            "verified_definition_ids": list(self.verified_definition_ids),
            "validated_test_references": list(self.validated_test_references),
            "ambiguous_symbols": list(self.ambiguous_symbols),
            "epistemic_note": self.epistemic_note,
        }


@dataclass
class DuplicateDecision:
    """Pairwise semantic and structural deduplication verdict."""

    is_duplicate: bool
    duplicate_of_candidate_id: str | None = None
    similarity_score: float = 0.0
    lexical_similarity: float = 0.0
    symbol_overlap: float = 0.0
    behavioral_similarity: float = 0.0
    llm_semantic_overlap: bool | None = None
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_duplicate": self.is_duplicate,
            "duplicate_of_candidate_id": self.duplicate_of_candidate_id,
            "similarity_score": round(self.similarity_score, 4),
            "lexical_similarity": round(self.lexical_similarity, 4),
            "symbol_overlap": round(self.symbol_overlap, 4),
            "behavioral_similarity": round(self.behavioral_similarity, 4),
            "llm_semantic_overlap": self.llm_semantic_overlap,
            "rationale": self.rationale,
        }


@dataclass
class ScoreBreakdown:
    """Heuristic weighted candidate ranking breakdown (not an objective benchmark metric)."""

    novelty: float
    feasibility: float
    testability: float
    practical_usefulness: float
    repository_relevance: float
    evaluation_difficulty: float
    weighted_total: float
    weights_used: dict[str, float]
    scoring_disclaimer: str = (
        "Heuristic weighted ranking combining deterministic gates and LLM-assisted assessments; "
        "scores compare discovery candidates rather than measuring objective code difficulty."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "novelty": round(self.novelty, 2),
            "feasibility": round(self.feasibility, 2),
            "testability": round(self.testability, 2),
            "practical_usefulness": round(self.practical_usefulness, 2),
            "repository_relevance": round(self.repository_relevance, 2),
            "evaluation_difficulty": round(self.evaluation_difficulty, 2),
            "weighted_total": round(self.weighted_total, 2),
            "weights_used": dict(self.weights_used),
            "scoring_disclaimer": self.scoring_disclaimer,
        }


@dataclass
class FeatureCandidate:
    """Complete feature specification candidate produced and verified during discovery."""

    candidate_id: str
    title: str
    category: str
    repository_area: str
    problem_statement: str
    proposed_behavior: str
    why_new_feature: str
    user_value: str
    affected_modules: list[str]
    affected_symbols: list[str]
    affected_definition_ids: list[str]
    affected_logical_symbol_ids: list[str]
    evidence_references: list[EvidenceReference]
    api_surface_impact: str
    backward_compatibility_notes: str
    acceptance_criteria: list[str]
    edge_cases: list[str]
    proposed_test_strategy: str
    regression_risk_areas: list[str]
    difficulty: DifficultyLevel = "medium"
    generation_round: int = 1
    provenance: CandidateProvenance = "llm_generated"
    llm_useful_score: float | None = None
    llm_relevance_score: float | None = None
    llm_difficulty_score: float | None = None
    schema_validation_errors: list[str] = field(default_factory=list)
    content_fingerprint: str = ""
    evaluation_history: list[str] = field(default_factory=list)
    novelty_assessment: NoveltyAssessment | None = None
    feasibility_assessment: FeasibilityAssessment | None = None
    testability_assessment: TestabilityAssessment | None = None
    evidence_validation: EvidenceValidationResult | None = None
    duplicate_decision: DuplicateDecision | None = None
    score_breakdown: ScoreBreakdown | None = None
    mandatory_gates_passed: bool = False
    gate_failures: list[str] = field(default_factory=list)
    selection_status: SelectionStatus = "pending"
    rejection_reasons: list[str] = field(default_factory=list)
    diversity_rationale: str | None = None

    @property
    def overall_score(self) -> float:
        return self.score_breakdown.weighted_total if self.score_breakdown else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "title": self.title,
            "category": self.category,
            "repository_area": self.repository_area,
            "problem_statement": self.problem_statement,
            "proposed_behavior": self.proposed_behavior,
            "why_new_feature": self.why_new_feature,
            "user_value": self.user_value,
            "affected_modules": list(self.affected_modules),
            "affected_symbols": list(self.affected_symbols),
            "affected_definition_ids": list(self.affected_definition_ids),
            "affected_logical_symbol_ids": list(self.affected_logical_symbol_ids),
            "evidence_references": [ev.to_dict() for ev in self.evidence_references],
            "api_surface_impact": self.api_surface_impact,
            "backward_compatibility_notes": self.backward_compatibility_notes,
            "acceptance_criteria": list(self.acceptance_criteria),
            "edge_cases": list(self.edge_cases),
            "proposed_test_strategy": self.proposed_test_strategy,
            "regression_risk_areas": list(self.regression_risk_areas),
            "difficulty": self.difficulty,
            "generation_round": self.generation_round,
            "provenance": self.provenance,
            "schema_validation_errors": list(self.schema_validation_errors),
            "evaluation_history": list(self.evaluation_history),
            "novelty_verdict": (
                self.novelty_assessment.status if self.novelty_assessment else "unchecked"
            ),
            "feasibility_verdict": (
                "feasible"
                if (self.feasibility_assessment and self.feasibility_assessment.feasible)
                else ("rejected" if self.feasibility_assessment else "unchecked")
            ),
            "testability_verdict": (
                "predicted_testable"
                if (self.testability_assessment and self.testability_assessment.testable)
                else ("untestable" if self.testability_assessment else "unchecked")
            ),
            "overall_score": round(self.overall_score, 2),
            "novelty_assessment": (
                self.novelty_assessment.to_dict() if self.novelty_assessment else None
            ),
            "feasibility_assessment": (
                self.feasibility_assessment.to_dict() if self.feasibility_assessment else None
            ),
            "testability_assessment": (
                self.testability_assessment.to_dict() if self.testability_assessment else None
            ),
            "evidence_validation": (
                self.evidence_validation.to_dict() if self.evidence_validation else None
            ),
            "duplicate_decision": (
                self.duplicate_decision.to_dict() if self.duplicate_decision else None
            ),
            "score_breakdown": self.score_breakdown.to_dict() if self.score_breakdown else None,
            "mandatory_gates_passed": self.mandatory_gates_passed,
            "gate_failures": list(self.gate_failures),
            "selection_status": self.selection_status,
            "rejection_reasons": list(self.rejection_reasons),
            "diversity_rationale": self.diversity_rationale,
        }


@dataclass
class UpstreamVerificationSummary:
    """Explicit summary of whether upstream novelty verification was configured and executed."""

    configured: bool
    mode: Literal["disabled", "local_snapshot", "remote_ref"]
    verification_status: Literal["disabled", "verified", "partial_search", "unavailable", "failed"] = "disabled"
    source_reference: str | None = None
    verified_against_ref: str | None = None
    resolved_commit_sha: str | None = None
    retrieved_at: str | None = None
    evidence: list[str] = field(default_factory=list)
    limitation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured": self.configured,
            "mode": self.mode,
            "verification_status": self.verification_status,
            "source_reference": self.source_reference,
            "verified_against_ref": self.verified_against_ref,
            "resolved_commit_sha": self.resolved_commit_sha,
            "retrieved_at": self.retrieved_at,
            "evidence": list(self.evidence),
            "limitation": self.limitation,
        }


@dataclass
class DiscoveryRunMetadata:
    """Volatile runtime telemetry isolated into `discovery_run.json`."""

    schema_version: str
    run_id: str
    status: DiscoveryStatus
    started_at: str
    finished_at: str
    duration_seconds: float
    provider: str
    model: str
    repository_name: str
    base_commit: str
    profile_path: str
    output_dir: str
    profile_analysis_status: str
    total_candidates_generated: int
    qualified_candidates_count: int
    rejected_candidates_count: int
    selected_candidates_count: int
    regeneration_rounds_used: int
    llm_budget: dict[str, Any]
    upstream_verification: UpstreamVerificationSummary
    provider_id: str | None = None
    protocol: str | None = None
    profile_name: str | None = None
    cost_policy: str | None = None
    fallback_used: bool = False
    fallback_profiles_configured: list[str] = field(default_factory=list)
    providers_invoked: list[dict[str, Any]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    emitted_files: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": round(self.duration_seconds, 3),
            "provider": self.provider,
            "provider_id": self.provider_id or self.provider,
            "protocol": self.protocol,
            "profile_name": self.profile_name,
            "cost_policy": self.cost_policy,
            "model": self.model,
            "fallback_used": self.fallback_used,
            "fallback_profiles_configured": list(self.fallback_profiles_configured),
            "providers_invoked": list(self.providers_invoked),
            "repository_name": self.repository_name,
            "base_commit": self.base_commit,
            "profile_path": self.profile_path,
            "output_dir": self.output_dir,
            "profile_analysis_status": self.profile_analysis_status,
            "total_candidates_generated": self.total_candidates_generated,
            "qualified_candidates_count": self.qualified_candidates_count,
            "rejected_candidates_count": self.rejected_candidates_count,
            "selected_candidates_count": self.selected_candidates_count,
            "regeneration_rounds_used": self.regeneration_rounds_used,
            "llm_budget": dict(self.llm_budget),
            "upstream_verification": self.upstream_verification.to_dict(),
            "limitations": list(self.limitations),
            "emitted_files": dict(self.emitted_files),
        }


@dataclass
class DiscoveryExecutionReport:
    """In-memory aggregate returned by `run_discovery_pipeline`."""

    status: DiscoveryStatus
    capability_inventory: CapabilityInventory
    all_candidates: list[FeatureCandidate]
    rejected_candidates: list[FeatureCandidate]
    selected_candidates: list[FeatureCandidate]
    run_metadata: DiscoveryRunMetadata
    emitted_files: dict[str, str]
    limitations: list[str] = field(default_factory=list)
