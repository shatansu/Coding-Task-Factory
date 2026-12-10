"""Phase 3 AI-powered Feature Discovery Engine."""

from task_factory.discovery.capability_analyzer import (
    enrich_capabilities_with_llm,
    extract_deterministic_capabilities,
)
from task_factory.discovery.candidate_generator import (
    compute_candidate_fingerprint,
    generate_candidate_batch,
    generate_initial_candidates,
    parse_generated_candidates,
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
    CapabilityInventory,
    ContextBundle,
    ContextChunk,
    DiscoveryExecutionReport,
    DiscoveryRunMetadata,
    DiscoveryStatus,
    DuplicateDecision,
    EvidenceReference,
    EvidenceValidationResult,
    FeasibilityAssessment,
    FeatureCandidate,
    NoveltyAssessment,
    RepositoryCapability,
    ScoreBreakdown,
    TestabilityAssessment,
    UpstreamVerificationSummary,
)
from task_factory.discovery.novelty_checker import assess_candidates_novelty, build_upstream_summary
from task_factory.discovery.orchestrator import run_discovery_pipeline
from task_factory.discovery.profile_loader import LoadedRepositoryProfile, load_repository_profile
from task_factory.discovery.reporting import render_discovery_markdown, write_discovery_artifacts
from task_factory.discovery.scorer import score_and_gate_candidates
from task_factory.discovery.selector import select_diverse_features
from task_factory.discovery.testability_checker import assess_candidate_testability

__all__ = [
    "DISCOVERY_SCHEMA_VERSION",
    "CapabilityInventory",
    "ContextBundle",
    "ContextChunk",
    "DiscoveryExecutionReport",
    "DiscoveryRunMetadata",
    "DiscoveryStatus",
    "DuplicateDecision",
    "EvidenceReference",
    "EvidenceValidationResult",
    "FeasibilityAssessment",
    "FeatureCandidate",
    "LoadedRepositoryProfile",
    "NoveltyAssessment",
    "RepositoryCapability",
    "ScoreBreakdown",
    "TestabilityAssessment",
    "UpstreamVerificationSummary",
    "WorkspaceContextRetriever",
    "apply_semantic_feasibility_and_testability_review",
    "assess_candidate_feasibility",
    "assess_candidate_testability",
    "assess_candidates_novelty",
    "build_upstream_summary",
    "compute_candidate_fingerprint",
    "detect_duplicates",
    "enrich_capabilities_with_llm",
    "extract_deterministic_capabilities",
    "generate_candidate_batch",
    "generate_initial_candidates",
    "load_repository_profile",
    "parse_generated_candidates",
    "render_discovery_markdown",
    "run_discovery_pipeline",
    "score_and_gate_candidates",
    "select_diverse_features",
    "validate_and_repair_candidate_evidence",
    "validate_candidate_schema_and_area",
    "write_discovery_artifacts",
]
