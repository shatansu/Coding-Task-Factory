"""Phase 2 Repository Intelligence Analyzer package."""

from __future__ import annotations

from task_factory.analyzer.api_analyzer import analyze_public_api
from task_factory.analyzer.ast_analyzer import AstAnalysisResult
from task_factory.analyzer.ast_analyzer import analyze_python_sources
from task_factory.analyzer.dependency_analyzer import build_dependency_graph
from task_factory.analyzer.documentation_analyzer import analyze_documentation
from task_factory.analyzer.metadata_analyzer import analyze_metadata
from task_factory.analyzer.models import AnalysisExecutionReport
from task_factory.analyzer.models import AnalysisIssue
from task_factory.analyzer.models import AnalysisRunMetadata
from task_factory.analyzer.models import AnalysisStatistics
from task_factory.analyzer.models import AnalysisStatus
from task_factory.analyzer.models import DependencyGraph
from task_factory.analyzer.models import DocumentationInventory
from task_factory.analyzer.models import ModuleAnalysis
from task_factory.analyzer.models import PublicApiInventory
from task_factory.analyzer.models import RepositoryMetadata
from task_factory.analyzer.models import RepositoryProfile
from task_factory.analyzer.models import SCHEMA_VERSION
from task_factory.analyzer.models import SymbolInfo
from task_factory.analyzer.models import TestInventory
from task_factory.analyzer.models import TestToSourceMapping
from task_factory.analyzer.models import TrackedFileInfo
from task_factory.analyzer.orchestrator import run_repository_analysis
from task_factory.analyzer.orchestrator import validate_analysis_output_dir
from task_factory.analyzer.profile_builder import build_repository_profile
from task_factory.analyzer.profile_builder import render_repository_summary_markdown
from task_factory.analyzer.profile_builder import write_profile_artifacts
from task_factory.analyzer.scanner import RepositoryScanResult
from task_factory.analyzer.scanner import scan_repository
from task_factory.analyzer.test_analyzer import analyze_tests

__all__ = [
    "SCHEMA_VERSION",
    "AnalysisExecutionReport",
    "AnalysisIssue",
    "AnalysisRunMetadata",
    "AnalysisStatistics",
    "AnalysisStatus",
    "AstAnalysisResult",
    "DependencyGraph",
    "DocumentationInventory",
    "ModuleAnalysis",
    "PublicApiInventory",
    "RepositoryMetadata",
    "RepositoryProfile",
    "RepositoryScanResult",
    "SymbolInfo",
    "TestInventory",
    "TestToSourceMapping",
    "TrackedFileInfo",
    "analyze_documentation",
    "analyze_metadata",
    "analyze_public_api",
    "analyze_python_sources",
    "analyze_tests",
    "build_dependency_graph",
    "build_repository_profile",
    "render_repository_summary_markdown",
    "run_repository_analysis",
    "scan_repository",
    "validate_analysis_output_dir",
    "write_profile_artifacts",
]
