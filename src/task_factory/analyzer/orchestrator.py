"""Orchestrator coordinating verified workspace isolation and Phase 2 static analyzers."""

from __future__ import annotations

import logging
import platform
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from datetime import timezone
from pathlib import Path

from task_factory.analyzer.api_analyzer import analyze_public_api
from task_factory.analyzer.ast_analyzer import analyze_python_sources
from task_factory.analyzer.dependency_analyzer import build_dependency_graph
from task_factory.analyzer.documentation_analyzer import analyze_documentation
from task_factory.analyzer.metadata_analyzer import analyze_metadata
from task_factory.analyzer.models import AnalysisExecutionReport
from task_factory.analyzer.models import AnalysisIssue
from task_factory.analyzer.models import AnalysisRunMetadata
from task_factory.analyzer.profile_builder import build_repository_profile
from task_factory.analyzer.profile_builder import write_profile_artifacts
from task_factory.analyzer.scanner import scan_repository
from task_factory.analyzer.test_analyzer import analyze_tests
from task_factory.command_runner import CommandRunner
from task_factory.config import FactoryConfig
from task_factory.logging import get_logger
from task_factory.logging import log_event
from task_factory.repo_verifier import assert_repository_verified
from task_factory.workspace import create_isolated_workspace

logger = get_logger("analyzer")


def run_repository_analysis(
    config: FactoryConfig,
    *,
    output_dir: Path | None = None,
    allow_dirty: bool = False,
    runner: CommandRunner | None = None,
) -> AnalysisExecutionReport:
    """Verify the target repository and build its deterministic Repository Intelligence Profile."""
    start = time.perf_counter()
    cmd_runner = runner or CommandRunner()
    source_repo = config.repository.path.expanduser().resolve()

    log_event(
        logger,
        logging.INFO,
        "analysis_start",
        "Starting Phase 2 static repository analysis",
        repo_path=str(source_repo),
        expected_base_commit=config.repository.expected_base_commit,
    )

    repo_report = assert_repository_verified(
        config.repository,
        runner=cmd_runner,
        allow_dirty=allow_dirty,
    )
    repository_origin = _read_repository_origin(source_repo, cmd_runner)

    target_output_dir = (output_dir or (config.artifacts_dir / "analysis")).expanduser().resolve()
    use_ws = config.analyzer.use_isolated_workspace

    workspace_ctx = (
        create_isolated_workspace(
            source_repo,
            base_commit=config.repository.expected_base_commit,
            workspace_root=config.workspace.root_dir,
            strategy=config.workspace.isolation_strategy,
            cleanup_on_exit=config.workspace.cleanup_on_exit,
            prefix="analyze-ws",
            runner=cmd_runner,
        )
        if use_ws
        else nullcontext(None)
    )

    with workspace_ctx as ws:
        analysis_root = ws.repo_dir if ws is not None else source_repo
        scan_result = scan_repository(
            analysis_root,
            max_file_size_bytes=config.analyzer.max_file_size_bytes,
            exclude_globs=config.analyzer.exclude_globs,
            runner=cmd_runner,
        )

        metadata, meta_warnings = analyze_metadata(
            analysis_root,
            scan_result,
            base_commit=config.repository.expected_base_commit,
            repository_origin=repository_origin,
        )
        ast_result = analyze_python_sources(scan_result)
        dep_graph = build_dependency_graph(ast_result)
        tests, test_mappings, test_errors = analyze_tests(
            scan_result,
            ast_result,
            preserved_pytest_config=metadata.pytest_config,
        )
        documentation = analyze_documentation(
            scan_result,
            ast_result,
            analyzer_config=config.analyzer,
        )
        public_api = analyze_public_api(ast_result, documentation)

        all_warnings: list[AnalysisIssue] = [
            *scan_result.warnings,
            *meta_warnings,
            *ast_result.warnings,
        ]
        for warn_text in repo_report.warnings:
            all_warnings.append(
                AnalysisIssue(
                    severity="warning",
                    code="REPO_VERIFY_WARNING",
                    message=warn_text,
                )
            )
        all_errors: list[AnalysisIssue] = [
            *ast_result.errors,
            *test_errors,
        ]

        profile = build_repository_profile(
            repo_dir_name=source_repo.name,
            base_commit=config.repository.expected_base_commit,
            scan_result=scan_result,
            metadata=metadata,
            ast_result=ast_result,
            dependency_graph=dep_graph,
            public_api=public_api,
            tests=tests,
            test_mappings=test_mappings,
            documentation=documentation,
            warnings=tuple(all_warnings),
            errors=tuple(all_errors),
        )

        profile_path, summary_path = write_profile_artifacts(profile, target_output_dir)

    duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
    runtime = AnalysisRunMetadata(
        generated_at_utc=datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
        duration_ms=duration_ms,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        platform=platform.platform(),
        isolated_workspace_used=use_ws,
        profile_path=str(profile_path),
        summary_path=str(summary_path),
    )

    log_event(
        logger,
        logging.INFO,
        "analysis_complete",
        "Repository intelligence analysis finished",
        modules=profile.statistics.total_modules,
        symbols=profile.statistics.total_symbols,
        tests=profile.statistics.static_test_functions_count,
        duration_ms=duration_ms,
        profile_path=str(profile_path),
    )
    return AnalysisExecutionReport(profile=profile, runtime=runtime, ok=True)


def _read_repository_origin(source_repo: Path, runner: CommandRunner) -> str | None:
    res = runner.run_local(
        ["git", "-C", str(source_repo), "remote", "get-url", "origin"],
        timeout=15,
    )
    if res.succeeded and res.stdout.strip():
        return res.stdout.strip()
    return None
