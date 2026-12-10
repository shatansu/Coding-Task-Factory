"""Command-line interface for Coding Task Factory (Phases 1-3)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from typing import TextIO

from task_factory import __version__
from task_factory.analyzer.models import AnalysisExecutionReport
from task_factory.analyzer.orchestrator import run_repository_analysis
from task_factory.command_runner import CommandRunner
from task_factory.config import FactoryConfig
from task_factory.config import load_config
from task_factory.discovery.models import DiscoveryExecutionReport
from task_factory.discovery.orchestrator import run_discovery_pipeline
from task_factory.env_checks import EnvironmentReport
from task_factory.env_checks import verify_environment
from task_factory.errors import TaskFactoryError
from task_factory.llm.factory import inspect_llm_configuration
from task_factory.llm_cli import handle_llm_command, register_llm_subparser
from task_factory.logging import configure_logging
from task_factory.repo_verifier import RepositoryVerificationReport
from task_factory.repo_verifier import verify_repository


def _make_common_parser(*, suppress_defaults: bool) -> argparse.ArgumentParser:
    default_none = argparse.SUPPRESS if suppress_defaults else None
    default_false = argparse.SUPPRESS if suppress_defaults else False

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--config",
        type=Path,
        default=default_none,
        help="Path to a TOML configuration file.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=default_none,
        help="Path to a .env file (defaults to ./.env if present).",
    )
    parser.add_argument(
        "--repo-path",
        type=Path,
        default=default_none,
        help="Override target repository path.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "wsl", "native"),
        default=default_none,
        help="Linux command execution backend for Docker and Harbor.",
    )
    parser.add_argument(
        "--wsl-distro",
        default=default_none,
        help="WSL distribution name when using the WSL backend.",
    )
    parser.add_argument(
        "--harbor-bin",
        default=default_none,
        help="Harbor executable name or path inside the Linux/WSL environment.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=default_none,
        help="Logging verbosity level.",
    )
    parser.add_argument(
        "--log-format",
        choices=("console", "json"),
        default=default_none,
        help="Structured logging output format.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        default=default_false,
        help="Emit command output as machine-readable JSON.",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse CLI parser."""
    root_common = _make_common_parser(suppress_defaults=False)
    sub_common = _make_common_parser(suppress_defaults=True)

    parser = argparse.ArgumentParser(
        prog="task-factory",
        description="Automated Coding Task Factory CLI (Phases 1-2).",
        parents=[root_common],
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # `config` subcommand group
    config_parser = subparsers.add_parser(
        "config",
        help="Inspect or validate configuration.",
        parents=[sub_common],
    )
    config_sub = config_parser.add_subparsers(dest="config_command", required=True)
    config_sub.add_parser(
        "show",
        help="Print resolved configuration (with sensitive values redacted).",
        parents=[sub_common],
    )
    config_sub.add_parser(
        "validate",
        help="Validate configuration models, paths, and settings.",
        parents=[sub_common],
    )

    # `verify-repo`
    repo_parser = subparsers.add_parser(
        "verify-repo",
        help="Verify target repository path, base commit, cleanliness, and pytest config.",
        parents=[sub_common],
    )
    repo_parser.add_argument(
        "--expected-commit",
        default=None,
        help="Override expected 40-char base commit SHA.",
    )
    repo_parser.add_argument(
        "--expected-version",
        default=None,
        help="Override expected package version (pass empty string to skip).",
    )
    repo_parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Treat uncommitted changes in target repository as warnings instead of errors.",
    )

    # `verify-env`
    subparsers.add_parser(
        "verify-env",
        help="Verify Python, Git, WSL, Docker, Harbor 0.25.x, and required Linux tools.",
        parents=[sub_common],
    )

    # `doctor`
    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Run configuration, repository, and environment verification together.",
        parents=[sub_common],
    )
    doctor_parser.add_argument(
        "--expected-commit",
        default=None,
        help="Override expected 40-char base commit SHA.",
    )
    doctor_parser.add_argument(
        "--expected-version",
        default=None,
        help="Override expected package version (pass empty string to skip).",
    )
    doctor_parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Treat uncommitted changes in target repository as warnings instead of errors.",
    )

    # `analyze`
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Run static repository intelligence analysis and generate profile artifacts.",
        parents=[sub_common],
    )
    analyze_parser.add_argument(
        "--expected-commit",
        default=None,
        help="Override expected 40-char base commit SHA.",
    )
    analyze_parser.add_argument(
        "--expected-version",
        default=None,
        help="Override expected package version (pass empty string to skip).",
    )
    analyze_parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow dirty original working tree while still analyzing clean base commit clone.",
    )
    analyze_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for repository_profile.json and repository_summary.md.",
    )
    analyze_parser.add_argument(
        "--max-file-size-bytes",
        type=int,
        default=None,
        help="Override maximum tracked file size (bytes) read during static scanning.",
    )

    # `discover`
    discover_parser = subparsers.add_parser(
        "discover",
        help="Run AI-powered feature discovery against a verified Repository Intelligence Profile.",
        parents=[sub_common],
    )
    discover_parser.add_argument(
        "--expected-commit",
        default=None,
        help="Override expected 40-char base commit SHA.",
    )
    discover_parser.add_argument(
        "--expected-version",
        default=None,
        help="Override expected package version (pass empty string to skip).",
    )
    discover_parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow dirty working tree on target repo while analyzing clean base-commit clone.",
    )
    discover_parser.add_argument(
        "--profile-path",
        type=Path,
        default=None,
        help="Path to Phase 2 repository_profile.json.",
    )
    discover_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for discovery JSON and Markdown artifacts.",
    )
    discover_parser.add_argument(
        "--llm-profile",
        dest="llm_profile",
        default=None,
        help="Named LLM profile from config/llm_profiles.toml (defaults to active profile).",
    )
    discover_parser.add_argument(
        "--provider",
        default=None,
        help="LLM provider ID (e.g., openrouter, huggingface, groq, ollama, gemini, openai, custom).",
    )
    discover_parser.add_argument(
        "--protocol",
        choices=("openai_compatible", "gemini"),
        default=None,
        help="Override LLM API protocol (`openai_compatible` or `gemini`).",
    )
    discover_parser.add_argument(
        "--model",
        default=None,
        help="Override LLM model identifier.",
    )
    discover_parser.add_argument(
        "--base-url",
        default=None,
        help="Custom OpenAI-compatible or Gemini API base URL.",
    )
    discover_parser.add_argument(
        "--cost-policy",
        choices=("free-only", "local", "paid-allowed", "unknown"),
        default=None,
        help="Enforced cost policy (`free-only`, `local`, `paid-allowed`, `unknown`).",
    )
    discover_parser.add_argument(
        "--allow-paid-consent",
        action="store_true",
        help="Explicit consent to run paid or unknown-price models under a free-only policy.",
    )
    discover_parser.add_argument(
        "--enable-fallback",
        action="store_true",
        help="Enable configured fallback profile chain for this discovery run.",
    )
    discover_parser.add_argument(
        "--structured-output-mode",
        choices=("auto", "native_json", "prompt_json", "text"),
        default=None,
        help="Override JSON structured output handling mode.",
    )
    discover_parser.add_argument(
        "--candidate-count",
        type=int,
        default=None,
        help="Target initial candidate pool size (default 20).",
    )
    discover_parser.add_argument(
        "--selected-count",
        type=int,
        default=None,
        help="Number of top diverse feature opportunities to select (default 5).",
    )
    discover_parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Minimum weighted score (0-100) required to pass mandatory selection gates.",
    )
    discover_parser.add_argument(
        "--min-novelty-confidence",
        type=float,
        default=None,
        help="Minimum confidence (0-100) required for semantic novelty approval.",
    )
    discover_parser.add_argument(
        "--max-requests",
        type=int,
        default=None,
        help="Maximum bounded LLM transport attempts for the discovery run.",
    )
    discover_parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum cumulative LLM token budget for the discovery run.",
    )
    discover_parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Maximum output tokens reserved/configured per LLM request.",
    )
    discover_parser.add_argument(
        "--context-budget",
        type=int,
        default=None,
        help="Maximum retrieved repository characters per LLM prompt.",
    )
    discover_parser.add_argument(
        "--max-regeneration-rounds",
        type=int,
        default=None,
        help="Maximum targeted regeneration rounds if fewer than selected-count candidates pass gates.",
    )
    discover_parser.add_argument(
        "--allow-partial-profile",
        action="store_true",
        help="Allow running discovery on a Phase 2 profile with analysis_status='partial'.",
    )
    discover_parser.add_argument(
        "--no-llm-semantic-checks",
        action="store_true",
        help="Skip optional LLM novelty/duplicate semantic arbitration passes.",
    )
    discover_parser.add_argument(
        "--upstream-snapshot",
        type=Path,
        default=None,
        help="Optional pinned local upstream directory or changelog snapshot to check novelty against.",
    )
    discover_parser.add_argument(
        "--upstream-remote-url",
        default=None,
        help="Optional explicit upstream git remote URL for novelty checking.",
    )
    discover_parser.add_argument(
        "--upstream-ref",
        default=None,
        help="Optional explicit upstream git ref/tag paired with --upstream-remote-url.",
    )

    # `llm` subcommand group
    register_llm_subparser(subparsers, sub_common=sub_common)

    return parser


def _build_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    repo_ov: dict[str, Any] = {}
    env_ov: dict[str, Any] = {}
    log_ov: dict[str, Any] = {}

    if args.repo_path is not None:
        repo_ov["path"] = args.repo_path
    if getattr(args, "expected_commit", None) is not None:
        repo_ov["expected_base_commit"] = args.expected_commit
    if getattr(args, "expected_version", None) is not None:
        raw_ver = args.expected_version
        repo_ov["expected_version"] = raw_ver if raw_ver.strip() else None

    if args.backend is not None:
        env_ov["execution_backend"] = args.backend
    if args.wsl_distro is not None:
        env_ov["wsl_distro"] = args.wsl_distro
    if args.harbor_bin is not None:
        env_ov["harbor_executable"] = args.harbor_bin

    if args.log_level is not None:
        log_ov["level"] = args.log_level
    if args.log_format is not None:
        log_ov["format"] = args.log_format

    analyzer_ov: dict[str, Any] = {}
    if getattr(args, "max_file_size_bytes", None) is not None:
        analyzer_ov["max_file_size_bytes"] = args.max_file_size_bytes

    llm_ov: dict[str, Any] = {}
    if getattr(args, "llm_profile", None) is not None:
        llm_ov["profile_name"] = args.llm_profile
    if getattr(args, "profiles_path", None) is not None:
        llm_ov["profiles_path"] = args.profiles_path
    if getattr(args, "state_path", None) is not None:
        llm_ov["state_path"] = args.state_path
    if getattr(args, "command", None) != "llm":
        if getattr(args, "provider", None) is not None:
            llm_ov["provider"] = args.provider
        if getattr(args, "protocol", None) is not None:
            llm_ov["protocol"] = args.protocol
        if getattr(args, "model", None) is not None:
            llm_ov["model"] = args.model
        if getattr(args, "base_url", None) is not None:
            llm_ov["api_base_url"] = args.base_url
        if getattr(args, "cost_policy", None) is not None:
            llm_ov["cost_policy"] = args.cost_policy
        if getattr(args, "allow_paid_consent", False):
            llm_ov["allow_paid_consent"] = True
        if getattr(args, "enable_fallback", False):
            llm_ov["fallback_enabled"] = True
        if getattr(args, "structured_output_mode", None) is not None:
            llm_ov["structured_output_mode"] = args.structured_output_mode
    if getattr(args, "max_requests", None) is not None and getattr(args, "command", None) != "llm":
        llm_ov["max_requests"] = args.max_requests
    if getattr(args, "max_tokens", None) is not None and getattr(args, "command", None) != "llm":
        llm_ov["max_total_tokens"] = args.max_tokens
    if getattr(args, "max_output_tokens", None) is not None and getattr(args, "command", None) != "llm":
        llm_ov["max_output_tokens"] = args.max_output_tokens

    discovery_ov: dict[str, Any] = {}
    if getattr(args, "profile_path", None) is not None:
        discovery_ov["profile_path"] = args.profile_path
    if getattr(args, "candidate_count", None) is not None:
        discovery_ov["candidate_pool_size"] = args.candidate_count
    if getattr(args, "selected_count", None) is not None:
        discovery_ov["selected_count"] = args.selected_count
    if getattr(args, "min_score", None) is not None:
        discovery_ov["min_quality_score"] = args.min_score
    if getattr(args, "min_novelty_confidence", None) is not None:
        discovery_ov["min_novelty_confidence"] = args.min_novelty_confidence
    if getattr(args, "context_budget", None) is not None:
        discovery_ov["context_char_budget"] = args.context_budget
    if getattr(args, "max_regeneration_rounds", None) is not None:
        discovery_ov["max_regeneration_rounds"] = args.max_regeneration_rounds
    if getattr(args, "allow_partial_profile", False):
        discovery_ov["allow_partial_profile"] = True
    if getattr(args, "no_llm_semantic_checks", False):
        discovery_ov["enable_llm_semantic_checks"] = False
    if getattr(args, "upstream_snapshot", None) is not None:
        discovery_ov["upstream_snapshot_path"] = args.upstream_snapshot
    if getattr(args, "upstream_remote_url", None) is not None:
        discovery_ov["upstream_remote_url"] = args.upstream_remote_url
    if getattr(args, "upstream_ref", None) is not None:
        discovery_ov["upstream_ref"] = args.upstream_ref

    if repo_ov:
        overrides["repository"] = repo_ov
    if env_ov:
        overrides["environment"] = env_ov
    if log_ov:
        overrides["logging"] = log_ov
    if analyzer_ov:
        overrides["analyzer"] = analyzer_ov
    if llm_ov:
        overrides["llm"] = llm_ov
    if discovery_ov:
        overrides["discovery"] = discovery_ov
    return overrides


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    runner: CommandRunner | None = None,
    input_fn: Callable[[str], str] | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
) -> int:
    """Execute the `task-factory` CLI and return a POSIX exit code."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_parser()

    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    json_mode = bool(getattr(args, "json_output", False))

    try:
        overrides = _build_overrides(args)
        config = load_config(
            config_path=args.config,
            env_file=args.env_file,
            overrides=overrides,
        )
        configure_logging(
            level=config.logging.level,
            log_format=config.logging.format,
            log_file=config.logging.file,
            stream=err,
        )

        if args.command == "config":
            return _handle_config(args.config_command, config, json_mode=json_mode, out=out)

        if args.command == "verify-repo":
            if getattr(args, "allow_dirty", False):
                config = replace(
                    config,
                    repository=replace(config.repository, require_clean_worktree=False),
                )
            repo_report = verify_repository(
                config.repository,
                runner=runner,
                allow_dirty=bool(getattr(args, "allow_dirty", False)),
            )
            _emit_repo_report(repo_report, json_mode=json_mode, out=out)
            return 0 if repo_report.ok else 3

        if args.command == "verify-env":
            env_report = verify_environment(config, runner=runner)
            _emit_env_report(env_report, json_mode=json_mode, out=out)
            return 0 if env_report.ok else 4

        if args.command == "doctor":
            allow_dirty = bool(getattr(args, "allow_dirty", False))
            repo_report = verify_repository(
                config.repository,
                runner=runner,
                allow_dirty=allow_dirty,
            )
            env_report = verify_environment(config, runner=runner)
            llm_info = inspect_llm_configuration(
                config.llm,
                env_file=args.env_file or config.env_file,
            )
            overall_ok = repo_report.ok and env_report.ok
            if json_mode:
                payload = {
                    "ok": overall_ok,
                    "config_valid": True,
                    "config_source": config.config_source,
                    "repository": repo_report.to_dict(),
                    "environment": env_report.to_dict(),
                    "llm": llm_info,
                }
                print(json.dumps(payload, indent=2, ensure_ascii=False), file=out)
            else:
                print("=== Coding Task Factory Doctor ===", file=out)
                print(f"Config: VALID ({config.config_source})", file=out)
                print("", file=out)
                _print_repo_text(repo_report, out=out)
                print("", file=out)
                _print_env_text(env_report, out=out)
                print("", file=out)
                cred_note = (
                    "not required (auth_mode=none)"
                    if llm_info["auth_mode"] == "none"
                    else (
                        f"configured via {llm_info['credential_source_env_var']}"
                        if llm_info["credential_configured"]
                        else f"not set (checked {', '.join(llm_info['credential_env_candidates']) or 'none'})"
                    )
                )
                prof_note = f"profile={llm_info['profile_name']}, " if llm_info.get("profile_name") else ""
                print(
                    f"LLM Config:     {prof_note}provider={llm_info['provider']}, "
                    f"protocol={llm_info['protocol']}, model={llm_info['model']}, "
                    f"policy={llm_info['cost_policy']}, credentials={cred_note}",
                    file=out,
                )
                status_text = "READY" if overall_ok else "NOT READY"
                print(f"Overall Status: {status_text}", file=out)
            return 0 if overall_ok else 1

        if args.command == "analyze":
            allow_dirty = bool(getattr(args, "allow_dirty", False))
            analysis_report = run_repository_analysis(
                config,
                output_dir=getattr(args, "output_dir", None),
                allow_dirty=allow_dirty,
                runner=runner,
            )
            _emit_analysis_report(analysis_report, json_mode=json_mode, out=out)
            return 0 if analysis_report.ok else 7

        if args.command == "discover":
            allow_dirty = bool(getattr(args, "allow_dirty", False))
            discovery_report = run_discovery_pipeline(
                config,
                profile_path_override=getattr(args, "profile_path", None),
                output_dir_override=getattr(args, "output_dir", None),
                allow_dirty=allow_dirty,
                env_file=args.env_file or config.env_file,
                runner=runner,
            )
            _emit_discovery_report(discovery_report, json_mode=json_mode, out=out)
            return 0 if discovery_report.status != "insufficient_candidates" else 10

        if args.command == "llm":
            return handle_llm_command(
                args,
                config,
                json_mode=json_mode,
                out=out,
                err=err,
                input_fn=input_fn,
                urlopen_fn=urlopen_fn,
            )

        parser.error(f"Unknown command: {args.command}")
        return 2

    except TaskFactoryError as exc:
        if json_mode:
            print(json.dumps({"ok": False, "error": exc.to_dict()}, indent=2), file=out)
        else:
            print(f"ERROR: {exc}", file=err)
        return exc.exit_code


def _handle_config(
    subcommand: str,
    config: FactoryConfig,
    *,
    json_mode: bool,
    out: TextIO,
) -> int:
    if subcommand == "validate":
        if json_mode:
            payload = {
                "ok": True,
                "config_source": config.config_source,
                "repository_path": str(config.repository.path),
                "expected_base_commit": config.repository.expected_base_commit,
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False), file=out)
        else:
            print(
                f"Configuration is valid (source: {config.config_source}).",
                file=out,
            )
        return 0

    if subcommand == "show":
        cfg_dict = config.to_dict(redact_secrets=True)
        if json_mode:
            print(json.dumps(cfg_dict, indent=2, ensure_ascii=False), file=out)
        else:
            print("=== Resolved Configuration ===", file=out)
            print(json.dumps(cfg_dict, indent=2, ensure_ascii=False), file=out)
        return 0

    return 2


def _emit_repo_report(
    report: RepositoryVerificationReport,
    *,
    json_mode: bool,
    out: TextIO,
) -> None:
    if json_mode:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), file=out)
        return
    _print_repo_text(report, out=out)


def _print_repo_text(report: RepositoryVerificationReport, *, out: TextIO) -> None:
    print("=== Repository Verification ===", file=out)
    print(f"Path:           {report.repo_path}", file=out)
    print(f"Git repo:       {'yes' if report.is_git_repo else 'no'}", file=out)
    print(f"HEAD commit:    {report.head_commit or 'N/A'}", file=out)
    print(f"Expected SHA:   {report.expected_base_commit or 'N/A'}", file=out)
    print(f"Commit match:   {'yes' if report.commit_matches else 'no'}", file=out)
    print(f"Tag / Branch:   {report.head_tag or '-'} / {report.branch or '-'}", file=out)
    print(f"Clean tree:     {'yes' if report.is_clean else 'no'}", file=out)
    print(
        f"Package:        {report.package_name or 'N/A'} "
        f"{report.package_version or ''} (expected {report.expected_version or 'any'})",
        file=out,
    )
    if report.pytest_config is not None:
        addopts = " ".join(report.pytest_config.addopts) or "<none>"
        print(
            f"Pytest config:  testpaths={list(report.pytest_config.testpaths)}, "
            f"addopts={addopts!r}, "
            f"deselects_stress={report.pytest_config.deselects_stress_by_default}",
            file=out,
        )
    else:
        print("Pytest config:  <not found in pyproject.toml>", file=out)

    for warn in report.warnings:
        print(f"WARNING: {warn}", file=out)
    for err_msg in report.errors:
        print(f"ERROR:   {err_msg}", file=out)
    print(f"Repo Status:    {'PASS' if report.ok else 'FAIL'}", file=out)


def _emit_env_report(
    report: EnvironmentReport,
    *,
    json_mode: bool,
    out: TextIO,
) -> None:
    if json_mode:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), file=out)
        return
    _print_env_text(report, out=out)


def _print_env_text(report: EnvironmentReport, *, out: TextIO) -> None:
    print("=== Environment Verification ===", file=out)
    distro_note = f" (distro={report.wsl_distro})" if report.wsl_distro else ""
    print(f"Backend:        {report.backend}{distro_note}", file=out)
    for check in report.checks:
        tag = check.status.upper()
        ver = f" v{check.version}" if check.version else ""
        print(f"[{tag:<4}] {check.name:<18}{ver} - {check.message}", file=out)
    print(f"Env Status:     {'PASS' if report.ok else 'FAIL'}", file=out)


def _emit_analysis_report(
    report: AnalysisExecutionReport,
    *,
    json_mode: bool,
    out: TextIO,
) -> None:
    profile = report.profile
    stats = profile.statistics
    if json_mode:
        payload = {
            "ok": report.ok,
            "status": report.status,
            "repository_id": profile.repository_id,
            "repository_name": profile.repository_name,
            "base_commit": profile.base_commit,
            "profile_path": report.runtime.profile_path,
            "summary_path": report.runtime.summary_path,
            "statistics": stats.to_dict(),
            "warnings_count": len(profile.warnings),
            "errors_count": len(profile.errors),
            "runtime_metadata": report.runtime.to_dict(),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False), file=out)
        return

    print("=== Repository Intelligence Analysis ===", file=out)
    print(f"Repository ID:  {profile.repository_id}", file=out)
    print(f"Base Commit:    {profile.base_commit}", file=out)
    print(f"Layout:         {profile.metadata.project_layout}", file=out)
    print(f"Tracked Files:  {stats.total_tracked_files} (binary={stats.binary_files})", file=out)
    print(
        f"Source Code:    {stats.total_modules} modules, "
        f"{stats.total_source_lines} lines, {stats.total_symbols} definitions "
        f"({stats.unique_logical_symbols_count} logical symbols)",
        file=out,
    )
    print(
        f"Dependencies:   {stats.internal_dependency_edges} internal edges, "
        f"{stats.external_packages_count} external pkgs, "
        f"{stats.circular_dependency_groups} cycles, "
        f"{stats.unresolved_imports_count} unresolved",
        file=out,
    )
    print(
        f"Public API:     {stats.explicit_public_api_count} explicit, "
        f"{stats.inferred_public_api_count} inferred",
        file=out,
    )
    print(
        f"Tests:          {stats.test_files_count} files, "
        f"{stats.static_test_functions_count} static test defs, "
        f"{stats.fixtures_count} fixtures, {stats.test_mappings_count} mappings",
        file=out,
    )
    print(
        f"Docs:           {stats.documentation_files_count} documents, "
        f"{profile.documentation.total_code_examples} code examples",
        file=out,
    )
    print(f"Profile JSON:   {report.runtime.profile_path}", file=out)
    print(f"Summary MD:     {report.runtime.summary_path}", file=out)
    print(f"Analysis Status:{' ' + report.status.upper()}", file=out)


def _emit_discovery_report(
    report: DiscoveryExecutionReport,
    *,
    json_mode: bool,
    out: TextIO,
) -> None:
    meta = report.run_metadata
    if json_mode:
        payload = {
            "ok": report.status != "insufficient_candidates",
            "status": report.status,
            "run_metadata": meta.to_dict(),
            "selected_features": [
                {
                    "candidate_id": c.candidate_id,
                    "title": c.title,
                    "repository_area": c.repository_area,
                    "category": c.category,
                    "difficulty": c.difficulty,
                    "overall_score": round(c.overall_score, 2),
                }
                for c in report.selected_candidates
            ],
            "emitted_files": report.emitted_files,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False), file=out)
        return

    print("=== AI Feature Discovery ===", file=out)
    print(f"Repository:     {meta.repository_name}", file=out)
    print(f"Base Commit:    {meta.base_commit}", file=out)
    print(
        f"LLM Provider:   {meta.provider_id or meta.provider} ({meta.model}) "
        f"[profile={meta.profile_name or 'direct'}, protocol={meta.protocol or 'unknown'}, "
        f"policy={meta.cost_policy or 'unknown'}, fallback_used={meta.fallback_used}]",
        file=out,
    )
    print(
        f"Candidates:     {meta.total_candidates_generated} generated, "
        f"{meta.qualified_candidates_count} qualified, "
        f"{meta.rejected_candidates_count} rejected, "
        f"{meta.selected_candidates_count} selected",
        file=out,
    )
    print(f"Regenerations:  {meta.regeneration_rounds_used}", file=out)
    print(
        f"LLM Budget:     {meta.llm_budget.get('transport_attempts_made', 0)}/"
        f"{meta.llm_budget.get('max_requests', 0)} transport attempts "
        f"(logical={meta.llm_budget.get('logical_requests_made', 0)}, "
        f"retries={meta.llm_budget.get('retries_attempted', 0)}), "
        f"{meta.llm_budget.get('total_tokens', 0)}/"
        f"{meta.llm_budget.get('max_total_tokens', 0)} tokens "
        f"(measured={meta.llm_budget.get('measured_tokens', {}).get('total_tokens', 0)}, "
        f"estimated={meta.llm_budget.get('estimated_tokens', {}).get('total_tokens', 0)})",
        file=out,
    )
    for idx, cand in enumerate(report.selected_candidates, start=1):
        print(
            f"  {idx}. [{cand.candidate_id}] {cand.title} "
            f"(area={cand.repository_area}, cat={cand.category}, score={cand.overall_score:.1f})",
            file=out,
        )
    for lim in report.limitations:
        print(f"LIMITATION:     {lim}", file=out)
    print(f"Report MD:      {report.emitted_files.get('discovery_report', '')}", file=out)
    print(f"Selected JSON:  {report.emitted_files.get('selected_features', '')}", file=out)
    print(f"Status:         {report.status.upper()}", file=out)
