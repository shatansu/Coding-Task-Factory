"""Coding Task Factory — Foundation and Repository Intelligence Analyzer."""

from __future__ import annotations

from task_factory.analyzer.models import AnalysisExecutionReport
from task_factory.analyzer.models import RepositoryProfile
from task_factory.analyzer.orchestrator import run_repository_analysis
from task_factory.command_runner import CommandResult
from task_factory.command_runner import CommandRunner
from task_factory.command_runner import windows_path_to_wsl
from task_factory.config import AnalyzerConfig
from task_factory.config import FactoryConfig
from task_factory.config import LoggingConfig
from task_factory.config import RepositoryConfig
from task_factory.config import RuntimeEnvironmentConfig
from task_factory.config import WorkspaceConfig
from task_factory.config import load_config
from task_factory.env_checks import EnvironmentCheckResult
from task_factory.env_checks import EnvironmentReport
from task_factory.env_checks import assert_environment_verified
from task_factory.env_checks import verify_environment
from task_factory.errors import AnalysisError
from task_factory.errors import CommandExecutionError
from task_factory.errors import ConfigurationError
from task_factory.errors import EnvironmentVerificationError
from task_factory.errors import RepositoryVerificationError
from task_factory.errors import TaskFactoryError
from task_factory.errors import WorkspaceError
from task_factory.logging import configure_logging
from task_factory.logging import get_logger
from task_factory.repo_verifier import PytestConfigSnapshot
from task_factory.repo_verifier import RepositoryVerificationReport
from task_factory.repo_verifier import assert_repository_verified
from task_factory.repo_verifier import verify_repository
from task_factory.workspace import TemporaryRepoWorkspace
from task_factory.workspace import create_isolated_workspace
from task_factory.workspace import validate_workspace_root

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AnalysisError",
    "AnalysisExecutionReport",
    "AnalyzerConfig",
    "RepositoryProfile",
    "CommandExecutionError",
    "CommandResult",
    "CommandRunner",
    "ConfigurationError",
    "EnvironmentCheckResult",
    "EnvironmentReport",
    "EnvironmentVerificationError",
    "FactoryConfig",
    "LoggingConfig",
    "PytestConfigSnapshot",
    "RepositoryConfig",
    "RepositoryVerificationError",
    "RepositoryVerificationReport",
    "RuntimeEnvironmentConfig",
    "TaskFactoryError",
    "TemporaryRepoWorkspace",
    "WorkspaceConfig",
    "WorkspaceError",
    "assert_environment_verified",
    "assert_repository_verified",
    "configure_logging",
    "create_isolated_workspace",
    "get_logger",
    "load_config",
    "run_repository_analysis",
    "validate_workspace_root",
    "verify_environment",
    "verify_repository",
    "windows_path_to_wsl",
]
