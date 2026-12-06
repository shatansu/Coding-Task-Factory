# Coding Task Factory

Automated pipeline for analyzing existing Python repositories, discovering realistic feature-development opportunities, packaging coding tasks to **Harbor v0.25.x** specifications, and validating each task via **NOP** (`reward = 0.0`) and **Oracle** (`reward = 1.0`) execution.

> **Current Scope — Phases 1 & 2 Implemented**
> - **Phase 1 (Foundation & Verification)**: Typed configuration, read-only baseline repository verification, host/WSL/Docker/Harbor environment checks, isolated `--no-hardlinks` Git clone workspaces, structured logging/errors, and the verification CLI.
> - **Phase 2 (Repository Intelligence Analyzer)**: Deterministic static analysis transforming a verified Python repository into `artifacts/analysis/repository_profile.json` and `artifacts/analysis/repository_summary.md`.
> - **Phases 3+ (Planned)**: Feature discovery, task/test/reference-solution generation, Harbor packaging, NOP/Oracle validation, automated repair, mutation testing, reporting, and dashboards are **not implemented yet**.

---

## Project Structure

```text
coding-task-factory/
├── pyproject.toml                  # PEP 621 project config, pytest, ruff, mypy settings
├── .env.example                    # Documented environment variable template
├── .gitignore
├── README.md
├── ARCHITECTURE.md
├── src/
│   └── task_factory/
│       ├── __init__.py             # Public Phase 1 & Phase 2 exports
│       ├── __main__.py             # `python -m task_factory` entry point
│       ├── cli.py                  # `task-factory` CLI (`config`, `verify-repo`, `verify-env`, `doctor`, `analyze`)
│       ├── command_runner.py       # Local & Ubuntu WSL subprocess bridge + Windows->WSL path translation
│       ├── config.py               # Typed frozen dataclasses, `.env`/TOML/env loaders, validation
│       ├── env_checks.py           # Probes for Python, Git, WSL, Docker daemon, Harbor 0.25.x, Linux tools
│       ├── errors.py               # Structured exception hierarchy with exit codes & hints
│       ├── logging.py              # Console & JSON structured logging with secret redaction
│       ├── py.typed                # PEP 561 type-marker
│       ├── repo_verifier.py        # Read-only Git baseline, commit, version, and pytest config verifier
│       ├── workspace.py            # Isolated temporary `--no-hardlinks` Git clone workspace manager
│       └── analyzer/               # Phase 2 static Repository Intelligence Analyzer
│           ├── __init__.py
│           ├── api_analyzer.py
│           ├── ast_analyzer.py
│           ├── dependency_analyzer.py
│           ├── documentation_analyzer.py
│           ├── metadata_analyzer.py
│           ├── models.py
│           ├── orchestrator.py
│           ├── profile_builder.py
│           ├── scanner.py
│           └── test_analyzer.py
└── tests/
    ├── conftest.py
    ├── test_analyzer_ast_and_deps.py
    ├── test_analyzer_orchestrator_and_cli.py
    ├── test_analyzer_scanner_and_metadata.py
    ├── test_analyzer_tests_docs_api.py
    ├── test_cli.py
    ├── test_command_runner.py
    ├── test_config.py
    ├── test_env_checks.py
    ├── test_logging_and_errors.py
    ├── test_repo_verifier.py
    └── test_workspace.py
```

---

## Requirements

- **Host Python**: `>= 3.11` (uses standard library `tomllib`, `ast`, `dataclasses`, `argparse`, `logging` — zero third-party runtime dependencies)
- **Test Dependency**: `pytest >= 8.0`
- **Git**: Available on host (and inside Ubuntu WSL when running on Windows)
- **Linux Runtime (for Docker & Harbor)**:
  - On Windows: **Ubuntu WSL 2** with **Docker** (`docker` CLI + active Docker daemon) and **Harbor 0.25.x**
  - On Linux: Native `docker`, `harbor`, and `python3`
  - Required Linux system dependency for Click baseline tests: `less`

---

## Setup & Installation

Run commands from inside `coding-task-factory/`:

### Option A: Using `uv` (recommended)

```bash
uv sync --group dev
```

### Option B: Using `pip` in a virtual environment

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Option C: Zero-install invocation from source

Because runtime dependencies are zero and `pyproject.toml` configures `pythonpath = ["src"]`, you can also run directly:

```powershell
# Windows PowerShell
$env:PYTHONPATH = "src"
python -m task_factory --help
```

```bash
# Linux / WSL
PYTHONPATH=src python3 -m task_factory --help
```

---

## Configuration

Copy `.env.example` to `.env` and customize as needed:

```bash
cp .env.example .env
```

Configuration precedence (highest to lowest):

1. Explicit CLI flags (`--repo-path`, `--backend`, `--wsl-distro`, `--harbor-bin`, `--log-level`, `--log-format`)
2. Process environment variables (`CTF_*`)
3. `.env` file (`./.env` or `--env-file PATH`)
4. Optional TOML config file (`--config PATH`)
5. Built-in typed defaults (`RepositoryConfig`, `RuntimeEnvironmentConfig`, `WorkspaceConfig`, `LoggingConfig`, `AnalyzerConfig`)

### Key Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `CTF_REPO_PATH` | `../pallets click repo/click` | Configurable target repository path (POSIX or Windows; never hardcoded to a machine-specific path) |
| `CTF_EXPECTED_BASE_COMMIT` | `cf19179e8e2fd54c601378cec9e0d21bb12b6fb1` | Expected 40-char Git SHA-1 baseline commit |
| `CTF_EXPECTED_VERSION` | `8.5.1` | Expected `project.version` in target `pyproject.toml` |
| `CTF_REQUIRE_CLEAN_WORKTREE` | `true` | Require clean `git status --porcelain` on target repo |
| `CTF_PRESERVE_REPO_PYTEST_CONFIG` | `true` | Inspect and preserve `[tool.pytest.ini_options]` (e.g. Click's `addopts = "-m 'not stress'"`) |
| `CTF_EXECUTION_BACKEND` | `auto` | `auto` selects `wsl` on Windows and `native` on Linux/macOS |
| `CTF_WSL_DISTRO` | `Ubuntu` | WSL distribution used for Docker and Harbor commands |
| `CTF_HARBOR_BIN` | `harbor` | Harbor binary name or explicit path (automatically probes `PATH`, `~/venv/bin/harbor`, `~/.venv/bin/harbor`, `~/.local/bin/harbor`) |
| `CTF_HARBOR_MIN_VERSION` | `0.25.0` | Minimum supported Harbor version (inclusive) |
| `CTF_HARBOR_MAX_VERSION_EXCLUSIVE` | `0.26.0` | Maximum Harbor version boundary (exclusive) |
| `CTF_REQUIRED_SYSTEM_TOOLS` | `less` | Comma-separated Linux tools checked in the Linux/WSL environment |
| `CTF_WORKSPACE_ROOT` | `.task-factory-workspaces` | Temporary workspace directory root (must reside outside `CTF_REPO_PATH`) |
| `CTF_WORKSPACE_STRATEGY` | `git_clone` | Isolated `--no-hardlinks` Git clone strategy (only `git_clone` is supported) |
| `CTF_ANALYZER_MAX_FILE_SIZE_BYTES` | `1048576` | Max file size read during static scanning |
| `CTF_ANALYZER_EXCLUDE_GLOBS` | `""` | Comma-separated additional exclusion glob patterns |
| `CTF_ANALYZER_MAX_DOC_FILES` | `100` | Maximum documentation files analyzed |
| `CTF_ANALYZER_MAX_DOC_EXCERPTS_PER_FILE` | `10` | Maximum bounded excerpts per documentation file |
| `CTF_ANALYZER_MAX_EXCERPT_CHARS` | `400` | Maximum characters per excerpt or code snippet |
| `CTF_ANALYZER_MAX_CODE_EXAMPLES_PER_FILE` | `8` | Maximum code examples extracted per document |
| `CTF_ANALYZER_USE_ISOLATED_WORKSPACE` | `true` | Analyze inside an isolated `--no-hardlinks` clone at `CTF_EXPECTED_BASE_COMMIT` |

---

## CLI Usage

If installed with `pip install -e .` / `uv sync`, invoke `task-factory`; otherwise use `python -m task_factory` with `PYTHONPATH=src`.

### Inspect or validate configuration

```bash
python -m task_factory config validate
python -m task_factory config show --json
```

### Verify the target repository (read-only)

```bash
python -m task_factory verify-repo --repo-path "../pallets click repo/click"
python -m task_factory verify-repo --repo-path "../pallets click repo/click" --json
```

### Verify Python, Git, WSL, Docker, and Harbor 0.25.x

```bash
python -m task_factory verify-env
python -m task_factory verify-env --json
```

### Combined readiness check (`doctor`)

```bash
python -m task_factory doctor --repo-path "../pallets click repo/click"
python -m task_factory doctor --repo-path "../pallets click repo/click" --json
```

### Analyze repository and emit Repository Intelligence Profile (Phase 2)

```bash
python -m task_factory analyze --repo-path "../pallets click repo/click"
python -m task_factory analyze --repo-path "../pallets click repo/click" --json
python -m task_factory analyze --output-dir artifacts/analysis --expected-commit cf19179e8e2fd54c601378cec9e0d21bb12b6fb1
```

This generates:
- `artifacts/analysis/repository_profile.json` — deterministic, JSON-serializable Repository Intelligence Profile (schema `2.1.0`), using repository-relative paths, unique symbol `definition_id`s alongside `logical_symbol_id`, explicit `analysis_status` (`complete` / `partial` / `failed`), and strict separation from non-deterministic runtime metadata
- `artifacts/analysis/repository_summary.md` — concise human-readable codebase report with measured statistics

> **Safety Guards**: Analysis refuses output directories inside the target repository (resolving symlinks) and disallows `use_isolated_workspace=false` when `allow_dirty=true` or the source checkout is not clean at `expected_base_commit`.

---

## Running Unit & Integration Tests

From `coding-task-factory/`:

```bash
python -m pytest -v
```
