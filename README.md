# Coding Task Factory

Automated pipeline foundation for discovering realistic feature-development opportunities in existing Python repositories, packaging coding tasks to **Harbor v0.25.x** specifications, and validating each task via **NOP** (`reward = 0.0`) and **Oracle** (`reward = 1.0`) execution.

> **Current Scope — Phase 1 (Foundation & Verification Only)**
> Phase 1 implements typed configuration, read-only baseline repository verification, host/WSL/Docker/Harbor environment checks, isolated temporary workspaces, structured logging/errors, and the verification CLI.
> Repository analysis, AI feature discovery, task/test/solution generation, Harbor packaging, repair, mutation testing, reporting, and dashboards are **planned for Phases 2+** and are not implemented yet.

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
│       ├── __init__.py             # Public Phase 1 exports
│       ├── __main__.py             # `python -m task_factory` entry point
│       ├── cli.py                  # `task-factory` CLI (`config`, `verify-repo`, `verify-env`, `doctor`)
│       ├── command_runner.py       # Local & Ubuntu WSL subprocess bridge + Windows->WSL path translation
│       ├── config.py               # Typed frozen dataclasses, `.env`/TOML/env loaders, validation
│       ├── env_checks.py           # Probes for Python, Git, WSL, Docker daemon, Harbor 0.25.x, Linux tools
│       ├── errors.py               # Structured exception hierarchy with exit codes & hints
│       ├── logging.py              # Console & JSON structured logging with secret redaction
│       ├── py.typed                # PEP 561 type-marker
│       ├── repo_verifier.py        # Read-only Git baseline, commit, version, and pytest config verifier
│       └── workspace.py            # Isolated temporary `--no-hardlinks` Git clone workspace manager
└── tests/
    ├── conftest.py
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

- **Host Python**: `>= 3.11` (uses standard library `tomllib`, `dataclasses`, `argparse`, `logging` — zero third-party runtime dependencies)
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
5. Built-in typed defaults (`RepositoryConfig`, `RuntimeEnvironmentConfig`, `WorkspaceConfig`, `LoggingConfig`)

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

This verifies:
- Path exists, is a directory, and is the exact Git repository root (`--show-toplevel`)
- `HEAD` equals `cf19179e8e2fd54c601378cec9e0d21bb12b6fb1`
- Working tree has no uncommitted changes (`git status --porcelain`)
- `pyproject.toml` package version matches `8.5.1`
- Target `[tool.pytest.ini_options]` configuration (including Click's `addopts = "-m 'not stress'"`) is preserved and surfaced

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

---

## Running Unit Tests

From `coding-task-factory/`:

```bash
python -m pytest -v
```

With structured JSON logs or explicit config:

```bash
python -m pytest -v -c pyproject.toml
```
