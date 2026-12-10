# Coding Task Factory

Automated pipeline for analyzing existing Python repositories, discovering realistic feature-development opportunities, packaging coding tasks to **Harbor v0.25.x** specifications, and validating each task via **NOP** (`reward = 0.0`) and **Oracle** (`reward = 1.0`) execution.

> **Current Scope — Phases 1, 2 & 3 Implemented**
> - **Phase 1 (Foundation & Verification)**: Typed configuration, read-only baseline repository verification, host/WSL/Docker/Harbor environment checks, isolated `--no-hardlinks` Git clone workspaces, structured logging/errors, and the verification CLI.
> - **Phase 2 (Repository Intelligence Analyzer)**: Deterministic static analysis transforming a verified Python repository into `artifacts/analysis/repository_profile.json` and `artifacts/analysis/repository_summary.md`.
> - **Phase 3 (AI-Powered Feature Discovery Engine)**: Provider-independent LLM layer (`openai`, `gemini`, test-only `mock`), BM25 + symbol-graph context retrieval, deterministic capability mapping, multi-gate grounding/novelty/feasibility/testability/duplicate validation, diversity-aware top-K selection, and atomic artifacts under `artifacts/discovery/`.
> - **Phases 4+ (Planned)**: Reference solution generation, automated feature tests, Harbor v0.25.x packaging, NOP/Oracle execution validation, automated repair, mutation testing, and reporting dashboards are **not implemented yet**.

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
│       ├── __init__.py             # Public Phase 1, Phase 2 & Phase 3 exports
│       ├── __main__.py             # `python -m task_factory` entry point
│       ├── cli.py                  # `task-factory` CLI (`config`, `verify-repo`, `verify-env`, `doctor`, `analyze`, `discover`)
│       ├── command_runner.py       # Local & Ubuntu WSL subprocess bridge + Windows->WSL path translation
│       ├── config.py               # Typed frozen dataclasses, `.env`/TOML/env loaders, validation
│       ├── env_checks.py           # Probes for Python, Git, WSL, Docker daemon, Harbor 0.25.x, Linux tools
│       ├── errors.py               # Structured exception hierarchy with exit codes & hints
│       ├── logging.py              # Console & JSON structured logging with secret redaction
│       ├── py.typed                # PEP 561 type-marker
│       ├── repo_verifier.py        # Read-only Git baseline, commit, version, and pytest config verifier
│       ├── workspace.py            # Isolated temporary `--no-hardlinks` Git clone workspace manager
│       ├── llm/                    # Provider-independent LLM abstractions (`openai`, `gemini`, `mock`)
│       │   ├── __init__.py
│       │   ├── base.py             # Budget enforcement, retry/backoff, JSON parsing, secret redaction
│       │   ├── factory.py          # Safe env credential resolution (never falls back to mock)
│       │   ├── gemini_provider.py  # Gemini SDK + stdlib HTTPS transport (`x-goog-api-key`)
│       │   ├── mock_provider.py    # Deterministic test-only scripted provider
│       │   ├── models.py           # `LLMRequest`, `LLMResponse`, `TokenUsage`, `LLMBudgetTracker`
│       │   └── openai_provider.py  # OpenAI / OpenAI-compatible SDK + stdlib HTTPS transport
│       ├── analyzer/               # Phase 2 static Repository Intelligence Analyzer
│       │   ├── __init__.py
│       │   ├── api_analyzer.py
│       │   ├── ast_analyzer.py
│       │   ├── dependency_analyzer.py
│       │   ├── documentation_analyzer.py
│       │   ├── metadata_analyzer.py
│       │   ├── models.py
│       │   ├── orchestrator.py
│       │   ├── profile_builder.py
│       │   ├── scanner.py
│       │   └── test_analyzer.py
│       └── discovery/              # Phase 3 AI-Powered Feature Discovery Engine
│           ├── __init__.py
│           ├── capability_analyzer.py  # Deterministic area clustering + optional AI synthesis
│           ├── candidate_generator.py  # Diverse batched candidate generation & regeneration
│           ├── context_retriever.py    # Bounded BM25 + symbol-graph retriever over base clone
│           ├── duplicate_detector.py   # Hybrid lexical, structural & optional LLM duplicate detection
│           ├── evidence_validator.py   # Profile/file/line/definition_id grounding & repair
│           ├── feasibility_checker.py  # Scope, dependency & prohibited-category validator
│           ├── models.py               # `FeatureCandidate`, assessments, `DiscoveryRunMetadata`
│           ├── novelty_checker.py      # Multi-query base/upstream novelty checker
│           ├── orchestrator.py         # Discovery pipeline orchestration & bounded regeneration
│           ├── profile_loader.py       # Schema/commit/status verification for Phase 2 profiles
│           ├── prompts.py              # Injection-fenced prompts & JSON schema builders
│           ├── reporting.py            # Atomic JSON & Markdown artifact writers
│           ├── scorer.py               # Weighted heuristic scorer & 6 mandatory validation gates
│           └── selector.py             # Diversity-aware top-K selection
└── tests/
    ├── conftest.py
    ├── test_analyzer_ast_and_deps.py
    ├── test_analyzer_orchestrator_and_cli.py
    ├── test_analyzer_scanner_and_metadata.py
    ├── test_analyzer_tests_docs_api.py
    ├── test_cli.py
    ├── test_command_runner.py
    ├── test_config.py
    ├── test_discovery_pipeline.py
    ├── test_env_checks.py
    ├── test_llm_live_smoke.py
    ├── test_llm_providers.py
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
| `CTF_LLM_PROVIDER` | `openai` | Active LLM provider (`openai` or `gemini`; optional SDKs via `.[llm]` or stdlib HTTPS) |
| `CTF_LLM_MODEL` | provider default | Override model ID (`gpt-4o-mini` for OpenAI, `gemini-2.5-flash` for Gemini) |
| `CTF_LLM_API_BASE_URL` | `""` | Custom OpenAI-compatible or Gemini API base URL |
| `CTF_LLM_MAX_REQUESTS` | `24` | Hard transport-attempt ceiling per discovery run (retries count toward limit) |
| `CTF_LLM_MAX_TOKENS` | `250000` | Hard cumulative token reservation + accounting ceiling |
| `CTF_LLM_MAX_OUTPUT_TOKENS` | `2048` | Max output tokens configured on provider requests and reserved pre-call |
| `CTF_DISCOVERY_PROFILE_PATH` | `artifacts/analysis/repository_profile.json` | Phase 2 Repository Intelligence Profile consumed by discovery |
| `CTF_DISCOVERY_CANDIDATE_POOL_SIZE` | `20` | Initial candidate target count across capability areas |
| `CTF_DISCOVERY_SELECTED_COUNT` | `5` | Target count of diverse top feature specifications |
| `CTF_DISCOVERY_MIN_QUALITY_SCORE` | `65.0` | Minimum weighted score (0–100) required by mandatory selection gates |
| `CTF_DISCOVERY_MIN_NOVELTY_CONFIDENCE` | `65.0` | Minimum semantic novelty confidence (0–100) required to approve novelty |
| `CTF_DISCOVERY_CONTEXT_CHAR_BUDGET` | `12000` | Maximum retrieved repository characters injected per prompt |
| `CTF_DISCOVERY_UPSTREAM_SNAPSHOT_PATH` | `""` | Optional local upstream snapshot/changelog to verify post-base novelty |
| `CTF_RUN_LIVE_LLM_TESTS` | `0` | Explicit opt-in flag (`1`) required to run `@pytest.mark.live_llm` smoke tests |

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

### Discover diverse feature opportunities (Phase 3)

Export a real provider API key first (for OpenAI or Gemini — credentials are read strictly from environment / `.env` and never stored in config objects or logs):

```bash
export OPENAI_API_KEY="..."   # or GEMINI_API_KEY="..." with --provider gemini
python -m task_factory discover --repo-path "../pallets click repo/click"
python -m task_factory discover --provider gemini --model gemini-2.5-flash --json
```

This generates under `artifacts/discovery/`:
- `capability_inventory.json` — extracted subsystems distinguishing `deterministic_extraction` from optional `ai_inferred` architectural summaries
- `candidate_features.json` — full evaluated candidate pool (including gate verdicts and weighted score breakdowns)
- `rejected_features.json` — explicit gate failures (fabricated evidence, existing/uncertain novelty, bug fixes, prohibited categories, low testability, duplicates)
- `selected_features.json` — up to `selected_count` (5) diverse, gate-passing feature specifications (or honest `insufficient_candidates` status; returns exit code `10` if `< selected_count` pass)
- `discovery_report.md` — Markdown review report with explicit epistemic disclaimers (`predicted testability`, heuristic scoring, upstream verification limits)
- `discovery_run.json` — isolated runtime telemetry (timestamps, duration, `run_id`, token/request counts, limitations)

---

## Running Unit & Integration Tests

From `coding-task-factory/`:

```bash
python -m pytest -v
```

> Note: `tests/test_llm_live_smoke.py` is marked `@pytest.mark.live_llm` and is **explicitly opt-in**: ordinary `pytest` runs skip it cleanly unless both `CTF_RUN_LIVE_LLM_TESTS=1` and real provider credentials (`OPENAI_API_KEY`, `GEMINI_API_KEY`, or `GOOGLE_API_KEY`) are set.
