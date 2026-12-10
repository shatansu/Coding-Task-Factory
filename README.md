# Coding Task Factory

Automated pipeline for analyzing existing Python repositories, discovering realistic feature-development opportunities, packaging coding tasks to **Harbor v0.25.x** specifications, and validating each task via **NOP** (`reward = 0.0`) and **Oracle** (`reward = 1.0`) execution.

> **Current Scope — Phases 1, 2 & 3 Implemented**
> - **Phase 1 (Foundation & Verification)**: Typed configuration, read-only baseline repository verification, host/WSL/Docker/Harbor environment checks, isolated `--no-hardlinks` Git clone workspaces, structured logging/errors, and the verification CLI.
> - **Phase 2 (Repository Intelligence Analyzer)**: Deterministic static analysis transforming a verified Python repository into `artifacts/analysis/repository_profile.json` and `artifacts/analysis/repository_summary.md`.
> - **Phase 3 (AI-Powered Feature Discovery Engine + Phase 3.1 Universal LLM Management)**: Provider- and model-agnostic LLM architecture (`openai_compatible` for OpenAI, OpenRouter, Hugging Face, Groq, Together AI, Cerebras, Ollama, LM Studio, and custom HTTPS endpoints; native `gemini`; test-only `mock`), credential-free TOML profile registry (`config/llm_profiles.toml`) with separate active selection state (`config/llm_state.toml`), `/models` catalog discovery, preflight checks, explicit shared-budget fallback, BM25 + symbol-graph context retrieval, deterministic capability mapping, multi-gate grounding/novelty/feasibility/testability/duplicate validation, diversity-aware top-K selection, and atomic artifacts under `artifacts/discovery/`.
> - **Phases 4+ (Planned)**: Reference solution generation, automated feature tests, Harbor v0.25.x packaging, NOP/Oracle execution validation, automated repair, mutation testing, and reporting dashboards are **not implemented yet**.

---

## Project Structure

```text
coding-task-factory/
├── pyproject.toml                  # PEP 621 project config, pytest, ruff, mypy settings
├── .env.example                    # Documented environment variable template
├── .gitignore
├── config/
│   └── llm_profiles.toml           # Credential-free TOML model profile registry (Phase 3.1)
├── README.md
├── ARCHITECTURE.md
├── src/
│   └── task_factory/
│       ├── __init__.py             # Public Phase 1, Phase 2 & Phase 3 exports
│       ├── __main__.py             # `python -m task_factory` entry point
│       ├── cli.py                  # `task-factory` CLI (`config`, `verify-repo`, `verify-env`, `doctor`, `analyze`, `discover`, `llm`)
│       ├── llm_cli.py              # `task-factory llm` interactive & flag-driven subcommands
│       ├── command_runner.py       # Local & Ubuntu WSL subprocess bridge + Windows->WSL path translation
│       ├── config.py               # Typed frozen dataclasses, `.env`/TOML/env/profile loaders, validation
│       ├── env_checks.py           # Probes for Python, Git, WSL, Docker daemon, Harbor 0.25.x, Linux tools
│       ├── errors.py               # Structured exception hierarchy with exit codes & hints
│       ├── logging.py              # Console & JSON structured logging with secret redaction
│       ├── py.typed                # PEP 561 type-marker
│       ├── repo_verifier.py        # Read-only Git baseline, commit, version, and pytest config verifier
│       ├── workspace.py            # Isolated temporary `--no-hardlinks` Git clone workspace manager
│       ├── llm/                    # Universal LLM layer (protocols separated from provider identities)
│       │   ├── __init__.py
│       │   ├── base.py             # Budget enforcement, retry/parameter adaptation, JSON extraction, redaction
│       │   ├── factory.py          # Provider-isolated credential lookup, policy checks, fallback assembly
│       │   ├── fallback.py         # Explicit shared-budget failover wrapper (blocks silent paid switches)
│       │   ├── gemini_provider.py  # Native Gemini SDK + stdlib HTTPS transport (`x-goog-api-key`)
│       │   ├── http_transport.py   # Redirect-blocking opener and 400 parameter error detector
│       │   ├── mock_provider.py    # Deterministic test-only scripted provider
│       │   ├── model_catalog.py    # Optional `/models` catalog lookup and strict `--free-only` filtering
│       │   ├── models.py           # `LLMRequest`, `LLMResponse`, `TokenUsage`, `LLMBudgetTracker`
│       │   ├── openai_provider.py  # Universal OpenAI-compatible SDK + stdlib HTTP/HTTPS adapter
│       │   ├── policy.py           # Cost-policy enforcement (`free-only`, `local`, `paid-allowed`, `unknown`)
│       │   ├── preflight.py        # Endpoint/auth/catalog/text/JSON preflight checks with caveats
│       │   ├── presets.py          # Verified provider endpoint presets and HTTPS URL validator
│       │   └── profiles.py         # TOML profile CRUD and separate selection state persistence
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
    ├── test_llm_profiles_and_management.py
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

1. Explicit CLI flags (`--repo-path`, `--llm-profile`, `--provider`, `--model`, `--base-url`, `--backend`, `--log-level`, etc.)
2. Process environment variables (`CTF_*`)
3. `.env` file (`./.env` or `--env-file PATH`)
4. Optional TOML config file (`--config PATH`)
5. Named or active model profile in `config/llm_profiles.toml` / `config/llm_state.toml` (skipped when `--provider` / `CTF_LLM_PROVIDER` is set directly without `--llm-profile`)
6. Built-in typed defaults (`RepositoryConfig`, `RuntimeEnvironmentConfig`, `WorkspaceConfig`, `LoggingConfig`, `AnalyzerConfig`, `LLMConfig`, `DiscoveryConfig`)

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
| `CTF_LLM_PROFILE` | `""` | Named profile in `config/llm_profiles.toml` (defaults to active profile in `config/llm_state.toml`) |
| `CTF_LLM_PROFILES_PATH` | `config/llm_profiles.toml` | Path to credential-free TOML model profile registry |
| `CTF_LLM_STATE_PATH` | `""` | Optional override for separate active profile/fallback selection file (`llm_state.toml`) |
| `CTF_LLM_PROVIDER` | `openai` | Provider identity (`openrouter`, `huggingface`, `groq`, `together`, `cerebras`, `openai`, `ollama`, `lmstudio`, `gemini`, `custom`) |
| `CTF_LLM_PROTOCOL` | auto | Protocol override (`openai_compatible` or `gemini`; auto-resolved from provider) |
| `CTF_LLM_MODEL` | profile/default | Exact model identifier expected by the configured endpoint |
| `CTF_LLM_BASE_URL` | preset/default | OpenAI-compatible or Gemini API base URL (`https://` required for remote; loopback `http://` permitted locally) |
| `CTF_LLM_AUTH_MODE` | preset/default | `bearer_env`, `header_x_goog_api_key`, or `none` (local loopback servers without keys) |
| `CTF_LLM_API_KEY_ENV_VAR` | preset/default | Environment variable NAME holding the credential (never the secret itself) |
| `CTF_LLM_STRUCTURED_OUTPUT_MODE` | `auto` | `auto`, `native_json`, `prompt_json`, or `text` |
| `CTF_LLM_COST_POLICY` | preset/default | `free-only`, `local`, `paid-allowed`, or `unknown` |
| `CTF_LLM_ALLOW_PAID_CONSENT` | `false` | Explicit consent required to run paid or unknown-price models under `free-only` |
| `CTF_LLM_FALLBACK_ENABLED` | `false` | Explicit fallback chain toggle (disabled by default; shares one execution budget) |
| `CTF_LLM_FALLBACK_PROFILES` | `""` | Comma-separated ordered fallback profile names when `CTF_LLM_FALLBACK_ENABLED=true` |
| `CTF_LLM_MAX_REQUESTS` | `24` | Hard transport-attempt ceiling per discovery run (retries count toward limit) |
| `CTF_LLM_MAX_TOTAL_TOKENS` | `250000` | Hard cumulative token reservation + accounting ceiling (not a USD cap) |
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

### Universal LLM Profiles & Provider Management (`llm`)

Coding Task Factory separates **provider identity** (`openrouter`, `huggingface`, `groq`, `together`, `cerebras`, `openai`, `ollama`, `lmstudio`, `gemini`, `custom`) from **API protocol**:

- **`openai_compatible`**: single adapter serving OpenAI, OpenRouter, Hugging Face Inference Providers, Groq, Together AI, Cerebras, Ollama, LM Studio, and arbitrary compatible custom HTTPS endpoints without adding provider-specific Python code.
- **`gemini`**: native Google Gemini `v1beta` REST / `google-genai` SDK adapter (`x-goog-api-key` header).
- **`mock`**: deterministic scripted provider reserved strictly for offline unit tests.
- **Arbitrary incompatible protocols** (e.g., proprietary non-OpenAI message schemas) require adding a dedicated Python adapter implementing `LLMProvider`.

| Command | Purpose |
| --- | --- |
| `python -m task_factory llm list --presets` | List saved profiles in `config/llm_profiles.toml`, active selection in `config/llm_state.toml`, and built-in endpoint presets |
| `python -m task_factory llm add` | Create a credential-free profile interactively or via flags (`--provider`, `--model`, `--cost-policy`, etc.) |
| `python -m task_factory llm update PROFILE` | Update model, budgets, temperature, headers, or structured output mode on a saved profile |
| `python -m task_factory llm use PROFILE` | Set active profile in `config/llm_state.toml` without modifying `config/llm_profiles.toml` |
| `python -m task_factory llm fallback --enable --profiles ...` | Configure optional ordered fallback profiles sharing the same request/token budget |
| `python -m task_factory llm status` | Inspect active resolved config, credentials presence (never secret values), and fallback settings |
| `python -m task_factory llm models --provider openrouter --free-only` | Query compatible `/models` catalogs, preserving `"unknown"` where pricing or structured-output support is unreported |
| `python -m task_factory llm test [PROFILE]` | Preflight endpoint reachability, auth, model listing, text completion, JSON schema validation, latency, and token accounting |
| `python -m task_factory llm remove PROFILE` | Remove a profile cleanly from registry and state |

### Discover diverse feature opportunities (Phase 3)

You can run discovery with the active profile, via `--llm-profile NAME`, or with explicit env/CLI flags:

```bash
# Option 1: Using a saved model profile
python -m task_factory discover --llm-profile openrouter-free --repo-path "../pallets click repo/click"

# Option 2: Direct environment / CLI flags
export GEMINI_API_KEY="..."
python -m task_factory discover --provider gemini --model gemini-2.5-flash --json
```

This generates under `artifacts/discovery/`:
- `capability_inventory.json` — extracted subsystems distinguishing `deterministic_extraction` from optional `ai_inferred` architectural summaries
- `candidate_features.json` — full evaluated candidate pool (including gate verdicts and weighted score breakdowns)
- `rejected_features.json` — explicit gate failures (fabricated evidence, existing/uncertain novelty, bug fixes, prohibited categories, low testability, duplicates)
- `selected_features.json` — up to `selected_count` (5) diverse, gate-passing feature specifications (or honest `insufficient_candidates` status; returns exit code `10` if `< selected_count` pass)
- `discovery_report.md` — Markdown review report with explicit epistemic disclaimers (`predicted testability`, heuristic scoring, token limits, and provider/profile/model provenance)
- `discovery_run.json` — isolated runtime telemetry (timestamps, duration, `run_id`, profile/provider/model/fallback provenance, token/request counts, limitations)

#### Connecting Live Providers Safely

1. **Security & Cost Safeguards**:
   - API keys are read strictly from environment variables / `.env` (including `--env-file`) and passed cleanly through to `discover`, `llm status`, `llm models`, and `llm test`; keys are **never** written to `config/llm_profiles.toml`, logs, or URL query strings.
   - Each provider reads only its own provider-specific env vars (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `HF_TOKEN`, `GROQ_API_KEY`, `GEMINI_API_KEY`, etc.), with **no** automatic generic key reuse across providers and validation rejecting duplicate keys across distinct providers in fallback chains. Custom endpoints must configure an explicit `--api-key-env` / `CTF_LLM_API_KEY_ENV_VAR` (or `auth_mode="none"` for loopback servers).
   - Remote endpoints must use `https://`; `http://` is rejected for non-loopback hosts. HTTP redirects (30x) are blocked across **both** stdlib HTTPS (`NoAuthRedirectHandler`) and optional SDK transports (`follow_redirects=False`) to protect credentials on custom and preset endpoints.
   - Maximum output token limits are **always** sent (`max_tokens` or `max_completion_tokens` on OpenAI-compatible; `maxOutputTokens` on Gemini); incompatible models that reject bounded output limits are rejected cleanly.
   - Configured `context_window_limit` (`estimated_input_tokens + max_output_tokens <= context_window_limit`) is verified before every request, retry (including after prompt-JSON expansion), and fallback attempt.
   - At execution time under `cost_policy = "free-only"`, remote providers verify reliable `/models` catalog pricing metadata; paid or unverified models (even with `:free` suffixes) require explicit `--allow-paid-consent`, and fallback chains never silently switch to paid or unverified targets.
   - Shared `LLMBudgetTracker` ceilings govern initial attempts, transient retries, parameter adaptation retries, and fallback chains together without exceeding request or token caps. Passing `llm test` validates connectivity, authentication, and basic JSON formatting only — not coding benchmark capability. Token budgets cap token consumption, not exact monetary charges.

2. **Google Gemini (`gemini`)**:
   ```bash
   export GEMINI_API_KEY="your-key"
   python -m task_factory llm add gemini-flash --provider gemini --model gemini-2.5-flash --cost-policy unknown --use
   python -m task_factory llm test gemini-flash --allow-paid-consent
   ```

3. **OpenRouter (`openrouter`)**:
   ```bash
   export OPENROUTER_API_KEY="your-key"
   python -m task_factory llm models --provider openrouter --free-only
   python -m task_factory llm add or-free --provider openrouter --model "<selected-model-id>" --cost-policy free-only --use
   python -m task_factory llm test or-free
   ```

4. **Hugging Face Inference Providers (`huggingface`)**:
   ```bash
   export HF_TOKEN="your-hf-token"
   python -m task_factory llm models --provider huggingface
   python -m task_factory llm add hf-model --provider huggingface --model "<selected-model-id>" --cost-policy unknown --use
   python -m task_factory llm test hf-model --allow-paid-consent
   ```

5. **Local Ollama (`ollama`, no API key required)**:
   ```bash
   # Ensure Ollama is running locally on http://localhost:11434/v1
   python -m task_factory llm models --provider ollama
   python -m task_factory llm add ollama-local --provider ollama --model "<pulled-ollama-model>" --use
   python -m task_factory llm test ollama-local
   ```

---

## Running Unit & Integration Tests

From `coding-task-factory/`:

```bash
python -m pytest -v
```

> Note: `tests/test_llm_live_smoke.py` is marked `@pytest.mark.live_llm` and is **explicitly opt-in**: ordinary `pytest` runs skip it cleanly unless `CTF_RUN_LIVE_LLM_TESTS=1` is set alongside either direct provider keys (`OPENAI_API_KEY` / `GEMINI_API_KEY`) or `CTF_LIVE_LLM_PROFILE=<profile_name>`.
