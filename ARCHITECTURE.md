# Architecture — Coding Task Factory

This document defines the system architecture for the Innodata AI Hackathon (Track 1) Coding Task Factory, clearly distinguishing **Phases 1–3 (Implemented)** from **Phases 4+ (Planned)**.

---

## 1. End-to-End Target Architecture vs. Current Implementation

```mermaid
flowchart LR
    subgraph P1["Phase 1: Foundation (Implemented)"]
        CFG["config.py\nTyped Config & .env/TOML"]
        LOG["logging.py & errors.py\nStructured Logs & Errors"]
        CMD["command_runner.py\nLocal & Ubuntu WSL Bridge"]
        REPO["repo_verifier.py\nRead-Only Baseline Check"]
        ENV["env_checks.py\nPython/Git/Docker/Harbor"]
        WS["workspace.py\nIsolated Temp Clones"]
    end

    subgraph P2["Phase 2: Repository Intelligence Analyzer (Implemented)"]
        ORC["analyzer/orchestrator.py"]
        SCN["scanner.py\nTracked Files & Layout"]
        META["metadata_analyzer.py\nPackaging & Config"]
        AST["ast_analyzer.py\nSymbols & Signatures"]
        DEP["dependency_analyzer.py\nModule Graph & Cycles"]
        TST["test_analyzer.py\nPytest AST & Mappings"]
        DOC["documentation_analyzer.py\nMarkdown/reST/Examples"]
        API["api_analyzer.py\nExplicit vs Inferred APIs"]
        PROF["profile_builder.py\nJSON Profile & Summary MD"]
    end

    subgraph P3["Phase 3 & 3.1: Universal LLM & AI Feature Discovery (Implemented)"]
        LLM["llm/\nProtocols, Profiles, Catalog, Preflight & Shared-Budget Fallback"]
        RET["discovery/context_retriever.py\nBounded BM25 & Symbol Graph"]
        CAP["discovery/capability_analyzer.py\nDeterministic + AI Seams"]
        CAND["discovery/candidate_generator.py\nBatched Gen + Regeneration"]
        GATES["discovery/ Verification Gates\nEvidence, Novelty, Feasibility, Testability, Dupes"]
        SEL["discovery/scorer.py & selector.py\nWeighted Rank & Diversity Top-K"]
    end

    subgraph P4["Phases 4+: Packaging & Validation (Planned)"]
        GEN["Task & Test Generation"]
        SOL["Reference Solution Engine"]
        PKG["Harbor Package Builder"]
        VAL["NOP / Oracle Validator"]
        REP["Repair, Mutation & Export"]
    end

    CFG --> REPO --> ORC
    WS --> ORC
    ORC --> SCN --> META
    SCN --> AST --> DEP
    AST --> TST
    AST --> DOC
    AST --> API
    DOC --> API
    META --> PROF
    DEP --> PROF
    TST --> PROF
    DOC --> PROF
    API --> PROF

    PROF --> RET
    PROF --> CAP
    LLM --> CAND
    RET --> CAND --> GATES --> SEL
    SEL -.-> GEN -.-> SOL -.-> PKG -.-> VAL -.-> REP
    ENV -.-> VAL
```

### Implementation Status

| Component | Status | Module(s) |
| --- | --- | --- |
| Typed Configuration & Loaders | **Implemented (Phase 1)** | `src/task_factory/config.py` |
| Structured Errors & Secret-Safe Logging | **Implemented (Phase 1)** | `src/task_factory/errors.py`, `src/task_factory/logging.py` |
| Local & Ubuntu WSL Command Bridge | **Implemented (Phase 1)** | `src/task_factory/command_runner.py` |
| Read-Only Repository Baseline Verifier | **Implemented (Phase 1)** | `src/task_factory/repo_verifier.py` |
| Toolchain & Harbor 0.25.x Verifier | **Implemented (Phase 1)** | `src/task_factory/env_checks.py` |
| Isolated Temporary Workspace Manager | **Implemented (Phase 1)** | `src/task_factory/workspace.py` |
| Verification, Profile & Discovery CLI | **Implemented (Phases 1–3.1)** | `src/task_factory/cli.py`, `src/task_factory/llm_cli.py`, `src/task_factory/__main__.py` |
| Repository Scanner & Metadata Analyzer | **Implemented (Phase 2)** | `analyzer/scanner.py`, `analyzer/metadata_analyzer.py` |
| Python AST & Dependency Graph Analyzers | **Implemented (Phase 2)** | `analyzer/ast_analyzer.py`, `analyzer/dependency_analyzer.py` |
| Pytest Test, Doc & Public API Analyzers | **Implemented (Phase 2)** | `analyzer/test_analyzer.py`, `analyzer/documentation_analyzer.py`, `analyzer/api_analyzer.py` |
| Deterministic Profile Builder & Orchestrator | **Implemented (Phase 2)** | `analyzer/models.py`, `analyzer/profile_builder.py`, `analyzer/orchestrator.py` |
| Universal LLM Configuration, Presets, Profiles & Fallback | **Implemented (Phase 3.1)** | `llm/presets.py`, `llm/profiles.py`, `llm/http_transport.py`, `llm/model_catalog.py`, `llm/policy.py`, `llm/preflight.py`, `llm/fallback.py`, `llm/base.py`, `llm/models.py`, `llm/openai_provider.py`, `llm/gemini_provider.py`, `llm/mock_provider.py`, `llm/factory.py` |
| Feature Discovery Engine & Multi-Gate Pipeline | **Implemented (Phase 3)** | `discovery/*.py` (loader, BM25 retriever, capability analyzer, generator, validators, scorer, diversity selector, reporting, orchestrator) |
| Task/Test/Solution Generation & Harbor Packaging | Planned (Phases 4+) | — |
| Harbor v0.25.x Builder, NOP/Oracle Validator, Repair, Export | Planned (Phases 4–5) | — |

---

## 2. Phase 1 Foundation Principles

### 2.1 Zero Runtime Dependencies & Strict Typing
- All modules use Python `>=3.11` standard library features (`dataclasses`, `tomllib`, `ast`, `argparse`, `logging`, `subprocess`, `pathlib`, `typing`).
- Configuration dataclasses (`RepositoryConfig`, `RuntimeEnvironmentConfig`, `WorkspaceConfig`, `LoggingConfig`, `AnalyzerConfig`, `FactoryConfig`) are `frozen=True` and enforce runtime invariants in `__post_init__`.
- `py.typed` is included for PEP 561 downstream static checking.

### 2.2 Cross-Platform Execution Bridge (`Windows <-> Ubuntu WSL` & Native Linux)
- `CommandRunner` abstracts local host execution (`run_local`) and Linux toolchain execution (`run_linux`).
- When `execution_backend = "auto"`, Windows hosts automatically route Docker, Harbor, and Linux system checks through `wsl -d <distro> --exec` (`Ubuntu` by default), bypassing outer shell expansion and preserving `argv` verbatim, while Linux/macOS hosts execute natively.
- `windows_path_to_wsl()` deterministically converts drive-letter paths, WSL UNC paths, and POSIX paths; `WSL_UTF8=1` prevents UTF-16LE NUL-byte issues.

### 2.3 Harbor 0.25.x Discovery
- `env_checks._check_harbor()` checks `CTF_HARBOR_BIN` first; when set to `"harbor"`, it probes `command -v harbor` followed by portable `$HOME`-relative virtualenv locations (`$HOME/venv/bin/harbor`, `$HOME/.venv/bin/harbor`, `$HOME/.local/bin/harbor`).
- Extracted versions are validated against `[0.25.0, 0.26.0)`.

### 2.4 Read-Only Target Repository & Workspace Isolation Contract
- The baseline repository (`pallets/click` `8.5.1` at `cf19179e8e2fd54c601378cec9e0d21bb12b6fb1`) is **never** modified.
- `workspace.create_isolated_workspace()` creates per-task isolated clones inside a separate temporary workspace root (`CTF_WORKSPACE_ROOT` or OS temp):
  - `validate_workspace_root()` rejects any workspace root located at or inside `source_repo` before any directory is created.
  - Only `git_clone` (with `--no-hardlinks`) is supported; `directory_copy` and `git worktree` are disallowed.
  - `_checkout_and_verify_clone()` checks out detached `HEAD` at `base_commit`, validates the exact `HEAD` SHA, and asserts `git status --porcelain` is clean before yielding the workspace.

### 2.5 Preserving Target Pytest Selection Configuration
Investigation of `pallets/click` (`8.5.1`, commit `cf19179e8e2fd54c601378cec9e0d21bb12b6fb1`) `pyproject.toml` confirms `addopts = "-m 'not stress'"` deselects ~31,000 `@pytest.mark.stress` iterations in `tests/test_stream_lifecycle.py` and `tests/test_utils/test_echo_via_pager.py`, leaving the standard ~2,434 baseline suite. `repo_verifier.inspect_pytest_config()` preserves `[tool.pytest.ini_options]` verbatim.

---

## 3. Phase 2 Repository Intelligence Analyzer Design

### 3.1 Static-Only, Zero-Execution & Safety Guarantees
- Target repository code is **never imported or executed**. All module, symbol, dependency, test, and `setup.py` inspection uses Python's `ast` module and `tomllib`/`configparser`.
- Analysis executes inside an isolated `--no-hardlinks` Git clone at `expected_base_commit` (`use_isolated_workspace=True`); running with `use_isolated_workspace=False` is rejected if `allow_dirty=True`, the worktree is dirty, or `HEAD` mismatches `expected_base_commit`.
- `validate_analysis_output_dir()` resolves paths and symlinks and rejects output directories inside `source_repo` before writing files.
- `repository_origin` is read read-only from the source repository's `origin` remote, while all paths inside `RepositoryProfile` (including `metadata.pytest_config.config_file`) are normalized to repository-relative POSIX paths for byte-for-byte determinism across independent workspaces.

### 3.2 Module Pipeline & Separation of Facts vs. Inferences
1. **`scanner.py`**: Enumerates `git ls-files -z` deterministically; skips symlinks, caches/venvs, excluded globs, binary files (`\x00`/non-UTF-8/binary extensions), and oversized files; classifies `source`, `test`, `docs`, `config`, `example`, `ci`, and `asset` files; infers `src_layout` vs `flat_layout` generically.
2. **`metadata_analyzer.py`**: Extracts package identity, Python bounds, build backend, dependencies, license, layout, and preserved pytest config (with relative `config_file`); explicitly lists missing fields in `unavailable_fields`.
3. **`ast_analyzer.py`**: Preserves every extracted definition (including `@overload` declarations and conditional `if/else` redefinitions) with unique `definition_id` (`<path>:<qualname>:<line>:<col>`) and grouping `logical_symbol_id` (`<module>:<qualname>`), `definition_kind` (`overload` vs `implementation`), import `scope` (`module`/`class`/`function`), nested scopes, signatures, and graceful `SyntaxError` handling.
4. **`dependency_analyzer.py`**: Resolves relative (`level >= 1`) and absolute imports against internal package modules, Python `sys.stdlib_module_names`, external packages, and unresolved imports; detects runtime circular dependencies via Tarjan SCCs excluding `TYPE_CHECKING`-only edges.
5. **`test_analyzer.py`**: Parses `test_*.py`, `*_test.py`, and `conftest.py` (separating non-test helpers/typing files under `tests/`); extracts classes, fixtures (`scope`, `autouse`, `params`), markers, `@pytest.mark.parametrize`, assertions, and source references. Emits `TestToSourceMapping` records explicitly distinguishing `mapping_scope` (`function`, `file`, `naming`), `relationship_type`, `confidence`, and linked `target_definition_ids`, leaving `test_functions` empty whenever function-level AST evidence is absent.
6. **`documentation_analyzer.py`**: Analyzes bounded READMEs, Markdown, reStructuredText, and MyST fenced directives (`{eval-rst}`, `{currentmodule}`, `{code-block}`, `{contents}`) without misclassifying directive blocks as code examples.
7. **`api_analyzer.py`**: Distinguishes explicit exports (`__all__` and module-level explicit `as` re-export aliases) from `inferred_package_import` (unaliased module-level `__init__.py` imports) and `public_definition`, ignoring function-scoped imports (such as `__getattr__` lazy imports) and linking `definition_ids` to `profile.symbols`.
8. **`profile_builder.py` & `orchestrator.py`**: Produces a deterministic `RepositoryProfile` (`artifacts/analysis/repository_profile.json`, schema `2.1.0`) with honest `analysis_status` (`complete`, `partial`, or `failed`), separated from non-deterministic `AnalysisRunMetadata`, plus `artifacts/analysis/repository_summary.md` via atomic temp-file replacement (`os.replace`).

---

## 4. Phase 3 & 3.1 Universal LLM Architecture & Feature Discovery

### 4.1 Universal LLM Layer, Protocol Separation & TOML Registry (`src/task_factory/llm/`)
- **Protocol vs. Provider Identity**:
  - `presets.py` separates logical provider IDs (`openrouter`, `huggingface`, `groq`, `together`, `cerebras`, `openai`, `ollama`, `lmstudio`, `gemini`, `custom`) from underlying API protocols (`openai_compatible`, `gemini`, `mock`). New OpenAI-compatible services work immediately via TOML profiles or CLI flags with zero adapter code changes; arbitrary incompatible protocols require implementing a new `LLMProvider` subclass.
  - `validate_endpoint_url()` enforces `https://` for all remote endpoints, restricts `http://` to verified local loopback hosts (`localhost`, `127.0.0.1`, `[::1]`), and rejects embedded `user:pass@host` URL credentials.
  - Both stdlib HTTP (`http_transport.NoAuthRedirectHandler`) and optional SDK transports (`OpenAIProvider` `httpx.Client(follow_redirects=False)` and `GeminiProvider` `client_args={"follow_redirects": False}` / `httpx_client`) block HTTP 30x redirects (`category="redirect_blocked"`, non-retryable) so `Authorization`, `x-goog-api-key`, and custom header credentials are never forwarded across redirects on custom or preset endpoints.
- **TOML Registry, Precedence & `.env` Delivery (`profiles.py`, `config.py`)**:
  - Model profiles persist atomically in `config/llm_profiles.toml` (`[profiles.<name>]`) storing non-secret settings only (`api_key_env` is validated as an environment variable identifier and secret-looking tokens or `Authorization` custom headers are rejected).
  - Active profile selection and optional fallback ordering (`fallback_enabled = False` default) persist separately in `config/llm_state.toml`.
  - Precedence: CLI flags > `CTF_*` environment > `.env` > TOML `--config` > selected/active TOML profile > built-in defaults. Resolved `env_file` paths travel cleanly via `FactoryConfig.env_file` into `run_discovery_pipeline()` and `llm` commands without mutating `os.environ`.
- **Model Catalog, Parameter Adaptation, Context Window & Preflight (`model_catalog.py`, `base.py`, `preflight.py`)**:
  - `list_provider_models()` queries compatible `/models` endpoints (strictly filtering `--free-only` only when reliable zero-price metadata exists and reporting `"unknown"` wherever pricing, context length, or structured-output metadata is unavailable).
  - When a provider rejects optional parameters with HTTP 400 (`unsupported_parameter` for `response_format`, `temperature`, `max_tokens`), `LLMProvider.generate()` consumes a budgeted transport retry to omit `temperature`, adapt `max_tokens -> max_completion_tokens` (on OpenAI-compatible endpoints), or fall back to explicitly prompted JSON (`prompt_json`) while **always** enforcing `extract_json_payload()` strict schema validation. Maximum output token limits are **never** removed; models rejecting bounded output limits raise non-retryable `unsupported_parameter`.
  - `LLMProvider.check_context_window()` verifies `estimated_input_tokens + max_output_tokens <= context_window_limit` BEFORE every transport reservation across initial requests, retries (including after `prompt_json` prompt expansion), and fallback targets (`category="context_window_exceeded"`).
  - `run_llm_preflight()` probes connectivity, auth, `/models`, text completion, and strict JSON schema parsing while emitting explicit caveats that passing preflight does not verify coding benchmark capability.
- **Cost Policies, Credential Isolation & Shared-Budget Fallback (`policy.py`, `factory.py`, `fallback.py`)**:
  - `resolve_candidate_env_vars()` strictly isolates credentials per provider (no automatic cross-provider reuse of generic keys; custom endpoints require explicit provider-specific `api_key_env_var`), and `_assert_distinct_provider_credentials()` prevents distinct providers in a fallback chain from resolving identical keys or env vars. Keyless `auth_mode = "none"` omits `Authorization` headers across both HTTP and SDK paths (`httpx` request hook when `sdk` is explicitly forced).
  - At provider creation (`create_single_llm_provider`) and lazily before failover (`FallbackLLMProvider`), `enforce_cost_policy()` integrates verified `/models` catalog pricing under `free-only`, blocking paid or unverified remote models (regardless of `:free` suffixes) unless `allow_paid_consent = True`, refusing remote hosts under `local`, and blocking all silent fallbacks to paid or unverified models.
  - `FallbackLLMProvider` shares one `LLMBudgetTracker` across primary, retries, parameter adaptations, and ordered fallback profiles, failing over only on availability or rate-limit errors and recording single logical request counts alongside total transport attempts per provider/target.
- `LLMProvider` enforces `LLMBudgetTracker` transport-attempt ceilings (`max_requests` counting initial attempts, retries, and unsuccessful network calls separately from `logical_requests_made`), pre-flight token reservations (`estimated_input_tokens + max_output_tokens <= max_total_tokens`) reconciled against measured provider counts or conservative fallback estimates, bounded exponential retries respecting `Retry-After`, non-retryable auth failures, strict JSON payload extraction (`extract_json_payload`), and secret redaction (`sanitize_secret_text` + redacted `__repr__`).
- `OpenAIProvider` (`max_retries=0`) and `GeminiProvider` (disabling implicit SDK HTTP retries when supported) default to `transport="auto"`: preferring official SDKs (`openai`, `google-genai`) when installed via optional `.[llm]` extras while transparently falling back to stdlib `urllib.request` HTTPS transport (`x-goog-api-key` header for Gemini — never `?key=` URL query strings) so zero required runtime dependencies are preserved.
- `MockLLMProvider` is restricted strictly to unit tests and requires `allow_mock=True`; `create_llm_provider()` never falls back to mocks when live API credentials are missing.
- `DiscoveryRunMetadata` (`discovery_run.json`) and `discovery_report.md` record actual `profile_name`, `provider_id`, `protocol`, `cost_policy`, `fallback_used`, and `providers_invoked`.

### 4.2 Grounded Context Retrieval & Prompt-Injection Isolation
- `profile_loader.py` validates `schema_version` (`2.x`), `base_commit`, refuses `"failed"` profiles unconditionally, and refuses `"partial"` profiles unless `--allow-partial-profile` / `allow_partial_profile=True` is explicitly set.
- `context_retriever.py` builds a deterministic BM25 + dependency-neighbor + public-API-weighted index strictly inside an isolated `--no-hardlinks` base-commit clone, capping character budgets and line windows.
- `prompts.py` encloses all repository code, docstrings, comments, and changelogs inside `<untrusted_repo_excerpt ...>` tags paired with explicit system instructions treating repository contents strictly as passive data.

### 4.3 Separation of Facts, Heuristics & Validation Gates
- `capability_analyzer.py` labels statically extracted subsystem groups as `provenance="deterministic_extraction"` and any optional AI extension-seam synthesis as `provenance="ai_inferred"`.
- `candidate_generator.py` strictly validates required fields, `repository_area` labels, difficulty bounds, and finite `[0, 100]` scores (never inventing favorable score defaults for missing/malformed candidates) while enforcing configured batch generation limits.
- Every candidate passes through strict admission gates before ranking and selection, with incremental regeneration (`orchestrator.py`) preserving completed valid evaluations on unchanged candidates and isolating rejected candidates from canonically eliminating valid new candidates:
  1. `evidence_validator.py`: verifies cited files, line bounds, base-commit source snippets (rejecting fabricated snippets or repairing minor truncation with `canonical_snippet`), symbol/module/line-range consistency, referenced existing tests, and rejects ambiguous multi-symbol resolution.
  2. `novelty_checker.py`: defaults all candidates conservatively to `uncertain_novelty`, runs multi-query searches across source code, tests, signatures/docstrings, and changelogs, requires semantic novelty confirmation above `min_novelty_confidence` with concrete rationale (keeping omitted, failed, or budget-exhausted candidates uncertain), and keeps base-commit novelty separate from read-only upstream checks (`CommandRunner.run_local` + `CommandResult.succeeded` inside isolated temp clones recording exact SHA and timestamp).
  3. `feasibility_checker.py`: validates behavioral contracts, backward compatibility depth, Python `requires-python` compatibility, declared/stdlib dependency availability, independent base-commit implementation, optional semantic review, and rejects bug fixes, doc-only edits, symbol renames, trivial tweaks, test-only additions, external network/credential dependencies, and whole-repo rewrites.
  4. `testability_checker.py`: requires observable acceptance criteria, explicit base-commit failure mechanisms, and local assertion pass mechanisms (explicitly labeled *predicted testability*, not executed test validation).
  5. `duplicate_detector.py`: compares lexical, behavioral, acceptance-criteria, and symbol overlaps on pre-gate-eligible candidates first (with optional cached LLM arbitration) so rejected items never eliminate valid candidates cross-pool.
  6. `scorer.py` & `selector.py`: applies configurable heuristic weights (25% novelty, 20% feasibility, 20% testability, 15% practical usefulness, 10% repository relevance, 10% evaluation difficulty), requires `weighted_total >= min_quality_score` and `confidence >= min_novelty_confidence`, triggers bounded incremental regeneration across underrepresented areas, and returns honest `insufficient_candidates` status rather than padding with rejected or duplicate proposals.

---

## 5. Target Harbor v0.25.x Validation Contract (Phases 4–5)

Each generated task in later phases will start independently from the verified base commit and emit a Harbor v0.25.x task directory containing `instruction.md`, `task.toml`, `environment/`, `solution/`, `tests/`, `tests/fail_to_pass.json`, and `tests/pass_to_pass.json`, validated via `harbor lint`, `harbor run -a nop` (expected reward `0.0`), and `harbor run -a oracle` (expected reward `1.0`).
