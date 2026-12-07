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

    subgraph P3["Phase 3: AI Feature Discovery Engine (Implemented)"]
        LLM["llm/\nOpenAI & Gemini Providers + Budgets"]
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
| Verification & Discovery CLI Entry Point | **Implemented (Phases 1–3)** | `src/task_factory/cli.py`, `src/task_factory/__main__.py` |
| Repository Scanner & Metadata Analyzer | **Implemented (Phase 2)** | `analyzer/scanner.py`, `analyzer/metadata_analyzer.py` |
| Python AST & Dependency Graph Analyzers | **Implemented (Phase 2)** | `analyzer/ast_analyzer.py`, `analyzer/dependency_analyzer.py` |
| Pytest Test, Doc & Public API Analyzers | **Implemented (Phase 2)** | `analyzer/test_analyzer.py`, `analyzer/documentation_analyzer.py`, `analyzer/api_analyzer.py` |
| Deterministic Profile Builder & Orchestrator | **Implemented (Phase 2)** | `analyzer/models.py`, `analyzer/profile_builder.py`, `analyzer/orchestrator.py` |
| Provider-Independent LLM Layer | **Implemented (Phase 3)** | `llm/base.py`, `llm/models.py`, `llm/openai_provider.py`, `llm/gemini_provider.py`, `llm/mock_provider.py`, `llm/factory.py` |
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

## 4. Phase 3 AI Feature Discovery & LLM Architecture

### 4.1 Provider-Independent LLM Layer (`src/task_factory/llm/`)
- `LLMProvider` enforces `LLMBudgetTracker` ceilings (`max_requests`, `max_total_tokens`), bounded exponential retries respecting `Retry-After` headers, non-retryable auth failures, strict JSON payload extraction (`extract_json_payload`), and secret redaction (`sanitize_secret_text` + redacted `__repr__`).
- `OpenAIProvider` and `GeminiProvider` default to `transport="auto"`: preferring official SDKs (`openai`, `google-genai`) when installed via optional `.[llm]` extras while transparently falling back to stdlib `urllib.request` HTTPS transport (`x-goog-api-key` header for Gemini — never `?key=` URL query strings) so zero required runtime dependencies are preserved.
- `MockLLMProvider` is restricted strictly to unit tests and requires `allow_mock=True`; `create_llm_provider()` never falls back to mocks when live API credentials are missing.

### 4.2 Grounded Context Retrieval & Prompt-Injection Isolation
- `profile_loader.py` validates `schema_version` (`2.x`), `base_commit`, refuses `"failed"` profiles unconditionally, and refuses `"partial"` profiles unless `--allow-partial-profile` / `allow_partial_profile=True` is explicitly set.
- `context_retriever.py` builds a deterministic BM25 + dependency-neighbor + public-API-weighted index strictly inside an isolated `--no-hardlinks` base-commit clone, capping character budgets and line windows.
- `prompts.py` encloses all repository code, docstrings, comments, and changelogs inside `<untrusted_repo_excerpt ...>` tags paired with explicit system instructions treating repository contents strictly as passive data.

### 4.3 Separation of Facts, Heuristics & Validation Gates
- `capability_analyzer.py` labels statically extracted subsystem groups as `provenance="deterministic_extraction"` and any optional AI extension-seam synthesis as `provenance="ai_inferred"`.
- Every candidate runs through 6 mandatory admission gates before ranking and selection:
  1. `evidence_validator.py`: verifies cited files, line bounds, modules, `definition_id`s, and `logical_symbol_id`s against the base profile and clone, performing bounded profile-only ID backfill when unambiguous.
  2. `novelty_checker.py`: inspects parameter/member signatures, tests/docs/`CHANGES.md`, optional local upstream snapshots / git refs, and optional batched LLM verification — conservatively rejecting `existing_behavior` and `uncertain_novelty`, and explicitly logging when no upstream snapshot/remote check is configured.
  3. `feasibility_checker.py`: rejects bug fixes, doc-only edits, symbol renames, test-only additions, external network/credential dependencies, and whole-repo rewrites.
  4. `testability_checker.py`: validates deterministic acceptance criteria, edge cases, and local fail-on-base/pass-on-oracle testability (explicitly documented as *predicted testability*, not executed test validation).
  5. `duplicate_detector.py`: compares lexical, behavioral, acceptance-criteria, and symbol overlaps with optional LLM semantic tie-breaking without falsely penalizing distinct capabilities inside the same module.
  6. `scorer.py` & `selector.py`: applies configurable heuristic weights (25% novelty, 20% feasibility, 20% testability, 15% practical usefulness, 10% repository relevance, 10% evaluation difficulty), requires `weighted_total >= min_quality_score`, triggers bounded regeneration rounds across underrepresented repository areas, and returns honest `insufficient_candidates` status rather than padding with rejected or duplicate proposals.

---

## 5. Target Harbor v0.25.x Validation Contract (Phases 4–5)

Each generated task in later phases will start independently from the verified base commit and emit a Harbor v0.25.x task directory containing `instruction.md`, `task.toml`, `environment/`, `solution/`, `tests/`, `tests/fail_to_pass.json`, and `tests/pass_to_pass.json`, validated via `harbor lint`, `harbor run -a nop` (expected reward `0.0`), and `harbor run -a oracle` (expected reward `1.0`).
