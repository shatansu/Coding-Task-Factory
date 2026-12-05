# Architecture — Coding Task Factory

This document defines the overall system architecture for the Innodata AI Hackathon (Track 1) Coding Task Factory, clearly separating **Phase 1 (Implemented)** from **Phases 2+ (Planned)**.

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
        CLI["cli.py\nVerification Commands"]
    end

    subgraph P2["Phases 2+: Automated Pipeline (Planned)"]
        ANA["Repository Analyzer"]
        DISC["Feature Discovery Engine"]
        GEN["Task Generation Engine"]
        TST["Test Generation Engine"]
        SOL["Reference Solution Engine"]
        PKG["Harbor Package Builder"]
        VAL["NOP / Oracle Validator"]
        REP["Automated Repair & Mutation"]
        EXP["Reporting & Export"]
    end

    CFG --> REPO
    CFG --> ENV
    CFG --> WS
    CMD --> REPO
    CMD --> ENV
    CMD --> WS
    CLI --> CFG
    CLI --> REPO
    CLI --> ENV
    LOG --> CLI

    REPO -.-> ANA
    WS -.-> SOL
    ENV -.-> VAL
    ANA -.-> DISC -.-> GEN -.-> TST -.-> SOL -.-> PKG -.-> VAL -.-> REP -.-> EXP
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
| Verification CLI Entry Point | **Implemented (Phase 1)** | `src/task_factory/cli.py`, `src/task_factory/__main__.py` |
| Repository Analyzer & Feature Discovery | Planned (Phase 2) | — |
| Task, Test & Reference Solution Engines | Planned (Phase 2–3) | — |
| Harbor v0.25.x Builder, NOP/Oracle Validator | Planned (Phase 3–4) | — |
| Automated Repair, Mutation Testing & Export | Planned (Phase 4–5) | — |

---

## 2. Phase 1 Design Principles

### 2.1 Zero Runtime Dependencies & Strict Typing
- All Phase 1 modules use Python `>=3.11` standard library features (`dataclasses`, `tomllib`, `argparse`, `logging`, `subprocess`, `pathlib`, `typing`).
- Configuration dataclasses (`RepositoryConfig`, `RuntimeEnvironmentConfig`, `WorkspaceConfig`, `LoggingConfig`, `FactoryConfig`) are `frozen=True` and enforce runtime invariants in `__post_init__` (e.g., 40-char hex SHA-1 validation, strict boolean parsing, semver bounds checking, unknown-key rejection).
- `py.typed` is included for PEP 561 downstream static checking (`mypy --strict`).

### 2.2 Cross-Platform Execution Bridge (`Windows <-> Ubuntu WSL` & Native Linux)
- `CommandRunner` abstracts local host execution (`run_local`) and Linux toolchain execution (`run_linux`).
- When `execution_backend = "auto"`, Windows hosts automatically route Docker, Harbor, and Linux system checks through `wsl -d <distro> --exec` (`Ubuntu` by default), bypassing outer shell expansion and preserving `argv` verbatim, while Linux/macOS hosts execute natively.
- `windows_path_to_wsl()` deterministically converts:
  - Drive-letter paths (`D:\path\to\repo` -> `/mnt/d/path/to/repo`)
  - WSL UNC paths (`\\wsl.localhost\Ubuntu\home\...` -> `/home/...`)
  - Existing POSIX paths (`/mnt/...`)
- `WSL_UTF8=1` is injected on `wsl.exe` invocations to prevent UTF-16LE NUL-byte decoding issues when enumerating distributions (`wsl -l -q`).
- Subprocess invocations pass `stdin=subprocess.DEVNULL` and `capture_output=True` to avoid handle-inheritance failures (`WinError 6` / `WinError 50`) in restricted Windows environments.

### 2.3 Harbor 0.25.x Discovery
- Harbor `0.25.0` may reside in a user virtualenv inside Ubuntu WSL (for example `~/venv/bin/harbor`) rather than on the non-interactive default `PATH`.
- `env_checks._check_harbor()` checks `CTF_HARBOR_BIN` first; when set to `"harbor"`, it probes `command -v harbor` followed by portable `$HOME`-relative virtualenv locations (`$HOME/venv/bin/harbor`, `$HOME/.venv/bin/harbor`, `$HOME/.local/bin/harbor`), without hardcoding any username.
- Extracted versions are checked against `[harbor_min_version, harbor_max_version_exclusive)` (`[0.25.0, 0.26.0)`).

### 2.4 Read-Only Target Repository & Workspace Isolation Contract
- The baseline repository (`pallets/click` `8.5.1` at `cf19179e8e2fd54c601378cec9e0d21bb12b6fb1`) is **never** modified:
  - `verify_repository()` performs only read-only Git inspections (`rev-parse`, `describe`, `status --porcelain`) and `tomllib` reads on `pyproject.toml`.
  - `verify_repository()` explicitly checks `git rev-parse --show-toplevel` against the resolved `repository.path` to prevent nested subdirectory misconfiguration.
- `workspace.create_isolated_workspace()` creates per-task isolated clones inside a separate temporary workspace root (`CTF_WORKSPACE_ROOT` or OS temp):
  - `validate_workspace_root()` rejects any workspace root located at or inside `source_repo` before any directory is created.
  - Only `git_clone` (with `--no-hardlinks`) is supported; `directory_copy` and `git worktree` are disallowed so dirty/untracked files never transfer and `<source_repo>/.git` receives zero writes.
  - On Windows hosts where direct local `git clone` triggers MSYS2 `sh.exe` transport restrictions, `_clone_repo_readonly()` falls back cleanly to `git -C <source_repo> bundle create <temp_bundle> HEAD --all` + `git clone --no-hardlinks <temp_bundle>`.
  - Before yielding a workspace, `_checkout_and_verify_clone()` checks out detached `HEAD` at `base_commit`, validates the exact `HEAD` SHA, and asserts `git status --porcelain` is clean. Any failure removes the partial workspace directory before raising `WorkspaceError`.
  - Cleanup removes read-only `.git` object files safely across Python 3.11 (`onerror`) and Python 3.12+ (`onexc`).

### 2.5 Preserving Target Pytest Selection Configuration
Investigation of `pallets/click` (`8.5.1`, commit `cf19179e8e2fd54c601378cec9e0d21bb12b6fb1`) `pyproject.toml` confirms:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
filterwarnings = ["error"]
markers = [
    "stress: high-iteration stress tests for race conditions (deselect with '-m \"not stress\"')",
]
addopts = "-m 'not stress'"
```

- `tests/test_stream_lifecycle.py` and `tests/test_utils/test_echo_via_pager.py` define `31,000` high-iteration `@pytest.mark.stress` test cases (~52 minutes) that Click's own `addopts = "-m 'not stress'"` deselects by default, leaving the standard `~2,434 passed, 24 skipped, 1 xfailed` baseline suite.
- `repo_verifier.inspect_pytest_config()` parses and preserves `[tool.pytest.ini_options]` verbatim (`testpaths`, `addopts`, `markers`, `filterwarnings`) and sets `deselects_stress_by_default`, ensuring future phases never silently inject extra exclusions or override repository defaults.

---

## 3. Target Harbor v0.25.x Validation Contract (Phases 2–5)

Each generated feature task in later phases will start independently from the verified base commit and emit a self-contained Harbor v0.25.x task package:

```text
<task-id>/
├── instruction.md
├── task.toml
├── environment/
├── solution/
└── tests/
    ├── fail_to_pass.json
    └── pass_to_pass.json
```

Mandatory verification gates for every generated task:
1. **Static linting**: `harbor lint <task-dir>` passes with zero violations.
2. **NOP execution**: `harbor run -a nop` yields `reward = 0.0` (new feature tests in `fail_to_pass.json` fail; baseline regression tests in `pass_to_pass.json` pass).
3. **Oracle execution**: `harbor run -a oracle` applies `solution/` and yields `reward = 1.0` (both `fail_to_pass.json` and `pass_to_pass.json` tests pass).
