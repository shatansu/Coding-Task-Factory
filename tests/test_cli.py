"""Unit tests for the `task-factory` CLI entry point."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Literal

from task_factory.cli import main
from task_factory.command_runner import CommandResult
from tests.conftest import FakeCommandRunner
from tests.conftest import GitRepoHandle


def test_cli_config_validate_and_show_json(
    temp_git_repo: GitRepoHandle,
    tmp_path: Path,
) -> None:
    out = io.StringIO()
    err = io.StringIO()
    code = main(
        [
            "--repo-path",
            str(temp_git_repo.path),
            "--json",
            "config",
            "validate",
        ],
        stdout=out,
        stderr=err,
    )
    assert code == 0
    validate_payload = json.loads(out.getvalue())
    assert validate_payload["ok"] is True

    show_out = io.StringIO()
    code_show = main(
        ["config", "show", "--json", "--repo-path", str(temp_git_repo.path)],
        stdout=show_out,
        stderr=io.StringIO(),
    )
    assert code_show == 0
    shown = json.loads(show_out.getvalue())
    assert shown["repository"]["path"] == str(temp_git_repo.path.resolve())


def test_cli_verify_repo_pass_and_fail(temp_git_repo: GitRepoHandle) -> None:
    out = io.StringIO()
    code = main(
        [
            "verify-repo",
            "--repo-path",
            str(temp_git_repo.path),
            "--expected-commit",
            temp_git_repo.head_commit,
            "--expected-version",
            "8.5.1",
            "--json",
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert code == 0
    payload = json.loads(out.getvalue())
    assert payload["ok"] is True
    assert payload["pytest_config"]["deselects_stress_by_default"] is True

    bad_out = io.StringIO()
    bad_code = main(
        [
            "verify-repo",
            "--repo-path",
            str(temp_git_repo.path),
            "--expected-commit",
            "0" * 40,
            "--json",
        ],
        stdout=bad_out,
        stderr=io.StringIO(),
    )
    assert bad_code == 3
    assert json.loads(bad_out.getvalue())["ok"] is False


def test_cli_verify_env_and_doctor_with_fake_runner(temp_git_repo: GitRepoHandle) -> None:
    def handler(cmd: tuple[str, ...], backend: Literal["local", "wsl"]) -> CommandResult:
        joined = " ".join(cmd)
        if backend == "local":
            if cmd == ("git", "--version"):
                return CommandResult(cmd, 0, "git version 2.51.2\n", "", 1.0, "local")
            if cmd == ("wsl", "-l", "-q"):
                return CommandResult(cmd, 0, "Ubuntu\n", "", 1.0, "local")
        else:
            if cmd == ("uname", "-m"):
                return CommandResult(cmd, 0, "x86_64\n", "", 1.0, "wsl")
            if "python3 --version" in joined:
                return CommandResult(cmd, 0, "/usr/bin/python3\nPython 3.14.4\n", "", 1.0, "wsl")
            if "git --version" in joined:
                return CommandResult(cmd, 0, "/usr/bin/git\ngit version 2.53.0\n", "", 1.0, "wsl")
            if "docker --version" in joined:
                return CommandResult(cmd, 0, "/usr/bin/docker\nDocker version 29.10.1\n", "", 1.0, "wsl")
            if cmd[:2] == ("docker", "info"):
                return CommandResult(cmd, 0, "29.10.1\n", "", 1.0, "wsl")
            if cmd == ("/home/user/venv/bin/harbor", "--version"):
                return CommandResult(cmd, 0, "0.25.0\n", "", 1.0, "wsl")
            if "venv/bin/harbor" in joined:
                return CommandResult(cmd, 0, "FALLBACK:/home/user/venv/bin/harbor\n", "", 1.0, "wsl")
            if "less" in cmd:
                return CommandResult(cmd, 0, "/usr/bin/less\n", "", 1.0, "wsl")
        return CommandResult(cmd, 1, "", "unexpected", 1.0, backend)

    class DoctorTestRunner(FakeCommandRunner):
        def run_local(self, args, *, cwd=None, timeout=120, check=False, env=None):
            if tuple(args)[:2] == ("git", "-C"):
                # Execute real local git against tmp_path git repo
                from task_factory.command_runner import CommandRunner

                return CommandRunner.run_local(self, args, cwd=cwd, timeout=timeout, check=check, env=env)
            return super().run_local(args, cwd=cwd, timeout=timeout, check=check, env=env)

    runner = DoctorTestRunner(host_is_windows=True, handler=handler)

    env_out = io.StringIO()
    env_code = main(
        ["verify-env", "--json"],
        stdout=env_out,
        stderr=io.StringIO(),
        runner=runner,
    )
    assert env_code == 0
    assert json.loads(env_out.getvalue())["ok"] is True

    doc_out = io.StringIO()
    doc_code = main(
        [
            "doctor",
            "--repo-path",
            str(temp_git_repo.path),
            "--expected-commit",
            temp_git_repo.head_commit,
            "--json",
        ],
        stdout=doc_out,
        stderr=io.StringIO(),
        runner=runner,
    )
    assert doc_code == 0
    doc_payload = json.loads(doc_out.getvalue())
    assert doc_payload["ok"] is True
    assert doc_payload["repository"]["ok"] is True
    assert doc_payload["environment"]["ok"] is True


def test_cli_returns_structured_error_for_missing_config_file(tmp_path: Path) -> None:
    out = io.StringIO()
    err = io.StringIO()
    code = main(
        ["--config", str(tmp_path / "missing.toml"), "--json", "config", "validate"],
        stdout=out,
        stderr=err,
    )
    assert code == 2
    payload = json.loads(out.getvalue())
    assert payload["ok"] is False
    assert payload["error"]["code"] == "CONFIG_FILE_MISSING"
