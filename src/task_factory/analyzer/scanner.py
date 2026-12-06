"""Git-tracked repository file scanner with binary, symlink, and exclusion handling."""

from __future__ import annotations

import fnmatch
import hashlib
from dataclasses import dataclass
from pathlib import Path

from task_factory.analyzer.models import AnalysisIssue
from task_factory.analyzer.models import FileCategory
from task_factory.analyzer.models import ProjectLayout
from task_factory.analyzer.models import TrackedFileInfo
from task_factory.command_runner import CommandRunner
from task_factory.errors import AnalysisError

_EXCLUDED_SEGMENTS = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".venv",
        "venv",
        "env",
        "dist",
        "build",
    }
)

_BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".ico",
        ".webp",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".whl",
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".bin",
        ".woff",
        ".woff2",
        ".ttf",
    }
)

_LANGUAGE_BY_EXT = {
    ".py": "python",
    ".pyi": "python",
    ".md": "markdown",
    ".rst": "rst",
    ".txt": "text",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".ini": "ini",
    ".cfg": "ini",
    ".sh": "shell",
    ".ps1": "powershell",
}

_NON_PACKAGE_ROOT_DIRS = frozenset(
    {
        "tests",
        "test",
        "docs",
        "doc",
        "examples",
        "example",
        "scripts",
        "script",
        "benchmarks",
        "benchmark",
        ".github",
        ".devcontainer",
    }
)

_ROOT_CONFIG_STEMS = frozenset(
    {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "tox.ini",
        "noxfile.py",
        "uv.lock",
        "poetry.lock",
        "requirements.txt",
    }
)


@dataclass(frozen=True)
class RepositoryScanResult:
    """Output of scanning all Git-tracked files in a verified repository root."""

    files: tuple[TrackedFileInfo, ...]
    text_contents: dict[str, str]
    source_roots: tuple[str, ...]
    package_names: tuple[str, ...]
    project_layout: ProjectLayout
    warnings: tuple[AnalysisIssue, ...]


def discover_python_layout(
    tracked_paths: list[str],
) -> tuple[tuple[str, ...], tuple[str, ...], ProjectLayout]:
    """Infer Python source roots, package names, and layout from tracked paths."""
    src_packages: set[str] = set()
    root_packages: set[str] = set()
    src_root_modules = False
    flat_root_modules = False

    for rel in tracked_paths:
        parts = rel.split("/")
        if len(parts) >= 3 and parts[0] == "src" and parts[2] == "__init__.py":
            src_packages.add(parts[1])
        elif len(parts) == 2 and parts[0] == "src" and parts[1].endswith((".py", ".pyi")):
            src_root_modules = True
        elif (
            len(parts) >= 2
            and parts[1] == "__init__.py"
            and parts[0] not in _NON_PACKAGE_ROOT_DIRS
            and not parts[0].startswith(".")
        ):
            root_packages.add(parts[0])
        elif (
            len(parts) == 1
            and parts[0].endswith((".py", ".pyi"))
            and parts[0] not in _ROOT_CONFIG_STEMS
            and not parts[0].startswith(("test_", "setup"))
            and not parts[0].endswith("_test.py")
            and parts[0] != "conftest.py"
        ):
            flat_root_modules = True

    source_roots: list[str] = []
    if src_packages or src_root_modules:
        source_roots.append("src")
    if root_packages or flat_root_modules:
        source_roots.append(".")

    if src_packages or src_root_modules:
        layout: ProjectLayout = (
            "mixed" if (root_packages or flat_root_modules) else "src_layout"
        )
    elif root_packages or flat_root_modules:
        layout = "flat_layout"
    else:
        layout = "unknown"

    package_names = tuple(sorted(src_packages | root_packages))
    return tuple(source_roots), package_names, layout


def scan_repository(
    repo_dir: Path,
    *,
    max_file_size_bytes: int = 1_048_576,
    exclude_globs: tuple[str, ...] = (),
    runner: CommandRunner | None = None,
) -> RepositoryScanResult:
    """Enumerate and classify Git-tracked files deterministically without modifying `repo_dir`."""
    resolved_root = repo_dir.expanduser().resolve()
    cmd_runner = runner or CommandRunner()

    ls_res = cmd_runner.run_local(
        ["git", "-C", str(resolved_root), "ls-files", "-z"],
        timeout=60,
    )
    if not ls_res.succeeded:
        raise AnalysisError(
            f"Failed to enumerate Git-tracked files in {resolved_root}: "
            f"{ls_res.stderr.strip() or ls_res.stdout.strip()}",
            code="SCAN_GIT_LS_FAILED",
            details={"repo_dir": str(resolved_root)},
        )

    raw_entries = [entry.replace("\\", "/") for entry in ls_res.stdout.split("\x00") if entry]
    tracked_paths = sorted(dict.fromkeys(raw_entries))
    source_roots, package_names, project_layout = discover_python_layout(tracked_paths)

    files: list[TrackedFileInfo] = []
    text_contents: dict[str, str] = {}
    warnings: list[AnalysisIssue] = []

    for rel in tracked_paths:
        abs_path = resolved_root / rel
        category = _classify_file(rel, source_roots=source_roots, package_names=package_names)
        language = _detect_language(rel)

        if _has_excluded_segment(rel) or _matches_globs(rel, exclude_globs):
            size = abs_path.stat().st_size if abs_path.exists() and not abs_path.is_symlink() else 0
            files.append(
                TrackedFileInfo(
                    path=rel,
                    category=category,
                    language=language,
                    size_bytes=size,
                    line_count=None,
                    is_binary=False,
                    skipped_reason="excluded",
                )
            )
            continue

        if abs_path.is_symlink():
            warnings.append(
                AnalysisIssue(
                    severity="warning",
                    code="SYMLINK_SKIPPED",
                    message="Skipped symlinked tracked file for safety.",
                    path=rel,
                )
            )
            files.append(
                TrackedFileInfo(
                    path=rel,
                    category=category,
                    language=language,
                    size_bytes=0,
                    line_count=None,
                    is_binary=False,
                    skipped_reason="symlink",
                )
            )
            continue

        if not _is_within_root(resolved_root, abs_path) or not abs_path.is_file():
            warnings.append(
                AnalysisIssue(
                    severity="warning",
                    code="INVALID_TRACKED_PATH",
                    message="Tracked path is missing or resolves outside repository root.",
                    path=rel,
                )
            )
            files.append(
                TrackedFileInfo(
                    path=rel,
                    category=category,
                    language=language,
                    size_bytes=0,
                    line_count=None,
                    is_binary=False,
                    skipped_reason="missing_or_outside_root",
                )
            )
            continue

        size_bytes = abs_path.stat().st_size
        if size_bytes > max_file_size_bytes:
            warnings.append(
                AnalysisIssue(
                    severity="warning",
                    code="FILE_EXCEEDS_SIZE_LIMIT",
                    message=(
                        f"File size ({size_bytes} bytes) exceeds limit "
                        f"({max_file_size_bytes} bytes); content skipped."
                    ),
                    path=rel,
                )
            )
            files.append(
                TrackedFileInfo(
                    path=rel,
                    category=category,
                    language=language,
                    size_bytes=size_bytes,
                    line_count=None,
                    is_binary=False,
                    skipped_reason="exceeds_max_size",
                )
            )
            continue

        is_binary, text, binary_reason = _read_text_or_binary(rel, abs_path)
        if is_binary or text is None:
            files.append(
                TrackedFileInfo(
                    path=rel,
                    category="asset" if category == "other" else category,
                    language=None,
                    size_bytes=size_bytes,
                    line_count=None,
                    is_binary=True,
                    skipped_reason=binary_reason or "binary",
                )
            )
            continue

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        line_count = len(text.splitlines())
        text_contents[rel] = text
        files.append(
            TrackedFileInfo(
                path=rel,
                category=category,
                language=language,
                size_bytes=size_bytes,
                line_count=line_count,
                is_binary=False,
                skipped_reason=None,
                sha256=digest,
            )
        )

    return RepositoryScanResult(
        files=tuple(files),
        text_contents=text_contents,
        source_roots=source_roots,
        package_names=package_names,
        project_layout=project_layout,
        warnings=tuple(warnings),
    )


def _has_excluded_segment(rel: str) -> bool:
    parts = rel.split("/")
    return any(part in _EXCLUDED_SEGMENTS or part.endswith(".egg-info") for part in parts[:-1])


def _matches_globs(rel: str, globs: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(rel, pattern) for pattern in globs)


def _is_within_root(root: Path, candidate: Path) -> bool:
    try:
        resolved = candidate.resolve()
        return resolved.is_relative_to(root)
    except OSError:
        return False


def _detect_language(rel: str) -> str | None:
    name = Path(rel).name
    if name.upper().startswith(("README", "CHANGES", "CHANGELOG", "LICENSE")):
        suffix = Path(rel).suffix.lower()
        return _LANGUAGE_BY_EXT.get(suffix, "text")
    suffix = Path(rel).suffix.lower()
    return _LANGUAGE_BY_EXT.get(suffix)


def _classify_file(
    rel: str,
    *,
    source_roots: tuple[str, ...],
    package_names: tuple[str, ...],
) -> FileCategory:
    parts = rel.split("/")
    top = parts[0]
    filename = parts[-1]
    lower_name = filename.lower()

    if top in {".github", ".devcontainer"} or lower_name in {"tox.ini", ".gitlab-ci.yml"}:
        return "ci"

    if top in {"tests", "test"} or (
        filename.endswith(".py")
        and (
            filename.startswith("test_")
            or filename.endswith("_test.py")
            or filename == "conftest.py"
        )
    ):
        return "test"

    if top in {"examples", "example"}:
        return "example"

    if top in {"docs", "doc"}:
        return "docs"

    if (
        len(parts) == 1
        and (
            lower_name.startswith(("readme", "changes", "changelog", "contributing", "history"))
            or lower_name.endswith((".md", ".rst"))
        )
    ):
        return "docs"

    if filename in _ROOT_CONFIG_STEMS or (
        len(parts) == 1
        and (
            lower_name.startswith(".")
            or lower_name.endswith((".toml", ".yaml", ".yml", ".ini", ".cfg", ".json"))
        )
    ):
        return "config"

    if filename.endswith((".py", ".pyi")) or filename == "py.typed":
        if "src" in source_roots and top == "src":
            return "source"
        if "." in source_roots and (
            top in package_names or (len(parts) == 1 and filename not in _ROOT_CONFIG_STEMS)
        ):
            return "source"

    if lower_name.endswith(tuple(_BINARY_EXTENSIONS)):
        return "asset"

    return "other"


def _read_text_or_binary(rel: str, abs_path: Path) -> tuple[bool, str | None, str | None]:
    suffix = Path(rel).suffix.lower()
    if suffix in _BINARY_EXTENSIONS:
        return True, None, "binary_extension"

    raw = abs_path.read_bytes()
    if b"\x00" in raw[:8192]:
        return True, None, "binary_null_byte"

    try:
        return False, raw.decode("utf-8"), None
    except UnicodeDecodeError:
        return True, None, "binary_non_utf8"
