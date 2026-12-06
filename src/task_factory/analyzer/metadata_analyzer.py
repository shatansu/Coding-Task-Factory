"""Static repository metadata extraction from tracked project configuration files."""

from __future__ import annotations

import ast
import configparser
import tomllib
from pathlib import Path
from typing import Any

from task_factory.analyzer.models import AnalysisIssue
from task_factory.analyzer.models import RepositoryMetadata
from task_factory.analyzer.scanner import RepositoryScanResult
from task_factory.repo_verifier import inspect_pytest_config


def analyze_metadata(
    repo_dir: Path,
    scan_result: RepositoryScanResult,
    *,
    base_commit: str,
    repository_origin: str | None = None,
) -> tuple[RepositoryMetadata, tuple[AnalysisIssue, ...]]:
    """Extract packaging, dependency, layout, license, and pytest metadata."""
    warnings: list[AnalysisIssue] = []
    unavailable: list[str] = []

    package_name: str | None = None
    package_version: str | None = None
    description: str | None = None
    requires_python: str | None = None
    build_backend: str | None = None
    build_requires: list[str] = []
    dependencies: list[str] = []
    optional_dependencies: dict[str, tuple[str, ...]] = {}
    dependency_groups: dict[str, tuple[str, ...]] = {}
    license_text: str | None = None

    pyproject_raw = scan_result.text_contents.get("pyproject.toml")
    if pyproject_raw is not None:
        try:
            data = tomllib.loads(pyproject_raw)
        except tomllib.TOMLDecodeError as exc:
            warnings.append(
                AnalysisIssue(
                    severity="warning",
                    code="PYPROJECT_PARSE_ERROR",
                    message=f"Failed to parse root pyproject.toml: {exc}",
                    path="pyproject.toml",
                )
            )
            data = {}

        project = data.get("project", {})
        if isinstance(project, dict):
            package_name = _opt_str(project.get("name"))
            package_version = _opt_str(project.get("version"))
            description = _opt_str(project.get("description"))
            requires_python = _opt_str(project.get("requires-python"))
            dependencies = _str_list(project.get("dependencies"))
            optional_dependencies = _str_mapping(project.get("optional-dependencies"))
            license_text = _extract_pyproject_license(project.get("license"))

        build_sys = data.get("build-system", {})
        if isinstance(build_sys, dict):
            build_backend = _opt_str(build_sys.get("build-backend"))
            build_requires = _str_list(build_sys.get("requires"))

        raw_groups = data.get("dependency-groups", {})
        if isinstance(raw_groups, dict):
            dependency_groups = _str_mapping(raw_groups)
    else:
        unavailable.append("pyproject.toml")

    # Static fallback to setup.cfg / setup.py when pyproject.toml omitted metadata
    setup_cfg_raw = scan_result.text_contents.get("setup.cfg")
    if setup_cfg_raw is not None:
        cfg_meta = _parse_setup_cfg(setup_cfg_raw)
        package_name = package_name or cfg_meta.get("name")
        package_version = package_version or cfg_meta.get("version")
        description = description or cfg_meta.get("description")
        requires_python = requires_python or cfg_meta.get("python_requires")
        license_text = license_text or cfg_meta.get("license")
        if not dependencies and cfg_meta.get("install_requires"):
            dependencies = list(cfg_meta["install_requires"])

    setup_py_raw = scan_result.text_contents.get("setup.py")
    if setup_py_raw is not None:
        py_meta = _parse_setup_py_static(setup_py_raw)
        package_name = package_name or py_meta.get("name")
        package_version = package_version or py_meta.get("version")
        description = description or py_meta.get("description")
        requires_python = requires_python or py_meta.get("python_requires")
        license_text = license_text or py_meta.get("license")
        if not dependencies and py_meta.get("install_requires"):
            dependencies = list(py_meta["install_requires"])

    license_files = tuple(
        sorted(
            f.path
            for f in scan_result.files
            if "/" not in f.path and f.path.lower().startswith("license")
        )
    )
    if not license_text and license_files:
        first_lic = scan_result.text_contents.get(license_files[0], "")
        first_line = next((ln.strip() for ln in first_lic.splitlines() if ln.strip()), None)
        if first_line:
            license_text = first_line[:120]

    pytest_snapshot = inspect_pytest_config(repo_dir)
    if pytest_snapshot is not None:
        pytest_dict = pytest_snapshot.to_dict()
        pytest_dict["config_file"] = _to_repo_relative_posix(pytest_snapshot.config_file, repo_dir)
    else:
        pytest_dict = _fallback_ini_pytest(scan_result)

    if package_name is None:
        unavailable.append("package_name")
    if package_version is None:
        unavailable.append("package_version")
    if requires_python is None:
        unavailable.append("requires_python")
    if build_backend is None:
        unavailable.append("build_backend")
    if license_text is None:
        unavailable.append("license")
    if pytest_dict is None:
        unavailable.append("pytest_config")
    if not repository_origin:
        unavailable.append("repository_origin")

    metadata = RepositoryMetadata(
        package_name=package_name,
        package_version=package_version,
        description=description,
        requires_python=requires_python,
        build_backend=build_backend,
        build_requires=tuple(build_requires),
        dependencies=tuple(dependencies),
        optional_dependencies=optional_dependencies,
        dependency_groups=dependency_groups,
        license_text=license_text,
        license_files=license_files,
        pytest_config=pytest_dict,
        repository_commit=base_commit,
        repository_origin=repository_origin,
        project_layout=scan_result.project_layout,
        source_roots=scan_result.source_roots,
        package_names=scan_result.package_names,
        unavailable_fields=tuple(sorted(dict.fromkeys(unavailable))),
    )
    return metadata, tuple(warnings)


def _to_repo_relative_posix(path: Path, repo_dir: Path) -> str:
    resolved_repo = repo_dir.expanduser().resolve()
    resolved_path = path.expanduser().resolve()
    try:
        return resolved_path.relative_to(resolved_repo).as_posix()
    except ValueError:
        return path.name


def _opt_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _str_mapping(value: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, tuple[str, ...]] = {}
    for key, val in sorted(value.items(), key=lambda item: str(item[0])):
        if isinstance(val, list):
            items = tuple(item.strip() for item in val if isinstance(item, str) and item.strip())
            result[str(key)] = items
    return result


def _extract_pyproject_license(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, dict):
        return _opt_str(value.get("text")) or _opt_str(value.get("file"))
    return None


def _parse_setup_cfg(raw: str) -> dict[str, Any]:
    parser = configparser.ConfigParser()
    try:
        parser.read_string(raw)
    except configparser.Error:
        return {}
    out: dict[str, Any] = {}
    if parser.has_section("metadata"):
        for key in ("name", "version", "description", "license"):
            if parser.has_option("metadata", key):
                val = parser.get("metadata", key).strip()
                if val:
                    out[key] = val
    if parser.has_section("options"):
        if parser.has_option("options", "python_requires"):
            out["python_requires"] = parser.get("options", "python_requires").strip()
        if parser.has_option("options", "install_requires"):
            lines = [
                ln.strip()
                for ln in parser.get("options", "install_requires").splitlines()
                if ln.strip()
            ]
            out["install_requires"] = lines
    return out


def _parse_setup_py_static(raw: str) -> dict[str, Any]:
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        return {}
    out: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            )
            if func_name != "setup":
                continue
            for kw in node.keywords:
                if kw.arg in {"name", "version", "description", "license", "python_requires"}:
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        out[kw.arg] = kw.value.value
                elif kw.arg == "install_requires" and isinstance(kw.value, (ast.List, ast.Tuple)):
                    deps: list[str] = []
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            deps.append(elt.value)
                    out["install_requires"] = deps
    return out


def _fallback_ini_pytest(scan_result: RepositoryScanResult) -> dict[str, Any] | None:
    for cfg_name in ("pytest.ini", "tox.ini", "setup.cfg"):
        raw = scan_result.text_contents.get(cfg_name)
        if raw is None:
            continue
        parser = configparser.ConfigParser()
        try:
            parser.read_string(raw)
        except configparser.Error:
            continue
        section = "pytest" if parser.has_section("pytest") else (
            "tool:pytest" if parser.has_section("tool:pytest") else None
        )
        if section is None:
            continue
        return {
            "config_file": cfg_name,
            "testpaths": parser.get(section, "testpaths", fallback="").split(),
            "addopts": parser.get(section, "addopts", fallback="").split(),
            "markers": [
                ln.strip()
                for ln in parser.get(section, "markers", fallback="").splitlines()
                if ln.strip()
            ],
            "filterwarnings": [
                ln.strip()
                for ln in parser.get(section, "filterwarnings", fallback="").splitlines()
                if ln.strip()
            ],
            "deselects_stress_by_default": "not stress" in parser.get(section, "addopts", fallback=""),
        }
    return None
