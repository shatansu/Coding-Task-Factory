"""Static module dependency graph builder with cycle and unresolved import detection."""

from __future__ import annotations

import sys

from task_factory.analyzer.ast_analyzer import AstAnalysisResult
from task_factory.analyzer.models import DependencyGraph
from task_factory.analyzer.models import ImportKind
from task_factory.analyzer.models import ImportStatement
from task_factory.analyzer.models import ModuleAnalysis
from task_factory.analyzer.models import ModuleDependencyEdge
from task_factory.analyzer.models import ModuleDependencyNode
from task_factory.analyzer.models import UnresolvedImportRecord


def build_dependency_graph(ast_result: AstAnalysisResult) -> DependencyGraph:
    """Construct a static module dependency graph from parsed Python source modules."""
    known_modules: dict[str, ModuleAnalysis] = {
        mod.module_name: mod for mod in ast_result.modules
    }
    package_roots = {name.split(".")[0] for name in known_modules}

    edges: list[ModuleDependencyEdge] = []
    unresolved_records: list[UnresolvedImportRecord] = []

    outgoing_internal: dict[str, set[str]] = {name: set() for name in known_modules}
    incoming_internal: dict[str, set[str]] = {name: set() for name in known_modules}
    outgoing_external: dict[str, set[str]] = {name: set() for name in known_modules}
    outgoing_stdlib: dict[str, set[str]] = {name: set() for name in known_modules}
    outgoing_unresolved: dict[str, set[str]] = {name: set() for name in known_modules}

    runtime_adj: dict[str, set[str]] = {name: set() for name in known_modules}

    for mod in ast_result.modules:
        if mod.syntax_error is not None:
            continue

        for imp in mod.imports:
            resolved_targets = _resolve_import_targets(
                current_module=mod,
                imp=imp,
                known_modules=known_modules,
                package_roots=package_roots,
            )
            for target_mod, kind, names, unresolved_reason in resolved_targets:
                edge = ModuleDependencyEdge(
                    source_module=mod.module_name,
                    target_module=target_mod,
                    import_kind=kind,
                    imported_names=names,
                    is_relative=imp.is_relative,
                    is_type_checking_only=imp.is_type_checking_only,
                    line=imp.line,
                )
                edges.append(edge)

                if kind in {"internal", "relative"}:
                    if target_mod != mod.module_name:
                        outgoing_internal[mod.module_name].add(target_mod)
                        if target_mod in incoming_internal:
                            incoming_internal[target_mod].add(mod.module_name)
                        if not imp.is_type_checking_only and target_mod in runtime_adj:
                            runtime_adj[mod.module_name].add(target_mod)
                elif kind == "external":
                    outgoing_external[mod.module_name].add(target_mod.split(".")[0])
                elif kind == "stdlib":
                    outgoing_stdlib[mod.module_name].add(target_mod.split(".")[0])
                elif kind == "unresolved":
                    outgoing_unresolved[mod.module_name].add(target_mod)
                    unresolved_records.append(
                        UnresolvedImportRecord(
                            source_module=mod.module_name,
                            source_path=mod.path,
                            target=target_mod,
                            reason=unresolved_reason or "target_not_found",
                            line=imp.line,
                        )
                    )

    edges.sort(
        key=lambda e: (
            e.source_module,
            e.line,
            e.target_module,
            e.import_kind,
        )
    )
    unresolved_records.sort(key=lambda r: (r.source_module, r.line, r.target))

    nodes: list[ModuleDependencyNode] = []
    all_external: set[str] = set()
    for mod_name in sorted(known_modules):
        mod = known_modules[mod_name]
        int_out = tuple(sorted(outgoing_internal[mod_name]))
        int_in = tuple(sorted(incoming_internal[mod_name]))
        ext = tuple(sorted(outgoing_external[mod_name]))
        std = tuple(sorted(outgoing_stdlib[mod_name]))
        unres = tuple(sorted(outgoing_unresolved[mod_name]))
        all_external.update(ext)
        nodes.append(
            ModuleDependencyNode(
                module_name=mod_name,
                path=mod.path,
                internal_outgoing=int_out,
                internal_incoming=int_in,
                external_dependencies=ext,
                stdlib_dependencies=std,
                unresolved_imports=unres,
                outgoing_count=len(int_out),
                incoming_count=len(int_in),
            )
        )

    cycles = _find_strongly_connected_cycles(runtime_adj)
    return DependencyGraph(
        nodes=tuple(nodes),
        edges=tuple(edges),
        circular_dependencies=cycles,
        external_packages=tuple(sorted(all_external)),
        unresolved_imports=tuple(unresolved_records),
    )


def _resolve_import_targets(
    *,
    current_module: ModuleAnalysis,
    imp: ImportStatement,
    known_modules: dict[str, ModuleAnalysis],
    package_roots: set[str],
) -> list[tuple[str, ImportKind, tuple[str, ...], str | None]]:
    if imp.is_relative:
        return _resolve_relative_import(
            current_module=current_module,
            imp=imp,
            known_modules=known_modules,
        )

    if imp.module is None:
        results: list[tuple[str, ImportKind, tuple[str, ...], str | None]] = []
        for raw_name in imp.names:
            target, kind, reason = _classify_absolute_target(
                raw_name,
                known_modules=known_modules,
                package_roots=package_roots,
            )
            results.append((target, kind, (raw_name,), reason))
        return results

    # `from X import Y, Z`: check whether `X.Y` is a known submodule before mapping to `X`.
    submodule_hits: list[str] = []
    other_names: list[str] = []
    for name in imp.names:
        candidate_sub = f"{imp.module}.{name}"
        if name != "*" and candidate_sub in known_modules:
            submodule_hits.append(candidate_sub)
        else:
            other_names.append(name)

    resolved: list[tuple[str, ImportKind, tuple[str, ...], str | None]] = []
    for submod in submodule_hits:
        resolved.append((submod, "internal", (submod.rsplit(".", 1)[-1],), None))

    if other_names or not submodule_hits:
        target, kind, reason = _classify_absolute_target(
            imp.module,
            known_modules=known_modules,
            package_roots=package_roots,
        )
        resolved.append((target, kind, tuple(other_names) or imp.names, reason))

    return resolved


def _resolve_relative_import(
    *,
    current_module: ModuleAnalysis,
    imp: ImportStatement,
    known_modules: dict[str, ModuleAnalysis],
) -> list[tuple[str, ImportKind, tuple[str, ...], str | None]]:
    parts = current_module.module_name.split(".")
    package_parts = parts if current_module.is_package_init else parts[:-1]

    up_steps = imp.level - 1
    if up_steps > len(package_parts) or not package_parts:
        raw_target = "." * imp.level + (imp.module or "")
        return [(raw_target, "unresolved", imp.names, "relative_import_escapes_package_root")]

    anchor_parts = package_parts[: len(package_parts) - up_steps]
    anchor = ".".join(anchor_parts)
    if not anchor:
        raw_target = "." * imp.level + (imp.module or "")
        return [(raw_target, "unresolved", imp.names, "relative_import_escapes_package_root")]

    if imp.module:
        target_mod = f"{anchor}.{imp.module}"
        if target_mod in known_modules:
            return [(target_mod, "internal", imp.names, None)]
        return [(target_mod, "unresolved", imp.names, "internal_module_not_found")]

    # `from . import a, b`
    resolved: list[tuple[str, ImportKind, tuple[str, ...], str | None]] = []
    anchor_names: list[str] = []
    for name in imp.names:
        sub_target = f"{anchor}.{name}"
        if name != "*" and sub_target in known_modules:
            resolved.append((sub_target, "internal", (name,), None))
        else:
            anchor_names.append(name)

    if anchor_names:
        if anchor in known_modules:
            resolved.append((anchor, "internal", tuple(anchor_names), None))
        else:
            resolved.append(
                (anchor, "unresolved", tuple(anchor_names), "internal_package_not_found")
            )
    return resolved


def _classify_absolute_target(
    target: str,
    *,
    known_modules: dict[str, ModuleAnalysis],
    package_roots: set[str],
) -> tuple[str, ImportKind, str | None]:
    if target in known_modules:
        return target, "internal", None

    parts = target.split(".")
    for idx in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:idx])
        if prefix in known_modules:
            if idx == len(parts):
                return prefix, "internal", None
            # Target shares a known internal package prefix (e.g. missing submodule)
            if parts[0] in package_roots:
                return target, "unresolved", "internal_submodule_not_found"

    top = parts[0]
    if top in package_roots:
        return target, "unresolved", "internal_module_not_found"
    if top in sys.stdlib_module_names:
        return target, "stdlib", None
    return target, "external", None


def _find_strongly_connected_cycles(adj: dict[str, set[str]]) -> tuple[tuple[str, ...], ...]:
    """Find non-trivial strongly connected components via Tarjan's algorithm."""
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[tuple[str, ...]] = []

    def strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in sorted(adj.get(node, ())):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])

        if lowlink[node] == indices[node]:
            component: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                component.append(w)
                if w == node:
                    break
            if len(component) > 1 or (len(component) == 1 and component[0] in adj.get(component[0], ())):
                sccs.append(tuple(sorted(component)))

    for node in sorted(adj):
        if node not in indices:
            strongconnect(node)

    sccs.sort()
    return tuple(sccs)
