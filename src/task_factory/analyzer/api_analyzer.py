"""Static public API surface analyzer distinguishing explicit vs inferred exports."""

from __future__ import annotations

from task_factory.analyzer.ast_analyzer import AstAnalysisResult
from task_factory.analyzer.models import DocumentationInventory
from task_factory.analyzer.models import ModuleAnalysis
from task_factory.analyzer.models import PublicApiEntry
from task_factory.analyzer.models import PublicApiInventory
from task_factory.analyzer.models import SymbolInfo


def analyze_public_api(
    ast_result: AstAnalysisResult,
    documentation: DocumentationInventory,
) -> PublicApiInventory:
    """Identify explicit exports (`__all__`, package re-exports) vs inferred public APIs."""
    modules_by_name = {m.module_name: m for m in ast_result.modules}

    # Index symbols per `(module_name, qualified_name)` and `(module_name, name)`
    symbols_by_mod_qual: dict[tuple[str, str], SymbolInfo] = {}
    symbols_by_mod_name: dict[tuple[str, str], SymbolInfo] = {}
    for sym in ast_result.symbols:
        symbols_by_mod_qual[(sym.module_name, sym.qualified_name)] = sym
        if not sym.is_nested and sym.parent_symbol is None:
            symbols_by_mod_name[(sym.module_name, sym.name)] = sym

    doc_refs_by_name = _index_doc_references(documentation)
    unresolved_dynamic: set[str] = set()

    # Keyed by `(origin_module, origin_qual_name)` to aggregate exports/evidence cleanly.
    merged: dict[tuple[str, str], dict[str, object]] = {}

    def register_entry(
        *,
        name: str,
        qualified_name: str,
        module_name: str,
        source_path: str,
        symbol_kind: str,
        exposure_type: str,
        is_explicit: bool,
        exported_from: str | None,
        evidence_item: str,
    ) -> None:
        key = (module_name, qualified_name)
        doc_hits = sorted(
            doc_refs_by_name.get(name, set())
            | doc_refs_by_name.get(qualified_name, set())
            | doc_refs_by_name.get(f"{module_name}.{qualified_name}", set())
        )
        if key not in merged:
            merged[key] = {
                "name": name,
                "qualified_name": qualified_name,
                "module_name": module_name,
                "source_path": source_path,
                "symbol_kind": symbol_kind,
                "exposure_type": exposure_type,
                "is_explicitly_exported": is_explicit,
                "exported_from": {exported_from} if exported_from else set(),
                "doc_references": set(doc_hits),
                "evidence": {evidence_item},
            }
            return

        rec = merged[key]
        # Explicit exports take precedence over inferred exposure_type.
        if is_explicit and not rec["is_explicitly_exported"]:
            rec["exposure_type"] = exposure_type
            rec["is_explicitly_exported"] = True
        if exported_from:
            cast_exp = rec["exported_from"]
            assert isinstance(cast_exp, set)
            cast_exp.add(exported_from)
        cast_ev = rec["evidence"]
        assert isinstance(cast_ev, set)
        cast_ev.add(evidence_item)
        cast_docs = rec["doc_references"]
        assert isinstance(cast_docs, set)
        cast_docs.update(doc_hits)

    # 1. Explicit `__all__` exports
    for mod in ast_result.modules:
        if mod.all_exports_dynamic:
            unresolved_dynamic.add(f"{mod.module_name}:dynamic___all__")
        if mod.all_exports is None:
            continue
        for export_name in mod.all_exports:
            sym = symbols_by_mod_name.get((mod.module_name, export_name))
            if sym is not None:
                register_entry(
                    name=export_name,
                    qualified_name=sym.qualified_name,
                    module_name=sym.module_name,
                    source_path=sym.path,
                    symbol_kind=sym.kind,
                    exposure_type="explicit_all",
                    is_explicit=True,
                    exported_from=mod.module_name,
                    evidence_item=f"__all__:{mod.module_name}",
                )
            else:
                target = _resolve_reexport_in_module(mod, export_name, modules_by_name)
                if target is not None:
                    t_mod, t_name = target
                    t_sym = symbols_by_mod_name.get((t_mod, t_name))
                    register_entry(
                        name=export_name,
                        qualified_name=t_sym.qualified_name if t_sym else t_name,
                        module_name=t_mod,
                        source_path=t_sym.path if t_sym else modules_by_name[t_mod].path,
                        symbol_kind=t_sym.kind if t_sym else "reexport",
                        exposure_type="explicit_all",
                        is_explicit=True,
                        exported_from=mod.module_name,
                        evidence_item=f"__all__:{mod.module_name}",
                    )
                else:
                    # Module constant/alias listed in `__all__`
                    register_entry(
                        name=export_name,
                        qualified_name=export_name,
                        module_name=mod.module_name,
                        source_path=mod.path,
                        symbol_kind="unknown",
                        exposure_type="explicit_all",
                        is_explicit=True,
                        exported_from=mod.module_name,
                        evidence_item=f"__all__:{mod.module_name}",
                    )

    # 2. Package-level re-exports inside `__init__.py`
    for mod in ast_result.modules:
        if not mod.is_package_init or mod.syntax_error is not None:
            continue
        for imp in mod.imports:
            if imp.is_type_checking_only:
                continue
            target_mod = _resolve_import_module(mod, imp.module, imp.level, modules_by_name)
            if target_mod is None:
                continue
            for raw_name in imp.names:
                if raw_name == "*":
                    unresolved_dynamic.add(f"{mod.module_name}:star_import:{target_mod}")
                    continue
                exported_name = imp.aliases.get(raw_name, raw_name)
                # Explicit public re-export (`from .x import Y as Y`, or non-underscore import in __init__.py)
                if exported_name.startswith("_"):
                    continue
                t_sym = symbols_by_mod_name.get((target_mod, raw_name))
                is_pep484_reexport = imp.aliases.get(raw_name) == raw_name
                evidence_tag = (
                    f"explicit_reexport:{mod.module_name}"
                    if is_pep484_reexport
                    else f"package_init_import:{mod.module_name}"
                )
                register_entry(
                    name=exported_name,
                    qualified_name=t_sym.qualified_name if t_sym else raw_name,
                    module_name=target_mod,
                    source_path=t_sym.path if t_sym else modules_by_name[target_mod].path,
                    symbol_kind=t_sym.kind if t_sym else "reexport",
                    exposure_type="package_reexport",
                    is_explicit=True,
                    exported_from=mod.module_name,
                    evidence_item=evidence_tag,
                )

    # 3. Inferred public definitions (top-level public classes/functions & public methods)
    for sym in ast_result.symbols:
        if sym.visibility != "public" or sym.is_nested:
            continue
        if _is_private_module(sym.module_name):
            continue
        if sym.kind in {"method", "async_method"}:
            # Only infer methods whose parent class is public.
            if sym.parent_symbol is None:
                continue
            parent_sym = symbols_by_mod_qual.get((sym.module_name, sym.parent_symbol))
            if parent_sym is None or parent_sym.visibility != "public":
                continue

        register_entry(
            name=sym.name,
            qualified_name=sym.qualified_name,
            module_name=sym.module_name,
            source_path=sym.path,
            symbol_kind=sym.kind,
            exposure_type="public_definition",
            is_explicit=False,
            exported_from=None,
            evidence_item=f"public_{sym.kind}:{sym.module_name}",
        )

    entries: list[PublicApiEntry] = []
    explicit_names: list[str] = []
    inferred_names: list[str] = []

    for key in sorted(merged):
        rec = merged[key]
        entry = PublicApiEntry(
            name=str(rec["name"]),
            qualified_name=str(rec["qualified_name"]),
            module_name=str(rec["module_name"]),
            source_path=str(rec["source_path"]),
            symbol_kind=rec["symbol_kind"],  # type: ignore[arg-type]
            exposure_type=rec["exposure_type"],  # type: ignore[arg-type]
            is_explicitly_exported=bool(rec["is_explicitly_exported"]),
            exported_from=tuple(sorted(rec["exported_from"])),  # type: ignore[arg-type]
            doc_references=tuple(sorted(rec["doc_references"])),  # type: ignore[arg-type]
            evidence=tuple(sorted(rec["evidence"])),  # type: ignore[arg-type]
        )
        entries.append(entry)
        fq = f"{entry.module_name}.{entry.qualified_name}"
        if entry.is_explicitly_exported:
            explicit_names.append(fq)
        else:
            inferred_names.append(fq)

    return PublicApiInventory(
        entries=tuple(entries),
        explicit_exports=tuple(sorted(dict.fromkeys(explicit_names))),
        inferred_public_apis=tuple(sorted(dict.fromkeys(inferred_names))),
        unresolved_dynamic_exports=tuple(sorted(unresolved_dynamic)),
    )


def _index_doc_references(documentation: DocumentationInventory) -> dict[str, set[str]]:
    refs: dict[str, set[str]] = {}
    for doc in documentation.documents:
        for ref in doc.api_references:
            refs.setdefault(ref, set()).add(doc.path)
            if "." in ref:
                refs.setdefault(ref.rsplit(".", 1)[-1], set()).add(doc.path)
        for sym in doc.referenced_symbols:
            refs.setdefault(sym, set()).add(doc.path)
    return refs


def _resolve_import_module(
    mod: ModuleAnalysis,
    imp_module: str | None,
    level: int,
    modules_by_name: dict[str, ModuleAnalysis],
) -> str | None:
    if level > 0:
        parts = mod.module_name.split(".")
        pkg_parts = parts if mod.is_package_init else parts[:-1]
        up = level - 1
        if up > len(pkg_parts) or not pkg_parts:
            return None
        anchor = ".".join(pkg_parts[: len(pkg_parts) - up])
        target = f"{anchor}.{imp_module}" if imp_module else anchor
        return target if target in modules_by_name else None
    if imp_module and imp_module in modules_by_name:
        return imp_module
    return None


def _resolve_reexport_in_module(
    mod: ModuleAnalysis,
    export_name: str,
    modules_by_name: dict[str, ModuleAnalysis],
) -> tuple[str, str] | None:
    for imp in mod.imports:
        target_mod = _resolve_import_module(mod, imp.module, imp.level, modules_by_name)
        if target_mod is None:
            continue
        for raw_name in imp.names:
            bound = imp.aliases.get(raw_name, raw_name)
            if bound == export_name:
                return target_mod, raw_name
    return None


def _is_private_module(module_name: str) -> bool:
    return any(part.startswith("_") for part in module_name.split("."))
