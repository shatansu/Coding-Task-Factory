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
    """Identify explicit exports (`__all__`, explicit re-export aliases) vs inferred APIs."""
    modules_by_name = {m.module_name: m for m in ast_result.modules}

    # Preserve EVERY definition (overloads and conditional definitions) per symbol key.
    symbols_by_mod_qual: dict[tuple[str, str], list[SymbolInfo]] = {}
    symbols_by_mod_name: dict[tuple[str, str], list[SymbolInfo]] = {}
    for sym in ast_result.symbols:
        symbols_by_mod_qual.setdefault((sym.module_name, sym.qualified_name), []).append(sym)
        if not sym.is_nested and sym.parent_symbol is None:
            symbols_by_mod_name.setdefault((sym.module_name, sym.name), []).append(sym)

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
        matching_defs: list[SymbolInfo],
    ) -> None:
        key = (module_name, qualified_name)
        doc_hits = sorted(
            doc_refs_by_name.get(name, set())
            | doc_refs_by_name.get(qualified_name, set())
            | doc_refs_by_name.get(f"{module_name}.{qualified_name}", set())
        )
        def_ids = {s.definition_id for s in matching_defs}
        logical_id = (
            matching_defs[0].logical_symbol_id
            if matching_defs
            else None
        )

        if key not in merged:
            merged[key] = {
                "name": name,
                "qualified_name": qualified_name,
                "logical_symbol_id": logical_id,
                "definition_ids": set(def_ids),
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
        cast_defs = rec["definition_ids"]
        assert isinstance(cast_defs, set)
        cast_defs.update(def_ids)
        if rec["logical_symbol_id"] is None and logical_id is not None:
            rec["logical_symbol_id"] = logical_id

        # Explicit exports take precedence over inferred exposure types.
        if is_explicit and not rec["is_explicitly_exported"]:
            rec["exposure_type"] = exposure_type
            rec["is_explicitly_exported"] = True
        elif not is_explicit and not rec["is_explicitly_exported"]:
            # Prefer inferred_package_import over plain public_definition if seen in __init__.py
            if exposure_type == "inferred_package_import":
                rec["exposure_type"] = exposure_type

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
            defs = symbols_by_mod_name.get((mod.module_name, export_name), [])
            rep = _pick_representative_def(defs)
            if rep is not None:
                register_entry(
                    name=export_name,
                    qualified_name=rep.qualified_name,
                    module_name=rep.module_name,
                    source_path=rep.path,
                    symbol_kind=rep.kind,
                    exposure_type="explicit_all",
                    is_explicit=True,
                    exported_from=mod.module_name,
                    evidence_item=f"__all__:{mod.module_name}",
                    matching_defs=defs,
                )
            else:
                target = _resolve_reexport_in_module(mod, export_name, modules_by_name)
                if target is not None:
                    t_mod, t_name = target
                    t_defs = symbols_by_mod_name.get((t_mod, t_name), [])
                    t_rep = _pick_representative_def(t_defs)
                    register_entry(
                        name=export_name,
                        qualified_name=t_rep.qualified_name if t_rep else t_name,
                        module_name=t_mod,
                        source_path=t_rep.path if t_rep else modules_by_name[t_mod].path,
                        symbol_kind=t_rep.kind if t_rep else "reexport",
                        exposure_type="explicit_all",
                        is_explicit=True,
                        exported_from=mod.module_name,
                        evidence_item=f"__all__:{mod.module_name}",
                        matching_defs=t_defs,
                    )
                else:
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
                        matching_defs=[],
                    )

    # 2. Module-level imports in `__init__.py` (explicit re-export aliases vs inferred imports)
    for mod in ast_result.modules:
        if not mod.is_package_init or mod.syntax_error is not None:
            continue
        for imp in mod.imports:
            # Ignore function-scoped imports (e.g. inside `__getattr__`) and TYPE_CHECKING blocks.
            if imp.is_type_checking_only or imp.scope != "module":
                continue
            target_mod = _resolve_import_module(mod, imp.module, imp.level, modules_by_name)
            if target_mod is None:
                continue
            for raw_name in imp.names:
                if raw_name == "*":
                    unresolved_dynamic.add(f"{mod.module_name}:star_import:{target_mod}")
                    continue
                alias_name = imp.aliases.get(raw_name)
                exported_name = alias_name if alias_name is not None else raw_name
                if exported_name.startswith("_"):
                    continue

                t_defs = symbols_by_mod_name.get((target_mod, raw_name), [])
                t_rep = _pick_representative_def(t_defs)

                # Explicit re-export ONLY when using explicit `as <public_name>` alias
                # (including PEP 484 `from .mod import X as X`).
                if alias_name is not None:
                    exposure = "package_reexport"
                    is_explicit = True
                    evidence_tag = f"explicit_reexport_alias:{mod.module_name}"
                else:
                    exposure = "inferred_package_import"
                    is_explicit = False
                    evidence_tag = f"inferred_package_import:{mod.module_name}"

                register_entry(
                    name=exported_name,
                    qualified_name=t_rep.qualified_name if t_rep else raw_name,
                    module_name=target_mod,
                    source_path=t_rep.path if t_rep else modules_by_name[target_mod].path,
                    symbol_kind=t_rep.kind if t_rep else "reexport",
                    exposure_type=exposure,
                    is_explicit=is_explicit,
                    exported_from=mod.module_name,
                    evidence_item=evidence_tag,
                    matching_defs=t_defs,
                )

    # 3. Inferred public definitions (top-level public classes/functions & public methods)
    for (mod_name, qual_name), defs in sorted(symbols_by_mod_qual.items()):
        rep = _pick_representative_def(defs)
        if rep is None or rep.visibility != "public" or rep.is_nested:
            continue
        if _is_private_module(mod_name):
            continue
        if rep.kind in {"method", "async_method"}:
            if rep.parent_symbol is None:
                continue
            parent_defs = symbols_by_mod_qual.get((mod_name, rep.parent_symbol), [])
            parent_rep = _pick_representative_def(parent_defs)
            if parent_rep is None or parent_rep.visibility != "public":
                continue

        register_entry(
            name=rep.name,
            qualified_name=qual_name,
            module_name=mod_name,
            source_path=rep.path,
            symbol_kind=rep.kind,
            exposure_type="public_definition",
            is_explicit=False,
            exported_from=None,
            evidence_item=f"public_{rep.kind}:{mod_name}",
            matching_defs=defs,
        )

    entries: list[PublicApiEntry] = []
    explicit_names: list[str] = []
    inferred_names: list[str] = []

    for key in sorted(merged):
        rec = merged[key]
        entry = PublicApiEntry(
            name=str(rec["name"]),
            qualified_name=str(rec["qualified_name"]),
            logical_symbol_id=(
                str(rec["logical_symbol_id"]) if rec["logical_symbol_id"] is not None else None
            ),
            definition_ids=tuple(sorted(rec["definition_ids"])),  # type: ignore[arg-type]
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


def _pick_representative_def(defs: list[SymbolInfo]) -> SymbolInfo | None:
    if not defs:
        return None
    for sym in defs:
        if not sym.is_overload:
            return sym
    return defs[0]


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
        if imp.scope != "module":
            continue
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
