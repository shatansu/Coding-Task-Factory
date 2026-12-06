"""Static pytest analyzer and traceable test-to-source mapper."""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

from task_factory.analyzer.ast_analyzer import AstAnalysisResult
from task_factory.analyzer.models import AnalysisIssue
from task_factory.analyzer.models import FixtureInfo
from task_factory.analyzer.models import MappingConfidence
from task_factory.analyzer.models import MappingRelationship
from task_factory.analyzer.models import MappingScope
from task_factory.analyzer.models import ModuleAnalysis
from task_factory.analyzer.models import SymbolInfo
from task_factory.analyzer.models import TestCaseInfo
from task_factory.analyzer.models import TestFileAnalysis
from task_factory.analyzer.models import TestInventory
from task_factory.analyzer.models import TestToSourceMapping
from task_factory.analyzer.scanner import RepositoryScanResult

_TEST_STEM_RE = re.compile(r"^(?:test_(.+)|(.+)_test)$")


def analyze_tests(
    scan_result: RepositoryScanResult,
    ast_result: AstAnalysisResult,
    *,
    preserved_pytest_config: dict[str, object] | None = None,
) -> tuple[TestInventory, tuple[TestToSourceMapping, ...], tuple[AnalysisIssue, ...]]:
    """Statically analyze tracked pytest files and map them to source modules/symbols."""
    errors: list[AnalysisIssue] = []

    known_modules = {m.module_name: m for m in ast_result.modules}
    package_roots = {name.split(".")[0] for name in known_modules}
    package_exports = _build_package_export_index(ast_result.modules, known_modules)
    symbols_by_name = _build_symbol_name_index(ast_result.symbols)
    symbols_by_mod_symbol = _build_mod_symbol_index(ast_result.symbols)

    test_files: list[TestFileAnalysis] = []
    conftest_files: list[str] = []
    non_test_under_tests: list[str] = []
    marker_counter: Counter[str] = Counter()

    all_mappings: list[TestToSourceMapping] = []

    test_candidates = [
        f
        for f in scan_result.files
        if f.category == "test"
        and f.language == "python"
        and not f.is_binary
        and f.skipped_reason is None
    ]

    for file_info in test_candidates:
        rel_path = file_info.path
        filename = Path(rel_path).name
        is_conftest = filename == "conftest.py"
        is_pytest_file = is_conftest or filename.startswith("test_") or filename.endswith("_test.py")

        if not is_pytest_file:
            non_test_under_tests.append(rel_path)
            continue

        if is_conftest:
            conftest_files.append(rel_path)

        source_text = scan_result.text_contents.get(rel_path, "")
        mod_name = Path(rel_path).with_suffix("").as_posix().replace("/", ".")

        try:
            tree = ast.parse(source_text, filename=rel_path)
        except (SyntaxError, ValueError) as exc:
            lineno = getattr(exc, "lineno", None)
            errors.append(
                AnalysisIssue(
                    severity="error",
                    code="TEST_SYNTAX_ERROR",
                    message=f"Failed to parse pytest file {rel_path}: {exc}",
                    path=rel_path,
                    line=lineno,
                )
            )
            test_files.append(
                TestFileAnalysis(
                    path=rel_path,
                    module_name=mod_name,
                    is_conftest=is_conftest,
                    test_classes=(),
                    test_functions=(),
                    fixtures=(),
                    imported_source_modules=(),
                    imported_source_symbols=(),
                    referenced_source_symbols=(),
                    markers=(),
                    syntax_error=str(exc),
                )
            )
            continue

        extractor = _TestAstExtractor(
            path=rel_path,
            known_modules=known_modules,
            package_roots=package_roots,
            package_exports=package_exports,
            symbols_by_name=symbols_by_name,
        )
        extractor.visit(tree)

        for tc in extractor.test_functions:
            for marker in tc.markers:
                marker_counter[marker] += 1
        for marker in extractor.module_markers:
            if marker not in {m for tc in extractor.test_functions for m in tc.markers}:
                marker_counter[marker] += 1

        all_markers = tuple(
            sorted(
                set(extractor.module_markers)
                | {m for tc in extractor.test_functions for m in tc.markers}
            )
        )

        test_analysis = TestFileAnalysis(
            path=rel_path,
            module_name=mod_name,
            is_conftest=is_conftest,
            test_classes=tuple(sorted(extractor.test_classes)),
            test_functions=tuple(
                sorted(extractor.test_functions, key=lambda t: (t.start_line, t.qualified_name))
            ),
            fixtures=tuple(sorted(extractor.fixtures, key=lambda fx: (fx.start_line, fx.name))),
            imported_source_modules=tuple(sorted(extractor.imported_source_modules)),
            imported_source_symbols=tuple(sorted(extractor.imported_source_symbols)),
            referenced_source_symbols=tuple(sorted(extractor.referenced_source_symbols)),
            markers=all_markers,
            syntax_error=None,
        )
        test_files.append(test_analysis)

        if not is_conftest:
            all_mappings.extend(
                _build_file_mappings(
                    test_analysis=test_analysis,
                    extractor=extractor,
                    known_modules=known_modules,
                    symbols_by_name=symbols_by_name,
                    symbols_by_mod_symbol=symbols_by_mod_symbol,
                )
            )

    test_files.sort(key=lambda tf: tf.path)
    conftest_files.sort()
    non_test_under_tests.sort()
    all_mappings.sort(
        key=lambda m: (m.source_module, m.source_symbol or "", m.test_file)
    )

    total_test_fns = sum(len(tf.test_functions) for tf in test_files)
    total_classes = sum(len(tf.test_classes) for tf in test_files)
    total_fixtures = sum(len(tf.fixtures) for tf in test_files)
    total_param = sum(
        1 for tf in test_files for tc in tf.test_functions if tc.parametrize_calls
    )

    inventory = TestInventory(
        test_files=tuple(test_files),
        conftest_files=tuple(conftest_files),
        non_test_files_under_tests=tuple(non_test_under_tests),
        total_test_files=sum(1 for tf in test_files if not tf.is_conftest),
        total_static_test_functions=total_test_fns,
        total_test_classes=total_classes,
        total_fixtures=total_fixtures,
        total_parametrized_tests=total_param,
        marker_counts=dict(sorted(marker_counter.items())),
        preserved_pytest_config=preserved_pytest_config,
        collection_note=(
            "Static AST count covers test function/method definitions only. "
            "Runtime parametrized expansions, repository deselections "
            "(such as `addopts = -m 'not stress'`), and runtime coverage are not executed. "
            "Test-to-source mappings leave `test_functions` empty unless direct AST "
            "references exist inside specific test function bodies."
        ),
    )
    return inventory, tuple(all_mappings), tuple(errors)


def _build_package_export_index(
    modules: tuple[ModuleAnalysis, ...],
    known_modules: dict[str, ModuleAnalysis],
) -> dict[tuple[str, str], tuple[str, str]]:
    """Map `(package_module, exported_name)` -> `(origin_module, origin_symbol)`."""
    exports: dict[tuple[str, str], tuple[str, str]] = {}
    for mod in modules:
        if not mod.is_package_init or mod.syntax_error is not None:
            continue
        pkg_parts = mod.module_name.split(".")
        for imp in mod.imports:
            if imp.is_type_checking_only or imp.scope != "module":
                continue
            if imp.is_relative:
                up = imp.level - 1
                if up > len(pkg_parts):
                    continue
                anchor = ".".join(pkg_parts[: len(pkg_parts) - up])
                target_mod = f"{anchor}.{imp.module}" if imp.module else anchor
            else:
                target_mod = imp.module or ""

            if target_mod in known_modules:
                for name in imp.names:
                    if name == "*":
                        continue
                    exported_as = imp.aliases.get(name, name)
                    exports[(mod.module_name, exported_as)] = (target_mod, name)
    return exports


def _build_symbol_name_index(symbols: tuple[SymbolInfo, ...]) -> dict[str, list[SymbolInfo]]:
    index: dict[str, list[SymbolInfo]] = {}
    for sym in symbols:
        if not sym.is_nested:
            index.setdefault(sym.name, []).append(sym)
    return index


def _build_mod_symbol_index(
    symbols: tuple[SymbolInfo, ...],
) -> dict[tuple[str, str], list[SymbolInfo]]:
    index: dict[tuple[str, str], list[SymbolInfo]] = {}
    for sym in symbols:
        index.setdefault((sym.module_name, sym.qualified_name), []).append(sym)
        if sym.name != sym.qualified_name and not sym.is_nested and sym.parent_symbol is None:
            index.setdefault((sym.module_name, sym.name), []).append(sym)
    return index


class _TestAstExtractor(ast.NodeVisitor):
    """AST visitor for a single pytest test or conftest module."""

    def __init__(
        self,
        *,
        path: str,
        known_modules: dict[str, ModuleAnalysis],
        package_roots: set[str],
        package_exports: dict[tuple[str, str], tuple[str, str]],
        symbols_by_name: dict[str, list[SymbolInfo]],
    ) -> None:
        self.path = path
        self.known_modules = known_modules
        self.package_roots = package_roots
        self.package_exports = package_exports
        self.symbols_by_name = symbols_by_name

        self.test_classes: list[str] = []
        self.test_functions: list[TestCaseInfo] = []
        self.fixtures: list[FixtureInfo] = []
        self.module_markers: list[str] = []

        self.imported_source_modules: set[str] = set()
        self.imported_source_symbols: set[str] = set()
        self.referenced_source_symbols: set[str] = set()

        # Mapping local imported alias -> (source_module, source_symbol_or_None)
        self.local_bindings: dict[str, tuple[str, str | None]] = {}
        # Tracks direct attribute references like `click.echo` -> {(module, symbol)}
        self.attribute_symbol_hits: dict[tuple[str, str | None], set[str]] = {}
        # Tracks specific test_* functions where a source module/symbol is referenced in AST
        self.symbol_test_funcs: dict[tuple[str, str | None], set[str]] = {}

        self._current_class: str | None = None
        self._class_markers: list[str] = []

    def visit_Assign(self, node: ast.Assign) -> None:
        if self._current_class is None and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            self.module_markers.extend(_extract_pytestmark_names(node.value))
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.split(".")[0]
            if alias.name in self.known_modules or top in self.package_roots:
                target_mod = alias.name if alias.name in self.known_modules else top
                if target_mod in self.known_modules:
                    self.imported_source_modules.add(target_mod)
                    bound_name = alias.asname or top
                    self.local_bindings[bound_name] = (target_mod, None)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if not node.module or node.level > 0:
            return
        top = node.module.split(".")[0]
        if node.module not in self.known_modules and top not in self.package_roots:
            return

        for alias in node.names:
            if alias.name == "*":
                if node.module in self.known_modules:
                    self.imported_source_modules.add(node.module)
                continue
            sub_candidate = f"{node.module}.{alias.name}"
            bound_name = alias.asname or alias.name
            if sub_candidate in self.known_modules:
                self.imported_source_modules.add(sub_candidate)
                self.local_bindings[bound_name] = (sub_candidate, None)
            elif (node.module, alias.name) in self.package_exports:
                orig_mod, orig_sym = self.package_exports[(node.module, alias.name)]
                self.imported_source_modules.add(orig_mod)
                self.imported_source_symbols.add(f"{orig_mod}.{orig_sym}")
                self.local_bindings[bound_name] = (orig_mod, orig_sym)
            elif node.module in self.known_modules:
                self.imported_source_modules.add(node.module)
                self.imported_source_symbols.add(f"{node.module}.{alias.name}")
                self.local_bindings[bound_name] = (node.module, alias.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.name.startswith("Test"):
            self.test_classes.append(node.name)
            prev_class = self._current_class
            prev_markers = self._class_markers
            self._current_class = node.name
            self._class_markers = _extract_markers_from_decorators(node.decorator_list)
            for stmt in node.body:
                self.visit(stmt)
            self._current_class = prev_class
            self._class_markers = prev_markers
        else:
            for stmt in node.body:
                self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._handle_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._handle_function(node, is_async=True)

    def _handle_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        is_async: bool,
    ) -> None:
        fixture = _extract_fixture_info(node, path=self.path)
        if fixture is not None:
            self.fixtures.append(fixture)

        if node.name.startswith("test_"):
            qual = f"{self._current_class}.{node.name}" if self._current_class else node.name
            dec_markers = _extract_markers_from_decorators(node.decorator_list)
            param_calls, param_argnames = _extract_parametrize_info(node.decorator_list)
            markers = tuple(
                sorted(set(self.module_markers) | set(self._class_markers) | set(dec_markers))
            )

            all_args = [a.arg for a in node.args.posonlyargs] + [a.arg for a in node.args.args]
            if self._current_class is not None and all_args and all_args[0] in {"self", "cls"}:
                all_args = all_args[1:]
            fixtures_used = tuple(a for a in all_args if a not in param_argnames)

            assertions, refs = self._inspect_test_body(node, test_qual=qual)
            self.referenced_source_symbols.update(refs)

            self.test_functions.append(
                TestCaseInfo(
                    test_id=f"{self.path}::{qual}",
                    name=node.name,
                    qualified_name=qual,
                    path=self.path,
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    test_class=self._current_class,
                    is_async=is_async,
                    fixtures_used=fixtures_used,
                    markers=markers,
                    parametrize_calls=tuple(param_calls),
                    assertion_count=assertions,
                    referenced_symbols=tuple(sorted(refs)),
                )
            )
            return

        # Inspect non-test helper functions for file-level references without claiming per-test links
        self._inspect_test_body(node, test_qual=None)

    def _inspect_test_body(
        self,
        node: ast.AST,
        *,
        test_qual: str | None,
    ) -> tuple[int, set[str]]:
        assertion_count = 0
        refs: set[str] = set()

        for child in ast.walk(node):
            if isinstance(child, ast.Assert):
                assertion_count += 1
            elif isinstance(child, ast.Call):
                if _is_pytest_assertion_call(child.func):
                    assertion_count += 1
            elif isinstance(child, ast.Name):
                if child.id in self.local_bindings:
                    mod, sym = self.local_bindings[child.id]
                    label = f"{mod}.{sym}" if sym else mod
                    refs.add(label)
                    if test_qual:
                        self.symbol_test_funcs.setdefault((mod, sym), set()).add(test_qual)
            elif isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name):
                base = child.value.id
                if base in self.local_bindings:
                    mod, sym = self.local_bindings[base]
                    if sym is None:
                        if (mod, child.attr) in self.package_exports:
                            orig_mod, orig_sym = self.package_exports[(mod, child.attr)]
                            refs.add(f"{orig_mod}.{orig_sym}")
                            self.attribute_symbol_hits.setdefault(
                                (orig_mod, orig_sym), set()
                            ).add(f"{base}.{child.attr}")
                            if test_qual:
                                self.symbol_test_funcs.setdefault(
                                    (orig_mod, orig_sym), set()
                                ).add(test_qual)
                        elif f"{mod}.{child.attr}" in self.known_modules:
                            sub_mod = f"{mod}.{child.attr}"
                            refs.add(sub_mod)
                            self.attribute_symbol_hits.setdefault((sub_mod, None), set()).add(
                                f"{base}.{child.attr}"
                            )
                            if test_qual:
                                self.symbol_test_funcs.setdefault((sub_mod, None), set()).add(
                                    test_qual
                                )
                        else:
                            matching = [
                                s
                                for s in self.symbols_by_name.get(child.attr, [])
                                if s.module_name == mod
                            ]
                            if matching:
                                refs.add(f"{mod}.{child.attr}")
                                self.attribute_symbol_hits.setdefault(
                                    (mod, child.attr), set()
                                ).add(f"{base}.{child.attr}")
                                if test_qual:
                                    self.symbol_test_funcs.setdefault(
                                        (mod, child.attr), set()
                                    ).add(test_qual)

        return assertion_count, refs


def _build_file_mappings(
    *,
    test_analysis: TestFileAnalysis,
    extractor: _TestAstExtractor,
    known_modules: dict[str, ModuleAnalysis],
    symbols_by_name: dict[str, list[SymbolInfo]],
    symbols_by_mod_symbol: dict[tuple[str, str], list[SymbolInfo]],
) -> list[TestToSourceMapping]:
    # key -> [confidence, relationship_type, evidence_set]
    mappings_by_key: dict[
        tuple[str, str | None],
        tuple[MappingConfidence, MappingRelationship, set[str]],
    ] = {}

    # 1. File-level extracted imports bound to source symbols/modules
    for mod, sym in extractor.local_bindings.values():
        if mod not in known_modules:
            continue
        key = (mod, sym)
        ev_label = (
            f"file_import:{mod}.{sym}" if sym else f"file_module_import:{mod}"
        )
        if key in mappings_by_key:
            mappings_by_key[key][2].add(ev_label)
        else:
            mappings_by_key[key] = ("high", "extracted_import", {ev_label})

    # 2. Attribute access references like `click.echo`
    for (mod, sym), access_labels in extractor.attribute_symbol_hits.items():
        if mod not in known_modules:
            continue
        key = (mod, sym)
        ev = {f"attribute_access:{lbl}" for lbl in access_labels}
        if key in mappings_by_key:
            mappings_by_key[key][2].update(ev)
        else:
            mappings_by_key[key] = ("medium", "inferred_reference", ev)

    # 3. Filename-based naming heuristic (`test_formatting.py`, `test_Choice.py`)
    stem = Path(test_analysis.path).stem
    match = _TEST_STEM_RE.match(stem)
    if match:
        target_token = (match.group(1) or match.group(2) or "").lower()
        if target_token:
            for mod_name in known_modules:
                mod_leaf = mod_name.rsplit(".", 1)[-1].lstrip("_").lower()
                if mod_leaf == target_token or f"{mod_leaf}s" == target_token:
                    key = (mod_name, None)
                    ev_str = f"filename_match:{Path(test_analysis.path).name}"
                    if key in mappings_by_key:
                        mappings_by_key[key][2].add(ev_str)
                    else:
                        mappings_by_key[key] = ("low", "inferred_naming", {ev_str})

            for sym_name, syms in symbols_by_name.items():
                if sym_name.lower() == target_token:
                    for sym in syms:
                        key = (sym.module_name, sym.name)
                        ev_str = f"filename_match:{Path(test_analysis.path).name}"
                        if key in mappings_by_key:
                            mappings_by_key[key][2].add(ev_str)
                        else:
                            mappings_by_key[key] = ("low", "inferred_naming", {ev_str})

    results: list[TestToSourceMapping] = []
    for (mod, sym), (confidence, rel_type, evidence) in sorted(
        mappings_by_key.items(),
        key=lambda item: (item[0][0], item[0][1] or ""),
    ):
        matched_tests = sorted(extractor.symbol_test_funcs.get((mod, sym), ()))
        ev_set = set(evidence)
        if matched_tests:
            scope: MappingScope = "function"
            for fn_name in matched_tests:
                ev_set.add(f"function_reference:{fn_name}")
        elif rel_type == "inferred_naming":
            scope = "naming"
        else:
            scope = "file"

        matching_defs = (
            symbols_by_mod_symbol.get((mod, sym), []) if sym is not None else []
        )
        logical_id = matching_defs[0].logical_symbol_id if matching_defs else None
        target_def_ids = tuple(sorted(s.definition_id for s in matching_defs))

        results.append(
            TestToSourceMapping(
                source_module=mod,
                source_symbol=sym,
                logical_symbol_id=logical_id,
                target_definition_ids=target_def_ids,
                test_file=test_analysis.path,
                test_functions=tuple(matched_tests),
                mapping_scope=scope,
                confidence=confidence,
                relationship_type=rel_type,
                evidence=tuple(sorted(ev_set)),
            )
        )
    return results


def _extract_fixture_info(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    path: str,
) -> FixtureInfo | None:
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        is_fixture = False
        if isinstance(target, ast.Name) and target.id == "fixture":
            is_fixture = True
        elif isinstance(target, ast.Attribute) and target.attr == "fixture":
            is_fixture = True
        if not is_fixture:
            continue

        scope = "function"
        autouse = False
        params_count: int | None = None
        if isinstance(dec, ast.Call):
            for kw in dec.keywords:
                if kw.arg == "scope" and isinstance(kw.value, ast.Constant) and isinstance(
                    kw.value.value, str
                ):
                    scope = kw.value.value
                elif kw.arg == "autouse" and isinstance(kw.value, ast.Constant) and isinstance(
                    kw.value.value, bool
                ):
                    autouse = kw.value.value
                elif kw.arg == "params" and isinstance(kw.value, (ast.List, ast.Tuple)):
                    params_count = len(kw.value.elts)

        return FixtureInfo(
            name=node.name,
            path=path,
            start_line=node.lineno,
            end_line=node.end_lineno or node.lineno,
            scope=scope,
            autouse=autouse,
            params_count=params_count,
        )
    return None


def _extract_markers_from_decorators(decorators: list[ast.expr]) -> list[str]:
    markers: list[str] = []
    for dec in decorators:
        expr = dec.func if isinstance(dec, ast.Call) else dec
        unparsed = ast.unparse(expr)
        if ".mark." in unparsed:
            markers.append(unparsed.split(".mark.", 1)[1])
        elif unparsed.startswith("mark."):
            markers.append(unparsed.split(".", 1)[1])
    return markers


def _extract_pytestmark_names(value: ast.AST) -> list[str]:
    nodes = value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
    return _extract_markers_from_decorators(list(nodes))


def _extract_parametrize_info(decorators: list[ast.expr]) -> tuple[list[str], set[str]]:
    calls: list[str] = []
    argnames: set[str] = set()
    for dec in decorators:
        if not isinstance(dec, ast.Call):
            continue
        func_text = ast.unparse(dec.func)
        if func_text.endswith(".mark.parametrize") or func_text == "mark.parametrize":
            calls.append(ast.unparse(dec))
            first_arg = dec.args[0] if dec.args else None
            if first_arg is None:
                for kw in dec.keywords:
                    if kw.arg == "argnames":
                        first_arg = kw.value
                        break
            if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                for part in first_arg.value.split(","):
                    cleaned = part.strip()
                    if cleaned:
                        argnames.add(cleaned)
            elif isinstance(first_arg, (ast.List, ast.Tuple)):
                for elt in first_arg.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        argnames.add(elt.value.strip())
    return calls, argnames


def _is_pytest_assertion_call(func: ast.AST) -> bool:
    if isinstance(func, ast.Attribute):
        return func.attr in {"raises", "warns", "deprecated_call"}
    return False
