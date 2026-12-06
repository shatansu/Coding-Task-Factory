"""Static Python AST analyzer for modules, symbols, signatures, and imports."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

from task_factory.analyzer.models import AnalysisIssue
from task_factory.analyzer.models import DefinitionKind
from task_factory.analyzer.models import ImportScope
from task_factory.analyzer.models import ImportStatement
from task_factory.analyzer.models import ModuleAnalysis
from task_factory.analyzer.models import ParameterInfo
from task_factory.analyzer.models import ParameterKind
from task_factory.analyzer.models import SymbolInfo
from task_factory.analyzer.models import SymbolKind
from task_factory.analyzer.models import Visibility
from task_factory.analyzer.scanner import RepositoryScanResult


@dataclass(frozen=True)
class AstAnalysisResult:
    """Complete AST extraction across tracked Python source modules."""

    modules: tuple[ModuleAnalysis, ...]
    symbols: tuple[SymbolInfo, ...]
    errors: tuple[AnalysisIssue, ...]
    warnings: tuple[AnalysisIssue, ...]


def resolve_module_name(rel_path: str, source_roots: tuple[str, ...]) -> tuple[str, bool]:
    """Convert a repository-relative Python file path into `(module_name, is_package_init)`."""
    posix = rel_path.replace("\\", "/")
    parts = posix.split("/")

    for root in sorted(source_roots, key=len, reverse=True):
        if root != "." and posix.startswith(f"{root}/"):
            parts = posix[len(root) + 1 :].split("/")
            break

    is_init = parts[-1] in {"__init__.py", "__init__.pyi"}
    if is_init:
        mod_parts = parts[:-1]
    else:
        stem = Path(parts[-1]).stem
        mod_parts = [*parts[:-1], stem]

    if not mod_parts:
        return Path(posix).stem, is_init
    return ".".join(mod_parts), is_init


def analyze_python_sources(scan_result: RepositoryScanResult) -> AstAnalysisResult:
    """Parse and analyze all tracked Python source files via `ast.parse` only."""
    modules: list[ModuleAnalysis] = []
    symbols: list[SymbolInfo] = []
    errors: list[AnalysisIssue] = []
    warnings: list[AnalysisIssue] = []

    source_py_files = [
        f
        for f in scan_result.files
        if f.category == "source"
        and f.language == "python"
        and not f.is_binary
        and f.skipped_reason is None
    ]

    for file_info in source_py_files:
        rel_path = file_info.path
        source_text = scan_result.text_contents.get(rel_path, "")
        module_name, is_pkg_init = resolve_module_name(rel_path, scan_result.source_roots)
        line_count = file_info.line_count or len(source_text.splitlines())

        try:
            tree = ast.parse(source_text, filename=rel_path)
        except (SyntaxError, ValueError) as exc:
            lineno = getattr(exc, "lineno", None)
            err_msg = f"Failed to parse Python syntax in {rel_path}: {exc}"
            errors.append(
                AnalysisIssue(
                    severity="error",
                    code="AST_SYNTAX_ERROR",
                    message=err_msg,
                    path=rel_path,
                    line=lineno,
                )
            )
            modules.append(
                ModuleAnalysis(
                    module_name=module_name,
                    path=rel_path,
                    is_package_init=is_pkg_init,
                    is_primary_package=True,
                    line_count=line_count,
                    docstring=None,
                    all_exports=None,
                    all_exports_dynamic=False,
                    imports=(),
                    syntax_error=str(exc),
                    symbol_count=0,
                )
            )
            continue

        extractor = _ModuleAstExtractor(module_name=module_name, path=rel_path)
        extractor.visit(tree)

        if extractor.all_exports_dynamic:
            warnings.append(
                AnalysisIssue(
                    severity="warning",
                    code="DYNAMIC_ALL_EXPORTS",
                    message=f"Module {module_name} defines or mutates __all__ dynamically.",
                    path=rel_path,
                )
            )

        mod_symbols = sorted(
            extractor.symbols,
            key=lambda s: (s.path, s.start_line, s.col_offset, s.qualified_name),
        )
        symbols.extend(mod_symbols)
        modules.append(
            ModuleAnalysis(
                module_name=module_name,
                path=rel_path,
                is_package_init=is_pkg_init,
                is_primary_package=True,
                line_count=line_count,
                docstring=ast.get_docstring(tree),
                all_exports=extractor.all_exports,
                all_exports_dynamic=extractor.all_exports_dynamic,
                imports=tuple(extractor.imports),
                syntax_error=None,
                symbol_count=len(mod_symbols),
            )
        )

    modules.sort(key=lambda m: (m.module_name, m.path))
    symbols.sort(key=lambda s: (s.path, s.start_line, s.col_offset, s.qualified_name))
    return AstAnalysisResult(
        modules=tuple(modules),
        symbols=tuple(symbols),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


class _ModuleAstExtractor(ast.NodeVisitor):
    """AST visitor extracting nested definitions, signatures, imports, and `__all__`."""

    def __init__(self, *, module_name: str, path: str) -> None:
        self.module_name = module_name
        self.path = path
        self.symbols: list[SymbolInfo] = []
        self.imports: list[ImportStatement] = []
        self.all_exports: tuple[str, ...] | None = None
        self.all_exports_dynamic: bool = False
        self._scope_stack: list[tuple[str, str]] = []
        self._type_checking_depth = 0

    def _current_import_scope(self) -> ImportScope:
        if any(kind == "function" for kind, _ in self._scope_stack):
            return "function"
        if any(kind == "class" for kind, _ in self._scope_stack):
            return "class"
        return "module"

    def visit_If(self, node: ast.If) -> None:
        is_tc = _is_type_checking_guard(node.test)
        if is_tc:
            self._type_checking_depth += 1
        for stmt in node.body:
            self.visit(stmt)
        if is_tc:
            self._type_checking_depth -= 1
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_Import(self, node: ast.Import) -> None:
        names = tuple(alias.name for alias in node.names)
        aliases = {
            alias.name: alias.asname
            for alias in node.names
            if alias.asname is not None
        }
        self.imports.append(
            ImportStatement(
                module=None,
                names=names,
                aliases=aliases,
                level=0,
                is_relative=False,
                is_type_checking_only=self._type_checking_depth > 0,
                scope=self._current_import_scope(),
                line=node.lineno,
            )
        )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        names = tuple(alias.name for alias in node.names)
        aliases = {
            alias.name: alias.asname
            for alias in node.names
            if alias.asname is not None
        }
        self.imports.append(
            ImportStatement(
                module=node.module,
                names=names,
                aliases=aliases,
                level=node.level,
                is_relative=node.level > 0,
                is_type_checking_only=self._type_checking_depth > 0,
                scope=self._current_import_scope(),
                line=node.lineno,
            )
        )

    def visit_Assign(self, node: ast.Assign) -> None:
        if not self._scope_stack and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            self._record_all_value(node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if (
            not self._scope_stack
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
            and node.value is not None
        ):
            self._record_all_value(node.value)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if (
            not self._scope_stack
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
        ):
            self.all_exports_dynamic = True
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            not self._scope_stack
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "__all__"
            and node.func.attr in {"append", "extend", "insert", "remove", "pop"}
        ):
            self.all_exports_dynamic = True
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qual_name, parent_symbol, is_nested = self._build_qualified_name(
            node.name,
            is_class=True,
        )
        bases = tuple(
            [ast.unparse(base) for base in node.bases]
            + [f"{kw.arg}={ast.unparse(kw.value)}" for kw in node.keywords if kw.arg]
        )
        decorators = tuple(ast.unparse(dec) for dec in node.decorator_list)
        visibility = _visibility_for_name(node.name)
        end_line = node.end_lineno or node.lineno

        self.symbols.append(
            SymbolInfo(
                definition_id=f"{self.path}:{qual_name}:{node.lineno}:{node.col_offset}",
                logical_symbol_id=f"{self.module_name}:{qual_name}",
                name=node.name,
                qualified_name=qual_name,
                kind="class",
                definition_kind="implementation",
                is_overload=False,
                module_name=self.module_name,
                path=self.path,
                start_line=node.lineno,
                end_line=end_line,
                col_offset=node.col_offset,
                visibility=visibility,
                parent_symbol=parent_symbol,
                is_nested=is_nested,
                decorators=decorators,
                bases=bases,
                parameters=(),
                return_annotation=None,
                signature_text=(
                    f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
                ),
                docstring=ast.get_docstring(node),
            )
        )

        self._scope_stack.append(("class", qual_name))
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_callable(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_callable(node, is_async=True)

    def _visit_callable(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        is_async: bool,
    ) -> None:
        qual_name, parent_symbol, is_nested = self._build_qualified_name(
            node.name,
            is_class=False,
        )
        direct_parent_kind = self._scope_stack[-1][0] if self._scope_stack else None

        kind: SymbolKind
        if direct_parent_kind == "class":
            kind = "async_method" if is_async else "method"
        else:
            kind = "async_function" if is_async else "function"

        params = _extract_parameters(node.args)
        ret_ann = ast.unparse(node.returns) if node.returns is not None else None
        decorators = tuple(ast.unparse(dec) for dec in node.decorator_list)
        is_overload = _has_overload_decorator(decorators)
        def_kind: DefinitionKind = "overload" if is_overload else "implementation"
        signature = _render_signature(node.name, params, ret_ann, is_async=is_async)
        end_line = node.end_lineno or node.lineno

        self.symbols.append(
            SymbolInfo(
                definition_id=f"{self.path}:{qual_name}:{node.lineno}:{node.col_offset}",
                logical_symbol_id=f"{self.module_name}:{qual_name}",
                name=node.name,
                qualified_name=qual_name,
                kind=kind,
                definition_kind=def_kind,
                is_overload=is_overload,
                module_name=self.module_name,
                path=self.path,
                start_line=node.lineno,
                end_line=end_line,
                col_offset=node.col_offset,
                visibility=_visibility_for_name(node.name),
                parent_symbol=parent_symbol,
                is_nested=is_nested,
                decorators=decorators,
                bases=(),
                parameters=params,
                return_annotation=ret_ann,
                signature_text=signature,
                docstring=ast.get_docstring(node),
            )
        )

        self._scope_stack.append(("function", qual_name))
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()

    def _build_qualified_name(
        self,
        name: str,
        *,
        is_class: bool,
    ) -> tuple[str, str | None, bool]:
        if not self._scope_stack:
            return name, None, False
        parent_kind, parent_qual = self._scope_stack[-1]
        if parent_kind == "function":
            return f"{parent_qual}.<locals>.{name}", parent_qual, True
        is_nested = is_class or len(self._scope_stack) > 1
        return f"{parent_qual}.{name}", parent_qual, is_nested

    def _record_all_value(self, value_node: ast.AST) -> None:
        if isinstance(value_node, (ast.List, ast.Tuple, ast.Set)):
            items: list[str] = []
            for elt in value_node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    items.append(elt.value)
                else:
                    self.all_exports_dynamic = True
                    return
            self.all_exports = tuple(items)
        else:
            self.all_exports_dynamic = True


def _has_overload_decorator(decorators: tuple[str, ...]) -> bool:
    for dec in decorators:
        base = dec.split("(", 1)[0].strip()
        if base == "overload" or base.endswith(".overload"):
            return True
    return False


def _is_type_checking_guard(test: ast.AST) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _visibility_for_name(name: str) -> Visibility:
    if name.startswith("__") and name.endswith("__"):
        return "public"
    if name.startswith("_"):
        return "private"
    return "public"


def _extract_parameters(args: ast.arguments) -> tuple[ParameterInfo, ...]:
    extracted: list[ParameterInfo] = []

    positional_all = list(args.posonlyargs) + list(args.args)
    defaults_offset = len(positional_all) - len(args.defaults)
    posonly_count = len(args.posonlyargs)

    for idx, arg in enumerate(positional_all):
        kind: ParameterKind = (
            "positional_only" if idx < posonly_count else "positional_or_keyword"
        )
        default_idx = idx - defaults_offset
        has_default = default_idx >= 0
        default_text = ast.unparse(args.defaults[default_idx]) if has_default else None
        ann_text = ast.unparse(arg.annotation) if arg.annotation is not None else None
        extracted.append(
            ParameterInfo(
                name=arg.arg,
                kind=kind,
                annotation=ann_text,
                default=default_text,
                has_default=has_default,
            )
        )

    if args.vararg is not None:
        ann_text = (
            ast.unparse(args.vararg.annotation) if args.vararg.annotation is not None else None
        )
        extracted.append(
            ParameterInfo(
                name=args.vararg.arg,
                kind="var_positional",
                annotation=ann_text,
                default=None,
                has_default=False,
            )
        )

    for kw_arg, kw_default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        has_default = kw_default is not None
        default_text = ast.unparse(kw_default) if kw_default is not None else None
        ann_text = ast.unparse(kw_arg.annotation) if kw_arg.annotation is not None else None
        extracted.append(
            ParameterInfo(
                name=kw_arg.arg,
                kind="keyword_only",
                annotation=ann_text,
                default=default_text,
                has_default=has_default,
            )
        )

    if args.kwarg is not None:
        ann_text = (
            ast.unparse(args.kwarg.annotation) if args.kwarg.annotation is not None else None
        )
        extracted.append(
            ParameterInfo(
                name=args.kwarg.arg,
                kind="var_keyword",
                annotation=ann_text,
                default=None,
                has_default=False,
            )
        )

    return tuple(extracted)


def _render_signature(
    name: str,
    params: tuple[ParameterInfo, ...],
    return_annotation: str | None,
    *,
    is_async: bool,
) -> str:
    parts: list[str] = []
    posonly_seen = False
    posonly_closed = False
    kw_star_emitted = False

    for param in params:
        if param.kind == "positional_only":
            posonly_seen = True
        elif posonly_seen and not posonly_closed:
            parts.append("/")
            posonly_closed = True

        if param.kind == "var_positional":
            kw_star_emitted = True
        elif param.kind == "keyword_only" and not kw_star_emitted:
            parts.append("*")
            kw_star_emitted = True

        prefix = ""
        if param.kind == "var_positional":
            prefix = "*"
        elif param.kind == "var_keyword":
            prefix = "**"

        piece = f"{prefix}{param.name}"
        if param.annotation:
            piece = f"{piece}: {param.annotation}"
        if param.has_default and param.default is not None:
            piece = f"{piece} = {param.default}"
        parts.append(piece)

    if posonly_seen and not posonly_closed:
        parts.append("/")

    kw = "async def" if is_async else "def"
    sig = f"{kw} {name}({', '.join(parts)})"
    if return_annotation:
        sig = f"{sig} -> {return_annotation}"
    return sig
