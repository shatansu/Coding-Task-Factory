"""Bounded static documentation analyzer for Markdown, reST, READMEs, and examples."""

from __future__ import annotations

import re
from pathlib import Path

from task_factory.analyzer.ast_analyzer import AstAnalysisResult
from task_factory.analyzer.models import DocCodeExample
from task_factory.analyzer.models import DocExcerpt
from task_factory.analyzer.models import DocHeading
from task_factory.analyzer.models import DocumentAnalysis
from task_factory.analyzer.models import DocumentationInventory
from task_factory.analyzer.scanner import RepositoryScanResult
from task_factory.config import AnalyzerConfig

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_FENCE_OPEN_RE = re.compile(r"^(`{3,}|~{3,})\s*([A-Za-z0-9_+.-]*)\s*$")
_RST_DIRECTIVE_API_RE = re.compile(
    r"^\.\.\s+(?:auto(?:function|class|method|data|exception|attribute)|currentmodule)::\s+([A-Za-z_][A-Za-z0-9_.]*)"
)
_MYST_ROLE_API_RE = re.compile(
    r"\{(?:func|class|meth|exc|data|attr|mod|currentmodule)\}`~?([A-Za-z_][A-Za-z0-9_.]*)`"
)
_MYST_CURRENTMODULE_RE = re.compile(r"```\{currentmodule\}\s*([A-Za-z_][A-Za-z0-9_.]*)")
_BACKTICK_TOKEN_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*(?:\(\))?)`")
_RST_CODE_BLOCK_RE = re.compile(r"^\.\.\s+code-block::\s*([A-Za-z0-9_+.-]+)?\s*$")


def analyze_documentation(
    scan_result: RepositoryScanResult,
    ast_result: AstAnalysisResult,
    *,
    analyzer_config: AnalyzerConfig,
) -> DocumentationInventory:
    """Analyze tracked documentation and example READMEs within bounded excerpt limits."""
    known_symbols = _build_known_symbol_lookup(ast_result)

    doc_candidates = [
        f
        for f in scan_result.files
        if not f.is_binary
        and f.skipped_reason is None
        and (
            (f.category == "docs" and f.language in {"markdown", "rst", "text"})
            or (f.category == "example" and f.language in {"markdown", "rst", "text"})
        )
    ]
    # Deterministic priority: root README -> docs/api* -> other docs/ -> examples READMEs
    doc_candidates.sort(key=lambda f: (_doc_priority(f.path), f.path))

    omitted: list[str] = []
    if len(doc_candidates) > analyzer_config.max_doc_files:
        omitted = sorted(f.path for f in doc_candidates[analyzer_config.max_doc_files :])
        doc_candidates = doc_candidates[: analyzer_config.max_doc_files]

    analyzed_docs: list[DocumentAnalysis] = []
    all_documented_symbols: set[str] = set()
    total_examples = 0

    for file_info in doc_candidates:
        rel_path = file_info.path
        text = scan_result.text_contents.get(rel_path, "")
        doc_analysis = _analyze_single_document(
            rel_path=rel_path,
            text=text,
            language=file_info.language or "text",
            known_symbols=known_symbols,
            max_excerpts=analyzer_config.max_doc_excerpts_per_file,
            max_excerpt_chars=analyzer_config.max_excerpt_chars,
            max_examples=analyzer_config.max_code_examples_per_file,
        )
        analyzed_docs.append(doc_analysis)
        total_examples += len(doc_analysis.code_examples)
        all_documented_symbols.update(doc_analysis.api_references)
        all_documented_symbols.update(doc_analysis.referenced_symbols)

    analyzed_docs.sort(key=lambda d: d.path)
    return DocumentationInventory(
        documents=tuple(analyzed_docs),
        total_documents=len(analyzed_docs),
        total_code_examples=total_examples,
        documented_symbols=tuple(sorted(all_documented_symbols)),
        omitted_documents=tuple(omitted),
    )


def _doc_priority(rel_path: str) -> int:
    lower = rel_path.lower()
    if lower.startswith("readme"):
        return 0
    if "api" in lower:
        return 1
    if lower.startswith(("changes", "changelog", "docs/changes")):
        return 2
    if lower.startswith("docs/"):
        return 3
    return 4


def _build_known_symbol_lookup(ast_result: AstAnalysisResult) -> set[str]:
    names: set[str] = set()
    for mod in ast_result.modules:
        names.add(mod.module_name)
    for sym in ast_result.symbols:
        if sym.visibility == "public":
            names.add(sym.name)
            names.add(sym.qualified_name)
            names.add(f"{sym.module_name}.{sym.qualified_name}")
    return names


def _analyze_single_document(
    *,
    rel_path: str,
    text: str,
    language: str,
    known_symbols: set[str],
    max_excerpts: int,
    max_excerpt_chars: int,
    max_examples: int,
) -> DocumentAnalysis:
    lines = text.splitlines()
    doc_type = _classify_doc_type(rel_path)
    doc_format = "markdown" if language == "markdown" else ("rst" if language == "rst" else "plaintext")

    headings: list[DocHeading] = []
    code_examples: list[DocCodeExample] = []
    api_refs: set[str] = set()
    referenced_syms: set[str] = set()
    excerpts: list[DocExcerpt] = []
    truncated = False

    in_fence = False
    fence_marker = ""
    fence_lang: str | None = None
    fence_start = 0
    fence_lines: list[str] = []

    current_heading: str | None = None
    para_lines: list[str] = []
    para_start = 1

    def flush_paragraph(end_line: int) -> None:
        nonlocal truncated
        if not para_lines:
            return
        raw_para = " ".join(part.strip() for part in para_lines if part.strip()).strip()
        para_lines.clear()
        if not raw_para or raw_para.startswith("```"):
            return
        if len(excerpts) >= max_excerpts:
            truncated = True
            return
        snippet = raw_para[:max_excerpt_chars].rstrip()
        if len(raw_para) > max_excerpt_chars:
            snippet = f"{snippet}..."
            truncated = True
        kind = _excerpt_kind(doc_type, current_heading)
        excerpts.append(
            DocExcerpt(
                path=rel_path,
                start_line=para_start,
                end_line=end_line,
                heading=current_heading,
                text=snippet,
                kind=kind,  # type: ignore[arg-type]
            )
        )

    idx = 0
    while idx < len(lines):
        line_no = idx + 1
        line = lines[idx]
        stripped = line.strip()

        if in_fence:
            if stripped.startswith(fence_marker) and stripped.strip(fence_marker[0]) == "":
                in_fence = False
                snippet_body = "\n".join(fence_lines)
                if fence_lang and fence_lang.startswith("{eval-rst}"):
                    for rst_ln in fence_lines:
                        m_rst = _RST_DIRECTIVE_API_RE.match(rst_ln.strip())
                        if m_rst:
                            api_refs.add(m_rst.group(1))
                elif fence_lang and fence_lang.startswith("{currentmodule}"):
                    pass
                elif snippet_body.strip():
                    if len(code_examples) < max_examples:
                        capped = snippet_body[:max_excerpt_chars].rstrip()
                        code_refs = _extract_symbols_from_text(snippet_body, known_symbols)
                        referenced_syms.update(code_refs)
                        code_examples.append(
                            DocCodeExample(
                                language=fence_lang or None,
                                line=fence_start,
                                snippet=capped,
                                referenced_symbols=tuple(sorted(code_refs)),
                            )
                        )
                    else:
                        truncated = True
                fence_lines.clear()
                idx += 1
                continue
            fence_lines.append(line)
            idx += 1
            continue

        # Check MyST `{currentmodule} pkg`
        m_cm = _MYST_CURRENTMODULE_RE.match(stripped)
        if m_cm:
            api_refs.add(m_cm.group(1))

        # Check fenced code block start
        m_fence = _FENCE_OPEN_RE.match(stripped)
        if m_fence:
            flush_paragraph(line_no - 1)
            in_fence = True
            fence_marker = m_fence.group(1)
            fence_lang = m_fence.group(2) or None
            fence_start = line_no
            fence_lines = []
            idx += 1
            continue

        # Markdown ATX heading
        m_md = _MD_HEADING_RE.match(stripped)
        if m_md and doc_format == "markdown":
            flush_paragraph(line_no - 1)
            heading_text = m_md.group(2).strip()
            headings.append(DocHeading(level=len(m_md.group(1)), text=heading_text, line=line_no))
            current_heading = heading_text
            idx += 1
            continue

        # RST / Setext underline heading
        if (
            idx + 1 < len(lines)
            and stripped
            and not stripped.startswith(("..", ":", "- ", "* "))
            and len(lines[idx + 1].strip()) >= 3
            and set(lines[idx + 1].strip()) <= {"=", "-", "~", "^"}
            and len(set(lines[idx + 1].strip())) == 1
        ):
            flush_paragraph(line_no - 1)
            underline_char = lines[idx + 1].strip()[0]
            level = 1 if underline_char == "=" else (2 if underline_char == "-" else 3)
            headings.append(DocHeading(level=level, text=stripped, line=line_no))
            current_heading = stripped
            idx += 2
            continue

        # Direct RST API directive outside eval-rst fences
        m_rst_dir = _RST_DIRECTIVE_API_RE.match(stripped)
        if m_rst_dir:
            api_refs.add(m_rst_dir.group(1))

        # RST `.. code-block:: python`
        m_rst_code = _RST_CODE_BLOCK_RE.match(stripped)
        if m_rst_code:
            flush_paragraph(line_no - 1)
            lang = m_rst_code.group(1) or "python"
            block_lines: list[str] = []
            j = idx + 1
            while j < len(lines) and (not lines[j].strip() or lines[j].startswith(("   ", "\t"))):
                if lines[j].strip():
                    block_lines.append(lines[j].lstrip())
                j += 1
            if block_lines and len(code_examples) < max_examples:
                raw_block = "\n".join(block_lines)
                code_refs = _extract_symbols_from_text(raw_block, known_symbols)
                referenced_syms.update(code_refs)
                code_examples.append(
                    DocCodeExample(
                        language=lang,
                        line=line_no,
                        snippet=raw_block[:max_excerpt_chars].rstrip(),
                        referenced_symbols=tuple(sorted(code_refs)),
                    )
                )
            idx = j
            continue

        # MyST roles & inline backtick symbol references
        for role_match in _MYST_ROLE_API_RE.finditer(line):
            api_refs.add(role_match.group(1))

        for bt_match in _BACKTICK_TOKEN_RE.finditer(line):
            tok = bt_match.group(1).removesuffix("()")
            if tok in known_symbols:
                referenced_syms.add(tok)

        if not stripped:
            flush_paragraph(line_no - 1)
        else:
            if not para_lines:
                para_start = line_no
            para_lines.append(stripped)

        idx += 1

    flush_paragraph(len(lines))

    return DocumentAnalysis(
        path=rel_path,
        doc_type=doc_type,  # type: ignore[arg-type]
        format=doc_format,  # type: ignore[arg-type]
        line_count=len(lines),
        headings=tuple(headings),
        code_examples=tuple(code_examples),
        api_references=tuple(sorted(api_refs)),
        referenced_symbols=tuple(sorted(referenced_syms)),
        excerpts=tuple(excerpts),
        truncated=truncated,
    )


def _classify_doc_type(rel_path: str) -> str:
    lower = rel_path.lower()
    name = Path(lower).name
    if lower.startswith("examples/") or lower.startswith("example/"):
        return "example_doc"
    if name.startswith("readme"):
        return "readme"
    if "api" in name:
        return "api_docs"
    if name.startswith(("changes", "changelog", "history")):
        return "changelog"
    if lower.startswith(("docs/", "doc/")):
        return "guide"
    return "other"


def _excerpt_kind(doc_type: str, heading: str | None) -> str:
    if doc_type == "api_docs":
        return "api_reference"
    if doc_type == "changelog":
        return "changelog_entry"
    if doc_type == "readme" and heading is None:
        return "overview"
    return "feature_description"


def _extract_symbols_from_text(text: str, known_symbols: set[str]) -> set[str]:
    tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_.]*\b", text))
    return {tok for tok in tokens if tok in known_symbols}
