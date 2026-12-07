"""Deterministic BM25 and symbol-graph context retriever over verified base-commit codebases."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Iterable

from task_factory.discovery.models import ContextBundle, ContextChunk, EvidenceSourceKind
from task_factory.discovery.profile_loader import LoadedRepositoryProfile

_TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def _tokenize(text: str) -> list[str]:
    """Tokenize identifiers, snake_case, and CamelCase segments for BM25 indexing."""
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(text):
        lower = match.lower()
        tokens.append(lower)
        # Split CamelCase & snake_case parts cleanly so compound symbol names still match.
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", match).lower().split("_")
        for part in parts:
            if part and len(part) > 1 and part != lower:
                tokens.append(part)
    return tokens


@dataclass(frozen=True)
class _IndexedDocument:
    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    source_kind: EvidenceSourceKind
    module_name: str | None
    qualified_name: str | None
    definition_id: str | None
    logical_symbol_id: str | None
    search_text: str
    tokens: tuple[str, ...]
    term_freqs: Counter[str]


class WorkspaceContextRetriever:
    """Budgeted, injection-safe retriever operating strictly on an isolated base-commit clone."""

    def __init__(
        self,
        *,
        profile: LoadedRepositoryProfile,
        workspace_root: Path,
        default_char_budget: int = 12_000,
        max_lines_per_excerpt: int = 60,
        max_chunks_per_query: int = 6,
    ) -> None:
        self.profile = profile
        self.workspace_root = workspace_root.resolve()
        self.default_char_budget = max(200, default_char_budget)
        self.max_lines_per_excerpt = max(10, max_lines_per_excerpt)
        self.max_chunks_per_query = max(1, max_chunks_per_query)

        self._file_lines_cache: dict[str, list[str]] = {}
        self._query_cache: dict[tuple[str, tuple[str, ...], tuple[str, ...], int], ContextBundle] = {}
        self._corpus: list[_IndexedDocument] = []
        self._doc_freqs: Counter[str] = Counter()
        self._avg_doc_len: float = 1.0
        self._build_corpus()

    def _safe_resolve_file(self, rel_path: str) -> Path | None:
        clean = rel_path.strip().replace("\\", "/")
        if not clean or clean.startswith("/") or ".." in Path(clean).parts:
            return None
        candidate = (self.workspace_root / clean).resolve()
        try:
            candidate.relative_to(self.workspace_root)
        except ValueError:
            return None
        if not candidate.is_file():
            return None
        return candidate

    def read_lines(self, rel_path: str) -> list[str] | None:
        """Read cached UTF-8 lines for a verified repository-relative path."""
        clean = rel_path.strip().replace("\\", "/")
        if clean in self._file_lines_cache:
            return self._file_lines_cache[clean]
        resolved = self._safe_resolve_file(clean)
        if resolved is None:
            return None
        try:
            lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return None
        self._file_lines_cache[clean] = lines
        return lines

    def read_span(
        self,
        rel_path: str,
        start_line: int | None,
        end_line: int | None,
        *,
        max_lines: int | None = None,
    ) -> tuple[bool, str, int, int, bool]:
        """Read a bounded line window strictly inside the file's real line bounds."""
        lines = self.read_lines(rel_path)
        if lines is None:
            return False, "", 0, 0, False
        total = len(lines)
        if total == 0:
            return True, "", 1, 1, False

        s = max(1, int(start_line or 1))
        e = int(end_line) if end_line is not None else min(total, s + (max_lines or self.max_lines_per_excerpt) - 1)
        if s > total:
            return False, "", s, e, False
        e = min(total, max(s, e))

        cap = max_lines or self.max_lines_per_excerpt
        truncated = False
        if (e - s + 1) > cap:
            e = s + cap - 1
            truncated = True

        window = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1))
        return True, window, s, e, truncated

    def _add_doc(
        self,
        *,
        chunk_id: str,
        file_path: str,
        start_line: int,
        end_line: int,
        source_kind: EvidenceSourceKind,
        module_name: str | None,
        qualified_name: str | None,
        definition_id: str | None,
        logical_symbol_id: str | None,
        text_parts: Iterable[str],
    ) -> None:
        search_text = "\n".join(part for part in text_parts if part)
        tokens = tuple(_tokenize(search_text))
        if not tokens:
            return
        tf = Counter(tokens)
        self._corpus.append(
            _IndexedDocument(
                chunk_id=chunk_id,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                source_kind=source_kind,
                module_name=module_name,
                qualified_name=qualified_name,
                definition_id=definition_id,
                logical_symbol_id=logical_symbol_id,
                search_text=search_text,
                tokens=tokens,
                term_freqs=tf,
            )
        )
        for term in tf:
            self._doc_freqs[term] += 1

    def _build_corpus(self) -> None:
        """Index modules, symbols, docs, and tests deterministically from the profile."""
        for mod in sorted(self.profile.modules, key=lambda m: str(m.get("path", ""))):
            path = str(mod.get("path", ""))
            mod_name = str(mod.get("module_name", ""))
            if not path:
                continue
            line_count = int(mod.get("line_count") or 1)
            self._add_doc(
                chunk_id=f"module:{path}",
                file_path=path,
                start_line=1,
                end_line=min(line_count, self.max_lines_per_excerpt),
                source_kind="source_code",
                module_name=mod_name,
                qualified_name=mod_name,
                definition_id=None,
                logical_symbol_id=None,
                text_parts=[
                    path,
                    mod_name,
                    str(mod.get("docstring") or ""),
                    " ".join(str(x) for x in (mod.get("all_exports") or [])),
                ],
            )

        for sym in sorted(
            self.profile.symbols,
            key=lambda s: (
                str(s.get("path", "")),
                int(s.get("start_line") or 0),
                str(s.get("definition_id", "")),
            ),
        ):
            path = str(sym.get("path", ""))
            if not path or sym.get("is_nested"):
                continue
            # Prefer concrete implementations/classes over tiny overload headers when both share a name,
            # while still keeping overload stubs searchable via exact definition_id.
            kind = str(sym.get("kind", ""))
            if kind not in ("class", "function", "method", "async_function", "async_method"):
                continue
            def_id = str(sym.get("definition_id", ""))
            logical_id = sym.get("logical_symbol_id")
            self._add_doc(
                chunk_id=f"symbol:{def_id}",
                file_path=path,
                start_line=int(sym.get("start_line") or 1),
                end_line=int(sym.get("end_line") or sym.get("start_line") or 1),
                source_kind="source_code",
                module_name=sym.get("module_name"),
                qualified_name=sym.get("qualified_name"),
                definition_id=def_id,
                logical_symbol_id=str(logical_id) if logical_id else None,
                text_parts=[
                    path,
                    str(sym.get("module_name") or ""),
                    str(sym.get("qualified_name") or ""),
                    str(sym.get("signature_text") or ""),
                    str(sym.get("docstring") or ""),
                    " ".join(str(d) for d in (sym.get("decorators") or [])),
                ],
            )

        for doc in sorted(self.profile.documents, key=lambda d: str(d.get("path", ""))):
            path = str(doc.get("path", ""))
            if not path:
                continue
            excerpts = doc.get("excerpts") or []
            if excerpts:
                for idx, ex in enumerate(excerpts):
                    self._add_doc(
                        chunk_id=f"doc:{path}:{idx}",
                        file_path=path,
                        start_line=int(ex.get("start_line") or 1),
                        end_line=int(ex.get("end_line") or 40),
                        source_kind="documentation",
                        module_name=None,
                        qualified_name=str(ex.get("heading") or path),
                        definition_id=None,
                        logical_symbol_id=None,
                        text_parts=[
                            path,
                            str(doc.get("doc_type") or ""),
                            str(ex.get("heading") or ""),
                            str(ex.get("text") or ""),
                        ],
                    )
            else:
                headings = " ".join(
                    str(h.get("text", ""))
                    for h in (doc.get("headings") or [])
                    if isinstance(h, dict)
                )
                refs = " ".join(str(r) for r in (doc.get("referenced_symbols") or []))
                self._add_doc(
                    chunk_id=f"doc:{path}",
                    file_path=path,
                    start_line=1,
                    end_line=min(int(doc.get("line_count") or 1), self.max_lines_per_excerpt),
                    source_kind="documentation",
                    module_name=None,
                    qualified_name=path,
                    definition_id=None,
                    logical_symbol_id=None,
                    text_parts=[path, str(doc.get("doc_type") or ""), headings, refs],
                )

        for test_item in sorted(self.profile.test_files, key=lambda t: str(t.get("path", ""))):
            path = str(test_item.get("path", ""))
            if not path:
                continue
            test_fns = [
                str(fn.get("name", ""))
                for fn in (test_item.get("test_functions") or [])
                if isinstance(fn, dict)
            ]
            test_cls = [
                str(cls.get("name", ""))
                for cls in (test_item.get("test_classes") or [])
                if isinstance(cls, dict)
            ]
            self._add_doc(
                chunk_id=f"test:{path}",
                file_path=path,
                start_line=1,
                end_line=self.max_lines_per_excerpt,
                source_kind="test_code",
                module_name=test_item.get("module_name"),
                qualified_name=path,
                definition_id=None,
                logical_symbol_id=None,
                text_parts=[
                    path,
                    " ".join(test_fns),
                    " ".join(test_cls),
                    " ".join(str(x) for x in (test_item.get("imported_source_modules") or [])),
                    " ".join(str(x) for x in (test_item.get("imported_source_symbols") or [])),
                    " ".join(str(x) for x in (test_item.get("referenced_source_symbols") or [])),
                ],
            )

        if self._corpus:
            self._avg_doc_len = sum(len(doc.tokens) for doc in self._corpus) / len(self._corpus)

    def _bm25_score(
        self,
        doc: _IndexedDocument,
        query_tokens: list[str],
        *,
        focus_modules: set[str],
        neighbor_modules: set[str],
    ) -> float:
        n_docs = len(self._corpus)
        if n_docs == 0 or not query_tokens:
            return 0.0
        k1 = 1.5
        b = 0.75
        doc_len = len(doc.tokens)
        score = 0.0
        for term in set(query_tokens):
            df = self._doc_freqs.get(term, 0)
            if df == 0:
                continue
            tf = doc.term_freqs.get(term, 0)
            if tf == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / self._avg_doc_len))
            score += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))

        # Dependency-graph & symbol-priority boosts.
        if doc.module_name and doc.module_name in focus_modules:
            score *= 1.35
        elif doc.module_name and doc.module_name in neighbor_modules:
            score *= 1.15
        if doc.logical_symbol_id and doc.logical_symbol_id in self.profile.public_api_by_logical_id:
            score *= 1.15
        return score

    def retrieve(
        self,
        query: str,
        *,
        focus_areas: list[str] | None = None,
        focus_modules: list[str] | None = None,
        source_kinds: tuple[EvidenceSourceKind, ...] | None = None,
        budget_chars: int | None = None,
        max_chunks: int | None = None,
    ) -> ContextBundle:
        """Retrieve bounded, verified excerpts matching a query across source, docs, and tests."""
        effective_budget = max(200, budget_chars or self.default_char_budget)
        effective_max_chunks = max(1, max_chunks or self.max_chunks_per_query)
        focus_list = sorted(set(focus_areas or ()))
        focus_mod_set = set(focus_modules or ())
        kinds_tuple = source_kinds or ("source_code", "documentation", "test_code")

        cache_key = (query, tuple(focus_list), tuple(sorted(focus_mod_set)) + kinds_tuple, effective_budget)
        if cache_key in self._query_cache:
            cached = self._query_cache[cache_key]
            return ContextBundle(
                query=cached.query,
                focus_areas=list(cached.focus_areas),
                budget_chars=cached.budget_chars,
                total_chars=cached.total_chars,
                chunks=list(cached.chunks),
                related_test_files=list(cached.related_test_files),
                related_doc_paths=list(cached.related_doc_paths),
                used_cache=True,
            )

        neighbor_mods: set[str] = set()
        for mod in focus_mod_set:
            neighbor_mods.update(self.profile.neighbor_modules(mod))

        query_tokens = _tokenize(" ".join([query, *focus_list, *focus_mod_set]))
        scored: list[tuple[float, _IndexedDocument]] = []
        for doc in self._corpus:
            if doc.source_kind not in kinds_tuple:
                continue
            score = self._bm25_score(
                doc,
                query_tokens,
                focus_modules=focus_mod_set,
                neighbor_modules=neighbor_mods,
            )
            if score > 0.0:
                scored.append((score, doc))

        scored.sort(key=lambda item: (-round(item[0], 6), item[1].chunk_id))

        chunks: list[ContextChunk] = []
        seen_spans: set[tuple[str, int]] = set()
        related_tests: set[str] = set()
        related_docs: set[str] = set()
        total_chars = 0

        for score, doc in scored:
            if len(chunks) >= effective_max_chunks:
                break
            span_key = (doc.file_path, doc.start_line)
            if span_key in seen_spans:
                continue

            ok, snippet, s_line, e_line, truncated = self.read_span(
                doc.file_path,
                doc.start_line,
                doc.end_line,
                max_lines=self.max_lines_per_excerpt,
            )
            if not ok or not snippet.strip():
                continue

            remaining = effective_budget - total_chars
            if remaining < 200:
                break
            if len(snippet) > remaining:
                snippet = snippet[: remaining - 20].rstrip() + "\n... [truncated]"
                truncated = True

            seen_spans.add(span_key)
            chunks.append(
                ContextChunk(
                    chunk_id=doc.chunk_id,
                    file_path=doc.file_path,
                    start_line=s_line,
                    end_line=e_line,
                    source_kind=doc.source_kind,
                    text=snippet,
                    bm25_score=round(score, 4),
                    qualified_name=doc.qualified_name,
                    definition_id=doc.definition_id,
                    logical_symbol_id=doc.logical_symbol_id,
                    truncated=truncated,
                )
            )
            total_chars += len(snippet)

            if doc.source_kind == "test_code":
                related_tests.add(doc.file_path)
            elif doc.source_kind == "documentation":
                related_docs.add(doc.file_path)
            if doc.module_name:
                for mapping in self.profile.mappings_by_source_module.get(doc.module_name, []):
                    t_file = mapping.get("test_file")
                    if isinstance(t_file, str):
                        related_tests.add(t_file)

        bundle = ContextBundle(
            query=query,
            focus_areas=focus_list,
            budget_chars=effective_budget,
            total_chars=total_chars,
            chunks=chunks,
            related_test_files=sorted(related_tests)[:12],
            related_doc_paths=sorted(related_docs)[:8],
            used_cache=False,
        )
        self._query_cache[cache_key] = bundle
        return bundle
