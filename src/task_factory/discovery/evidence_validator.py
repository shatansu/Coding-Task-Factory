"""Evidence integrity verification, snippet verification, and bounded profile repair."""

from __future__ import annotations

import re

from task_factory.discovery.context_retriever import WorkspaceContextRetriever
from task_factory.discovery.models import EvidenceReference, EvidenceValidationResult, FeatureCandidate
from task_factory.discovery.profile_loader import LoadedRepositoryProfile

_LINE_PREFIX_RE = re.compile(r"^\s*\d+\s*:\s?")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_TEST_FILE_REF_RE = re.compile(r"\b((?:tests?/[a-zA-Z0-9_./-]+|[a-zA-Z0-9_.-]+_test|test_[a-zA-Z0-9_.-]+)\.py)\b")
_PYTHON_KEYWORD_NOISE = frozenset(
    {
        "def",
        "class",
        "self",
        "cls",
        "return",
        "none",
        "true",
        "false",
        "pass",
        "if",
        "else",
        "elif",
        "for",
        "in",
        "try",
        "except",
        "with",
        "as",
        "from",
        "import",
        "and",
        "or",
        "not",
        "is",
        "str",
        "int",
        "bool",
        "float",
        "list",
        "dict",
        "set",
        "tuple",
        "any",
    }
)


def _normalize_repo_path(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("./")


def _strip_line_prefixes(text: str) -> str:
    return "\n".join(_LINE_PREFIX_RE.sub("", line) for line in text.splitlines())


def _normalize_code_text(text: str) -> str:
    return " ".join(_strip_line_prefixes(text).split())


def _compare_snippet_to_source(
    supplied_snippet: str,
    raw_lines: list[str],
    start_line: int,
    end_line: int,
) -> tuple[bool, float, str]:
    """Compare supplied snippet against real lines at [start_line..end_line] (and +/- 2 lines)."""
    exact_slice = "\n".join(raw_lines[start_line - 1 : end_line])
    window_start = max(1, start_line - 2)
    window_end = min(len(raw_lines), end_line + 2)
    nearby_slice = "\n".join(raw_lines[window_start - 1 : window_end])

    norm_supplied = _normalize_code_text(supplied_snippet)
    norm_exact = _normalize_code_text(exact_slice)
    norm_nearby = _normalize_code_text(nearby_slice)

    if not norm_supplied:
        return True, 1.0, exact_slice[:300]
    if norm_supplied == norm_exact:
        return True, 1.0, exact_slice[:300]
    if len(norm_supplied) >= 10 and (norm_supplied in norm_nearby or norm_exact in norm_supplied):
        return True, 0.95, exact_slice[:300]

    all_sup_tokens = {t for t in _TOKEN_RE.findall(norm_supplied.lower())}
    all_src_tokens = {t for t in _TOKEN_RE.findall(norm_nearby.lower())}
    meaningful_sup = {t for t in all_sup_tokens if t not in _PYTHON_KEYWORD_NOISE and len(t) > 1}
    meaningful_src = {t for t in all_src_tokens if t not in _PYTHON_KEYWORD_NOISE and len(t) > 1}

    target_sup = meaningful_sup or all_sup_tokens
    target_src = meaningful_src if meaningful_sup else all_src_tokens
    if not target_sup:
        return False, 0.0, exact_slice[:300]
    overlap_ratio = len(target_sup & target_src) / len(target_sup)
    return overlap_ratio >= 0.55, overlap_ratio, exact_slice[:300]


def _lookup_symbol_candidates(
    profile: LoadedRepositoryProfile,
    symbol_name: str,
    allowed_modules: set[str],
) -> tuple[list[dict], bool]:
    """Resolve symbol candidates cleanly, flagging ambiguous multi-symbol matches."""
    matches = list(profile.symbols_by_name.get(symbol_name, []))
    if not matches and "." in symbol_name:
        short_name = symbol_name.rsplit(".", 1)[-1]
        matches = list(profile.symbols_by_name.get(short_name, []))
    if allowed_modules:
        scoped = [m for m in matches if m.get("module_name") in allowed_modules]
        if scoped:
            matches = scoped

    distinct_logical = {
        str(m.get("logical_symbol_id") or "")
        for m in matches
        if m.get("logical_symbol_id")
    }
    if len(distinct_logical) > 1:
        return matches, True
    return matches, False


def _symbol_matches_qname(sym: dict, qname: str) -> bool:
    clean = qname.strip()
    mod = str(sym.get("module_name") or "")
    sym_qname = str(sym.get("qualified_name") or "")
    sym_name = str(sym.get("name") or "")
    return clean in {sym_qname, sym_name, f"{mod}.{sym_qname}", f"{mod}.{sym_name}"}


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start <= b_end and b_start <= a_end


def validate_and_repair_candidate_evidence(
    candidate: FeatureCandidate,
    *,
    profile: LoadedRepositoryProfile,
    retriever: WorkspaceContextRetriever,
) -> EvidenceValidationResult:
    """Strictly verify cited files, line spans, snippets, modules, symbols, and test paths."""
    invalid_reasons: list[str] = []
    repaired_fields: list[str] = []
    verified_paths: list[str] = []
    verified_def_ids: list[str] = []
    ambiguous_symbols: list[str] = []
    validated_test_refs: list[str] = []

    known_files = (
        set(profile.files_by_path)
        | set(profile.modules_by_path)
        | set(profile.docs_by_path)
        | set(profile.test_files_by_path)
    )

    # 1. Verify affected modules against analyzed modules.
    valid_modules: list[str] = []
    for mod in candidate.affected_modules:
        if mod in profile.modules_by_name:
            valid_modules.append(mod)
        else:
            invalid_reasons.append(f"Fabricated or unanalyzed module reference: {mod!r}")
    allowed_mod_set = set(valid_modules)

    # 2. Verify cited definition_ids and cross-check module & logical_symbol consistency.
    cited_logical_from_defs: set[str] = set()
    for def_id in candidate.affected_definition_ids:
        sym = profile.symbols_by_definition_id.get(def_id)
        if sym is None:
            invalid_reasons.append(f"Non-existent definition_id: {def_id!r}")
            continue
        sym_mod = str(sym.get("module_name") or "")
        if allowed_mod_set and sym_mod not in allowed_mod_set:
            invalid_reasons.append(
                f"Contradictory module/definition reference: definition_id {def_id!r} belongs to module "
                f"{sym_mod!r}, which is missing from affected_modules={sorted(allowed_mod_set)!r}."
            )
            continue
        if sym.get("logical_symbol_id"):
            cited_logical_from_defs.add(str(sym["logical_symbol_id"]))
        verified_def_ids.append(def_id)

    for logical_id in candidate.affected_logical_symbol_ids:
        syms = profile.symbols_by_logical_id.get(logical_id)
        if not syms:
            invalid_reasons.append(f"Non-existent logical_symbol_id: {logical_id!r}")
            continue
        if allowed_mod_set and not any(s.get("module_name") in allowed_mod_set for s in syms):
            invalid_reasons.append(
                f"Contradictory logical_symbol_id {logical_id!r} does not belong to affected_modules."
            )

    if (
        candidate.affected_definition_ids
        and candidate.affected_logical_symbol_ids
        and cited_logical_from_defs
        and not cited_logical_from_defs.issubset(set(candidate.affected_logical_symbol_ids))
    ):
        missing_log = sorted(cited_logical_from_defs - set(candidate.affected_logical_symbol_ids))
        invalid_reasons.append(
            f"Contradictory affected_logical_symbol_ids vs affected_definition_ids: missing {missing_log}."
        )

    # 3. Verify affected_symbols, rejecting ambiguous matches instead of guessing.
    matched_symbols_from_names: list[dict] = []
    for sym_name in candidate.affected_symbols:
        matches, is_ambiguous = _lookup_symbol_candidates(profile, sym_name, allowed_mod_set)
        if not matches:
            invalid_reasons.append(f"Unverified symbol name not found in profile: {sym_name!r}")
            continue
        if is_ambiguous:
            candidates_str = ", ".join(
                sorted({str(m.get("logical_symbol_id") or "") for m in matches})[:4]
            )
            ambiguous_symbols.append(sym_name)
            invalid_reasons.append(
                f"Ambiguous symbol reference {sym_name!r} matches multiple logical symbols ({candidates_str}); "
                "specify module-qualified name or explicit definition_id."
            )
            continue
        matched_symbols_from_names.extend(matches)

    if matched_symbols_from_names and not invalid_reasons:
        concrete = [m for m in matched_symbols_from_names if not m.get("is_overload")] or matched_symbols_from_names
        if not candidate.affected_definition_ids:
            repaired_ids = []
            for m in concrete:
                did = str(m.get("definition_id") or "")
                if did and did not in repaired_ids:
                    repaired_ids.append(did)
            if repaired_ids:
                candidate.affected_definition_ids = repaired_ids[:8]
                verified_def_ids.extend(repaired_ids[:8])
                repaired_fields.append("affected_definition_ids")
        if not candidate.affected_logical_symbol_ids:
            repaired_log = []
            for m in concrete:
                lid = str(m.get("logical_symbol_id") or "")
                if lid and lid not in repaired_log:
                    repaired_log.append(lid)
            if repaired_log:
                candidate.affected_logical_symbol_ids = repaired_log[:8]
                repaired_fields.append("affected_logical_symbol_ids")

    # 4. Verify every EvidenceReference path, line span, symbol consistency, and snippet content.
    valid_evidence_count = 0
    for ref in candidate.evidence_references:
        norm_path = _normalize_repo_path(ref.file_path)
        ref.file_path = norm_path
        if not norm_path:
            invalid_reasons.append("Evidence reference missing file_path.")
            ref.verified = False
            continue

        file_exists_in_profile = norm_path in known_files
        lines = retriever.read_lines(norm_path)
        if not file_exists_in_profile or lines is None:
            invalid_reasons.append(f"Fabricated or missing file path in evidence: {norm_path!r}")
            ref.verified = False
            ref.verification_note = "File not present in verified base-commit repository."
            continue

        if ref.source_kind == "test_code":
            if norm_path not in profile.test_files_by_path:
                invalid_reasons.append(
                    f"Evidence marks {norm_path!r} as 'test_code', but file is not a recognized tracked test file."
                )
                ref.verified = False
                continue
            validated_test_refs.append(norm_path)

        total_lines = max(1, len(lines))
        if ref.start_line is not None and (ref.start_line < 1 or ref.start_line > total_lines):
            invalid_reasons.append(
                f"Evidence start_line {ref.start_line} out of bounds for {norm_path} (1..{total_lines})."
            )
            ref.verified = False
            ref.verification_note = "Line span out of bounds."
            continue
        if ref.end_line is not None:
            start_check = ref.start_line or 1
            if ref.end_line < start_check or ref.end_line > total_lines:
                invalid_reasons.append(
                    f"Evidence end_line {ref.end_line} invalid for {norm_path} ({start_check}..{total_lines})."
                )
                ref.verified = False
                ref.verification_note = "Line span out of bounds."
                continue

        eff_start = ref.start_line or 1
        eff_end = ref.end_line or min(total_lines, eff_start + 24)

        if ref.definition_id:
            sym = profile.symbols_by_definition_id.get(ref.definition_id)
            if sym is None:
                invalid_reasons.append(f"Evidence references non-existent definition_id: {ref.definition_id!r}")
                ref.verified = False
                ref.verification_note = "Unknown definition_id."
                continue
            if str(sym.get("path") or "") != norm_path:
                invalid_reasons.append(
                    f"Evidence definition_id {ref.definition_id!r} belongs to {sym.get('path')!r}, not {norm_path!r}."
                )
                ref.verified = False
                ref.verification_note = "definition_id path mismatch."
                continue
            if ref.logical_symbol_id and sym.get("logical_symbol_id") != ref.logical_symbol_id:
                invalid_reasons.append(
                    f"Contradictory logical_symbol_id {ref.logical_symbol_id!r} for definition {ref.definition_id!r}."
                )
                ref.verified = False
                continue
            if ref.qualified_name and not _symbol_matches_qname(sym, ref.qualified_name):
                invalid_reasons.append(
                    f"Contradictory qualified_name {ref.qualified_name!r} for definition {ref.definition_id!r} ({sym.get('qualified_name')!r})."
                )
                ref.verified = False
                continue
            sym_start = int(sym.get("start_line") or 1)
            sym_end = int(sym.get("end_line") or sym_start)
            if ref.start_line is not None and not _spans_overlap(eff_start, eff_end, sym_start, sym_end):
                invalid_reasons.append(
                    f"Evidence lines {eff_start}-{eff_end} do not overlap definition {ref.definition_id!r} "
                    f"(actual lines {sym_start}-{sym_end})."
                )
                ref.verified = False
                ref.verification_note = "Line span contradicts symbol definition range."
                continue
            if not ref.logical_symbol_id and sym.get("logical_symbol_id"):
                ref.logical_symbol_id = str(sym["logical_symbol_id"])
                repaired_fields.append("evidence_reference.logical_symbol_id")
            ref.referenced_symbol_verified = True
        elif ref.qualified_name:
            mod_name = profile.module_name_for_path(norm_path)
            if mod_name:
                mod_syms = [
                    s for s in profile.symbols_by_module.get(mod_name, [])
                    if _symbol_matches_qname(s, ref.qualified_name)
                ]
                if not mod_syms:
                    invalid_reasons.append(
                        f"Evidence references symbol {ref.qualified_name!r} not present in {norm_path!r}."
                    )
                    ref.verified = False
                    continue
                if len({str(s.get("logical_symbol_id") or "") for s in mod_syms}) > 1:
                    ambiguous_symbols.append(ref.qualified_name)
                    invalid_reasons.append(
                        f"Ambiguous qualified_name {ref.qualified_name!r} inside {norm_path!r}."
                    )
                    ref.verified = False
                    continue
                ref.referenced_symbol_verified = True

        if ref.logical_symbol_id:
            if ref.logical_symbol_id not in profile.symbols_by_logical_id:
                invalid_reasons.append(
                    f"Evidence references non-existent logical_symbol_id: {ref.logical_symbol_id!r}"
                )
                ref.verified = False
                continue
            ref.referenced_symbol_verified = True

        ok, _formatted_window, s_line, e_line, _ = retriever.read_span(
            norm_path,
            ref.start_line or 1,
            ref.end_line,
            max_lines=25,
        )
        if not ok:
            invalid_reasons.append(f"Unable to read verified line span from {norm_path!r}.")
            ref.verified = False
            continue

        if ref.start_line is None:
            ref.start_line = s_line
            repaired_fields.append(f"evidence_reference.start_line({norm_path})")
        if ref.end_line is None:
            ref.end_line = e_line
            repaired_fields.append(f"evidence_reference.end_line({norm_path})")

        snippet_ok, overlap_ratio, canonical = _compare_snippet_to_source(
            ref.snippet,
            lines,
            s_line,
            e_line,
        )
        ref.canonical_snippet = canonical
        if not snippet_ok:
            ref.snippet_status = "rejected_fabricated"
            ref.verified = False
            ref.verification_note = (
                f"Supplied snippet did not match base-commit source lines {s_line}-{e_line} "
                f"(token match {overlap_ratio:.2f})."
            )
            invalid_reasons.append(
                f"Fabricated or contradictory snippet in evidence for {norm_path}:{s_line}-{e_line}."
            )
            continue

        if not ref.snippet:
            ref.snippet = canonical
            ref.snippet_status = "repaired_from_source"
            repaired_fields.append(f"evidence_reference.snippet({norm_path})")
        elif _normalize_code_text(ref.snippet) != _normalize_code_text(canonical):
            ref.snippet = canonical
            ref.snippet_status = "repaired_from_source"
            repaired_fields.append(f"evidence_reference.canonical_snippet({norm_path})")
        else:
            ref.snippet_status = "matched_source"

        ref.verified = True
        ref.verification_note = "Verified against Phase 2 profile and base-commit checkout."
        valid_evidence_count += 1
        if norm_path not in verified_paths:
            verified_paths.append(norm_path)

    # 5. Validate explicit test file paths referenced anywhere in strategy or risk areas.
    test_text = "\n".join([candidate.proposed_test_strategy, *candidate.regression_risk_areas])
    for match_path in sorted(set(_TEST_FILE_REF_RE.findall(test_text))):
        norm_test = _normalize_repo_path(match_path)
        if norm_test in profile.test_files_by_path or norm_test in profile.files_by_path:
            validated_test_refs.append(norm_test)
        else:
            invalid_reasons.append(
                f"Referenced existing test path does not exist at base commit: {norm_test!r}."
            )

    # Bounded evidence backfill only when zero invalid reasons exist and explicit verified anchors map cleanly.
    if (
        valid_evidence_count == 0
        and not invalid_reasons
        and matched_symbols_from_names
    ):
        for sym in matched_symbols_from_names[:2]:
            s_path = str(sym.get("path") or "")
            s_start = int(sym.get("start_line") or 1)
            s_end = int(sym.get("end_line") or s_start)
            ok, snippet, rs, re_line, _ = retriever.read_span(s_path, s_start, s_end, max_lines=25)
            lines_for_sym = retriever.read_lines(s_path) or []
            canon = "\n".join(lines_for_sym[rs - 1 : re_line])[:300]
            if ok:
                candidate.evidence_references.append(
                    EvidenceReference(
                        file_path=s_path,
                        start_line=rs,
                        end_line=re_line,
                        definition_id=sym.get("definition_id"),
                        logical_symbol_id=sym.get("logical_symbol_id"),
                        qualified_name=sym.get("qualified_name"),
                        source_kind="source_code",
                        snippet=canon or snippet[:300],
                        canonical_snippet=canon,
                        snippet_status="repaired_from_source",
                        referenced_symbol_verified=True,
                        rationale="Backfilled from verified affected symbol definition.",
                        verified=True,
                        verification_note="Bounded profile-backed repair from verified symbol.",
                    )
                )
                valid_evidence_count += 1
                if s_path not in verified_paths:
                    verified_paths.append(s_path)
        if valid_evidence_count > 0:
            repaired_fields.append("evidence_references")

    if valid_evidence_count == 0:
        invalid_reasons.append("Candidate has zero verified evidence references in the base repository.")
    if not valid_modules and not verified_def_ids:
        invalid_reasons.append("Candidate does not anchor to any verified module or symbol definition.")

    verified_def_ids = list(dict.fromkeys(verified_def_ids))
    repaired_fields = list(dict.fromkeys(repaired_fields))
    invalid_reasons = list(dict.fromkeys(invalid_reasons))
    validated_test_refs = list(dict.fromkeys(validated_test_refs))
    ambiguous_symbols = list(dict.fromkeys(ambiguous_symbols))

    return EvidenceValidationResult(
        passed=(len(invalid_reasons) == 0 and valid_evidence_count > 0),
        valid_evidence_count=valid_evidence_count,
        invalid_reasons=invalid_reasons,
        repaired_fields=repaired_fields,
        verified_file_paths=verified_paths,
        verified_definition_ids=verified_def_ids,
        validated_test_references=validated_test_refs,
        ambiguous_symbols=ambiguous_symbols,
    )
