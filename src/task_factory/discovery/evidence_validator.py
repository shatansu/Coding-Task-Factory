"""Evidence verification and bounded profile-backed repair for generated feature candidates."""

from __future__ import annotations

from task_factory.discovery.context_retriever import WorkspaceContextRetriever
from task_factory.discovery.models import EvidenceReference, EvidenceValidationResult, FeatureCandidate
from task_factory.discovery.profile_loader import LoadedRepositoryProfile


def _normalize_repo_path(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("./")


def _lookup_symbol_candidates(
    profile: LoadedRepositoryProfile,
    symbol_name: str,
    allowed_modules: set[str],
) -> list[dict]:
    """Find profile symbols matching an unqualified or dotted symbol name without guessing."""
    matches = list(profile.symbols_by_name.get(symbol_name, []))
    if not matches and "." in symbol_name:
        short_name = symbol_name.rsplit(".", 1)[-1]
        matches = list(profile.symbols_by_name.get(short_name, []))
    if allowed_modules:
        scoped = [m for m in matches if m.get("module_name") in allowed_modules]
        if scoped:
            return scoped
    return matches


def validate_and_repair_candidate_evidence(
    candidate: FeatureCandidate,
    *,
    profile: LoadedRepositoryProfile,
    retriever: WorkspaceContextRetriever,
) -> EvidenceValidationResult:
    """Validate every file, line range, module, and symbol ID cited by a candidate."""
    invalid_reasons: list[str] = []
    repaired_fields: list[str] = []
    verified_paths: list[str] = []
    verified_def_ids: list[str] = []

    known_files = set(profile.files_by_path) | set(profile.modules_by_path) | set(profile.docs_by_path) | set(profile.test_files_by_path)

    # 1. Verify affected modules against analyzed modules.
    valid_modules: list[str] = []
    for mod in candidate.affected_modules:
        if mod in profile.modules_by_name:
            valid_modules.append(mod)
        else:
            invalid_reasons.append(f"Fabricated or unanalyzed module reference: {mod!r}")
    allowed_mod_set = set(valid_modules)

    # 2. Verify cited definition_ids and logical_symbol_ids strictly against profile indices.
    for def_id in candidate.affected_definition_ids:
        sym = profile.symbols_by_definition_id.get(def_id)
        if sym is None:
            invalid_reasons.append(f"Non-existent definition_id: {def_id!r}")
        else:
            verified_def_ids.append(def_id)

    for logical_id in candidate.affected_logical_symbol_ids:
        if logical_id not in profile.symbols_by_logical_id:
            invalid_reasons.append(f"Non-existent logical_symbol_id: {logical_id!r}")

    # 3. Verify affected_symbols and perform bounded deterministic ID backfill if needed.
    matched_symbols_from_names: list[dict] = []
    for sym_name in candidate.affected_symbols:
        matches = _lookup_symbol_candidates(profile, sym_name, allowed_mod_set)
        if not matches:
            invalid_reasons.append(f"Unverified symbol name not found in profile: {sym_name!r}")
            continue
        matched_symbols_from_names.extend(matches)

    if matched_symbols_from_names and not invalid_reasons:
        # Prefer concrete definitions over overloads when backfilling missing definition IDs.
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

    # 4. Verify every EvidenceReference path, line bounds, and optional symbol ID against disk.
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

        total_lines = max(1, len(lines))
        if ref.start_line is not None:
            if ref.start_line < 1 or ref.start_line > total_lines:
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
            if not ref.logical_symbol_id and sym.get("logical_symbol_id"):
                ref.logical_symbol_id = str(sym["logical_symbol_id"])
                repaired_fields.append("evidence_reference.logical_symbol_id")

        if ref.logical_symbol_id and ref.logical_symbol_id not in profile.symbols_by_logical_id:
            invalid_reasons.append(
                f"Evidence references non-existent logical_symbol_id: {ref.logical_symbol_id!r}"
            )
            ref.verified = False
            continue

        ok, snippet, s_line, e_line, _ = retriever.read_span(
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
        if not ref.snippet:
            ref.snippet = snippet[:300]

        ref.verified = True
        ref.verification_note = "Verified against Phase 2 profile and base-commit checkout."
        valid_evidence_count += 1
        if norm_path not in verified_paths:
            verified_paths.append(norm_path)

    # Bounded evidence backfill from verified affected modules ONLY when no invalid reasons exist
    # and candidate cited valid modules/symbols without explicit EvidenceReference objects.
    if (
        valid_evidence_count == 0
        and not invalid_reasons
        and (valid_modules or matched_symbols_from_names)
    ):
        for sym in matched_symbols_from_names[:2]:
            s_path = str(sym.get("path") or "")
            s_start = int(sym.get("start_line") or 1)
            s_end = int(sym.get("end_line") or s_start)
            ok, snippet, rs, re_line, _ = retriever.read_span(s_path, s_start, s_end, max_lines=25)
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
                        snippet=snippet[:300],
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

    # Preserve uniqueness cleanly.
    verified_def_ids = list(dict.fromkeys(verified_def_ids))
    repaired_fields = list(dict.fromkeys(repaired_fields))
    invalid_reasons = list(dict.fromkeys(invalid_reasons))

    return EvidenceValidationResult(
        passed=(len(invalid_reasons) == 0 and valid_evidence_count > 0),
        valid_evidence_count=valid_evidence_count,
        invalid_reasons=invalid_reasons,
        repaired_fields=repaired_fields,
        verified_file_paths=verified_paths,
        verified_definition_ids=verified_def_ids,
    )
