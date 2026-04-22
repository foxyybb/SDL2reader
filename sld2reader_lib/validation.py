from __future__ import annotations

import contextlib
import gzip
import io
import json
import re
import shutil
import struct
import subprocess
from collections import defaultdict
from pathlib import Path

from .aliasing import ALIAS_MODE_FORMAT_FAITHFUL, ALIAS_MODE_LEGACY
from .artd import analyze_546c_article_codec
from .container import load_dictionary, parse_dictionary_header
from .exporters import export_546c_abh, export_546c_artd
from .inspection import build_inspection_summary
from .packed import iter_546c_export_entries
from .shared import SLD2Error, print_written_paths, write_json_document

DEFAULT_VALIDATION_HEADWORDS = ("06-nummer", "101'tje", "11 juliviering")
NOISY_ALIAS_TARGETS = {
    "nummer": {"06-nummer", "btw-nummer", "E-nummer", "ICE-nummer", "nummertje"},
}
NOISY_ALIAS_KEYS = ("chef", "tje")
UNESCAPED_DSL_TAG_RE = re.compile(r"(?<!\\)\[[^\n\]]+\]")


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _validate_546c_structured_jsonl(
    flat_rows: list[dict[str, object]],
    path: Path,
    *,
    sample_headwords: set[str] | None = None,
) -> tuple[dict[str, object], list[str]]:
    checks: dict[str, object] = {
        "exists": path.exists(),
        "expected_flat_row_count": len(flat_rows),
        "row_count": 0,
        "sample_headwords_found": [],
        "rows_matching_flat_export": 0,
        "rows_with_article_tree": 0,
        "rows_with_article_root": 0,
        "rows_with_matching_root_metadata": 0,
        "rows_with_children_list": 0,
        "rows_with_root_children": 0,
        "rows_with_matching_semantic_node_count": 0,
        "rows_with_text_nodes": 0,
        "rows_with_valid_unresolved_node_count": 0,
    }
    issues: list[str] = []
    if not path.exists():
        issues.append("Full export did not write 546C_artd_structured_entries.jsonl.")
        return checks, issues

    expected_flat_row_count = len(flat_rows)
    row_count = 0
    rows_matching_flat_export = 0
    rows_with_article_tree = 0
    rows_with_article_root = 0
    rows_with_matching_root_metadata = 0
    rows_with_children_list = 0
    rows_with_root_children = 0
    rows_with_matching_semantic_node_count = 0
    rows_with_visible_text = 0
    rows_with_text_nodes = 0
    rows_with_valid_unresolved_node_count = 0
    rows_with_blocks = 0
    sample_headwords_found: set[str] = set()
    row_issues: list[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                row_issues.append(
                    f"Full structured JSONL row {line_number} was not valid JSON: {exc.msg}."
                )
                continue

            row_count += 1
            sample_label = (
                repr(row.get("headword"))
                if row.get("headword") is not None
                else f"a_index {row.get('a_index')!r}"
            )
            headword = row.get("headword")
            if sample_headwords and isinstance(headword, str) and headword in sample_headwords:
                sample_headwords_found.add(headword)

            if row_count > expected_flat_row_count:
                row_issues.append(
                    f"Full structured JSONL row {line_number} exceeded the full flat JSONL row count."
                )
                continue

            flat_row = flat_rows[row_count - 1]
            mismatch_fields = [key for key in flat_row if row.get(key) != flat_row.get(key)]
            if mismatch_fields:
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} did not preserve flat export fields: {mismatch_fields}."
                )
            else:
                rows_matching_flat_export += 1

            block_count = _coerce_int(row.get("block_count")) or 0
            if block_count > 0:
                rows_with_blocks += 1
            if str(row.get("article_text") or ""):
                rows_with_visible_text += 1

            article_tree = row.get("article_tree")
            if not isinstance(article_tree, dict):
                row_issues.append(f"Full structured JSONL row {line_number} for {sample_label} did not include an article_tree object.")
                continue

            rows_with_article_tree += 1
            if article_tree.get("node_type") == "article":
                rows_with_article_root += 1
            else:
                row_issues.append(f"Full structured JSONL row {line_number} for {sample_label} did not keep an article root node.")

            root_metadata_ok = True
            if article_tree.get("headword") != row.get("headword"):
                root_metadata_ok = False
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} article_tree.headword did not match the row headword."
                )
            if article_tree.get("a_index") != row.get("a_index"):
                root_metadata_ok = False
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} article_tree.a_index did not match the row a_index."
                )
            if article_tree.get("start_bit") != row.get("article_start_bit"):
                root_metadata_ok = False
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} article_tree.start_bit did not match article_start_bit."
                )
            if article_tree.get("end_bit") != row.get("article_end_bit"):
                root_metadata_ok = False
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} article_tree.end_bit did not match article_end_bit."
                )
            if article_tree.get("visible_text") != row.get("article_text"):
                root_metadata_ok = False
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} article_tree.visible_text did not match article_text."
                )
            if _coerce_int(article_tree.get("block_count")) != block_count:
                root_metadata_ok = False
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} article_tree.block_count did not match block_count."
                )
            semantic_status = article_tree.get("semantic_status")
            if not isinstance(semantic_status, str) or not semantic_status:
                root_metadata_ok = False
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} did not report a root semantic_status."
                )
            if root_metadata_ok:
                rows_with_matching_root_metadata += 1

            children = article_tree.get("children")
            if isinstance(children, list):
                rows_with_children_list += 1
                if children:
                    rows_with_root_children += 1
                elif block_count > 0:
                    row_issues.append(
                        f"Full structured JSONL row {line_number} for {sample_label} had blocks but no root children in article_tree."
                    )
            else:
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} did not expose article_tree.children as a list."
                )

            actual_node_count = 0
            text_node_count = 0
            for node in _iter_tree_nodes(article_tree):
                actual_node_count += 1
                if str(node.get("node_type") or "") == "text":
                    text_node_count += 1

            semantic_node_count = _coerce_int(row.get("semantic_node_count"))
            if semantic_node_count == actual_node_count:
                rows_with_matching_semantic_node_count += 1
            else:
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} semantic_node_count did not match the traversed article_tree node count."
                )

            if text_node_count > 0:
                rows_with_text_nodes += 1
            elif str(row.get("article_text") or ""):
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} had visible article text but no text nodes in article_tree."
                )

            unresolved_node_count = _coerce_int(row.get("unresolved_node_count"))
            if unresolved_node_count is not None and unresolved_node_count >= 0:
                rows_with_valid_unresolved_node_count += 1
            else:
                row_issues.append(
                    f"Full structured JSONL row {line_number} for {sample_label} did not report a valid unresolved_node_count."
                )

    checks.update(
        {
            "row_count": row_count,
            "sample_headwords_found": sorted(sample_headwords_found),
            "rows_matching_flat_export": rows_matching_flat_export,
            "rows_with_article_tree": rows_with_article_tree,
            "rows_with_article_root": rows_with_article_root,
            "rows_with_matching_root_metadata": rows_with_matching_root_metadata,
            "rows_with_children_list": rows_with_children_list,
            "rows_with_root_children": rows_with_root_children,
            "rows_with_matching_semantic_node_count": rows_with_matching_semantic_node_count,
            "rows_with_text_nodes": rows_with_text_nodes,
            "rows_with_valid_unresolved_node_count": rows_with_valid_unresolved_node_count,
        }
    )

    if row_count != expected_flat_row_count:
        issues.append("Full structured JSONL row count did not match the full flat JSONL export row count.")
    if rows_matching_flat_export != min(row_count, expected_flat_row_count):
        issues.append("Full structured JSONL did not preserve every flat export field.")
    if rows_with_article_tree != row_count:
        issues.append("Not every full structured JSONL row included an article_tree object.")
    if rows_with_article_root != rows_with_article_tree:
        issues.append("Not every full structured JSONL row retained an article root node.")
    if rows_with_matching_root_metadata != rows_with_article_tree:
        issues.append("Not every full structured article tree preserved the expected root metadata.")
    if rows_with_children_list != rows_with_article_tree:
        issues.append("Not every full structured article tree exposed root children as a list.")
    if rows_with_root_children != rows_with_blocks:
        issues.append("Not every non-empty full structured article tree retained root children.")
    if rows_with_matching_semantic_node_count != rows_with_article_tree:
        issues.append("Not every full structured article reported a matching semantic_node_count.")
    if rows_with_text_nodes != rows_with_visible_text:
        issues.append("Not every visible full structured article retained text nodes in article_tree.")
    if rows_with_valid_unresolved_node_count != row_count:
        issues.append("Not every full structured article reported a valid unresolved_node_count.")

    if sample_headwords:
        missing_sample_headwords = sorted(sample_headwords - sample_headwords_found)
        if missing_sample_headwords:
            issues.append(f"Full structured JSONL export is missing sample headword(s): {missing_sample_headwords}.")

    if row_issues:
        issues.extend(row_issues[:20])
        if len(row_issues) > 20:
            issues.append(f"Suppressed {len(row_issues) - 20} additional full structured JSONL issue(s).")
    return checks, issues


def _read_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _collect_expected_546c_stats(
    blob: bytes,
    records,
    *,
    alias_mode: str = ALIAS_MODE_FORMAT_FAITHFUL,
) -> tuple[dict[str, int], dict[str, dict[str, object]], dict[str, object] | None]:
    total_ref_count = 0
    dsl_entry_count = 0
    missing_h_entry_count = 0
    sample_rows: dict[str, dict[str, object]] = {}
    missing_h_row: dict[str, object] | None = None

    for entry in iter_546c_export_entries(blob, records, alias_mode=alias_mode)[1]:
        total_ref_count += 1
        if entry.status == "ok":
            dsl_entry_count += 1
        else:
            missing_h_entry_count += 1
            if missing_h_row is None:
                missing_h_row = entry.to_json()
        if entry.headword in DEFAULT_VALIDATION_HEADWORDS:
            sample_rows[entry.headword] = entry.to_json()

    return (
        {
            "total_ref_count": total_ref_count,
            "dsl_entry_count": dsl_entry_count,
            "missing_h_entry_count": missing_h_entry_count,
            "placeholder_dsl_entry_count": missing_h_entry_count,
        },
        sample_rows,
        missing_h_row,
    )


def _check_dsl_escaping(dsl_path: Path) -> list[str]:
    issues: list[str] = []
    with dsl_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.startswith("\t"):
                continue
            match = UNESCAPED_DSL_TAG_RE.search(line)
            if match:
                issues.append(f"line {line_number}: {line.rstrip()}")
            if len(issues) >= 10:
                break
    return issues


def _coerce_int(value: object) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _validate_alias_selection(
    rows: list[dict[str, object]],
    manifest_stats: dict[str, object],
    *,
    expected_mode: str,
) -> tuple[dict[str, object], list[str]]:
    checks: dict[str, object] = {
        "row_count": len(rows),
        "alias_selection_mode": expected_mode,
        "export_alias_count": 0,
        "raw_search_term_count": 0,
        "rejected_search_term_count": 0,
        "entries_with_export_aliases": 0,
        "entries_with_raw_search_terms": 0,
        "single_character_alias_targets": {},
        "noisy_alias_targets": {},
    }
    issues: list[str] = []

    alias_targets: defaultdict[str, set[str]] = defaultdict(set)
    single_character_alias_targets: defaultdict[str, set[str]] = defaultdict(set)
    mode_mismatches: list[str] = []
    alias_subset_issues: list[str] = []
    overlap_issues: list[str] = []
    export_alias_count = 0
    raw_search_term_count = 0
    rejected_search_term_count = 0
    entries_with_export_aliases = 0
    entries_with_raw_search_terms = 0

    for row in rows:
        headword = str(row.get("headword", ""))
        aliases = _coerce_string_list(row.get("aliases"))
        export_aliases = _coerce_string_list(row.get("export_aliases"))
        raw_search_terms = _coerce_string_list(row.get("raw_search_terms"))
        rejected_search_terms = _coerce_string_list(row.get("rejected_search_terms"))
        alias_selection_mode = row.get("alias_selection_mode")

        if alias_selection_mode != expected_mode and len(mode_mismatches) < 10:
            mode_mismatches.append(headword or "<missing-headword>")
        if export_aliases and export_aliases != aliases and len(alias_subset_issues) < 10:
            alias_subset_issues.append(headword or "<missing-headword>")
        if set(aliases) - set(raw_search_terms) and len(alias_subset_issues) < 10:
            alias_subset_issues.append(headword or "<missing-headword>")
        if set(aliases) & set(rejected_search_terms) and len(overlap_issues) < 10:
            overlap_issues.append(headword or "<missing-headword>")

        export_alias_count += len(aliases)
        raw_search_term_count += len(raw_search_terms)
        rejected_search_term_count += len(rejected_search_terms)
        if aliases:
            entries_with_export_aliases += 1
        if raw_search_terms:
            entries_with_raw_search_terms += 1

        for alias in aliases:
            alias_targets[alias].add(headword)
            if len(alias) == 1:
                single_character_alias_targets[alias].add(headword)

    checks["export_alias_count"] = export_alias_count
    checks["raw_search_term_count"] = raw_search_term_count
    checks["rejected_search_term_count"] = rejected_search_term_count
    checks["entries_with_export_aliases"] = entries_with_export_aliases
    checks["entries_with_raw_search_terms"] = entries_with_raw_search_terms
    checks["single_character_alias_targets"] = {
        alias: sorted(targets)
        for alias, targets in sorted(single_character_alias_targets.items(), key=lambda item: item[0])
    }
    checks["noisy_alias_targets"] = {
        alias: sorted(alias_targets.get(alias, set()))
        for alias in sorted(set(NOISY_ALIAS_TARGETS) | set(NOISY_ALIAS_KEYS))
        if alias_targets.get(alias)
    }

    if mode_mismatches:
        issues.append(f"Alias selection mode metadata mismatched on rows: {mode_mismatches}.")
    if alias_subset_issues:
        issues.append(f"Some rows reported aliases outside raw_search_terms/export_aliases consistency: {alias_subset_issues}.")
    if overlap_issues:
        issues.append(f"Some rows reported aliases that also remained in rejected_search_terms: {overlap_issues}.")

    manifest_pairs = {
        "export_alias_count": export_alias_count,
        "raw_search_term_count": raw_search_term_count,
        "rejected_search_term_count": rejected_search_term_count,
        "entries_with_export_aliases": entries_with_export_aliases,
        "entries_with_raw_search_terms": entries_with_raw_search_terms,
    }
    for key, actual_value in manifest_pairs.items():
        manifest_value = _coerce_int(manifest_stats.get(key))
        checks[f"manifest_{key}"] = manifest_value
        if manifest_value != actual_value:
            issues.append(f"Manifest {key} did not match the written row data.")

    if expected_mode == ALIAS_MODE_FORMAT_FAITHFUL:
        if export_alias_count <= 0:
            issues.append("Format-faithful alias mode did not export any aliases.")
        if rejected_search_term_count <= 0:
            issues.append("Format-faithful alias mode did not reject any raw B-layer search terms.")
        if single_character_alias_targets:
            issues.append("Format-faithful alias mode still exported single-character aliases.")
        for alias, unexpected_targets in NOISY_ALIAS_TARGETS.items():
            leaked_targets = alias_targets.get(alias, set()) & unexpected_targets
            if leaked_targets:
                issues.append(
                    f"Format-faithful alias mode still exported noisy alias {alias!r} for {sorted(leaked_targets)}."
                )
        for alias in NOISY_ALIAS_KEYS:
            if alias_targets.get(alias):
                issues.append(
                    f"Format-faithful alias mode still exported noisy alias {alias!r} for {sorted(alias_targets[alias])}."
                )
    elif expected_mode == ALIAS_MODE_LEGACY and rejected_search_term_count != 0:
        issues.append("Legacy alias mode should not reject any raw B-layer search terms.")

    return checks, issues


def _iter_tree_nodes(node: dict[str, object]):
    yield node
    for child in node.get("children", []):
        if isinstance(child, dict):
            yield from _iter_tree_nodes(child)


def _validate_546c_fidelity_samples(
    codec_summary: dict[str, object],
    fidelity_payload: dict[str, object],
) -> tuple[dict[str, object], list[str]]:
    issues: list[str] = []
    checks: dict[str, object] = {
        "article_codec_summary_status": codec_summary.get("status"),
        "fidelity_status": fidelity_payload.get("status"),
        "sample_count": 0,
        "css_ref_count": 0,
    }

    fidelity_summary = codec_summary.get("fidelity_sample_summary")
    if not isinstance(fidelity_summary, dict):
        issues.append("546C article codec summary did not include fidelity_sample_summary.")
        fidelity_summary = {}

    samples = fidelity_payload.get("samples")
    if not isinstance(samples, list):
        issues.append("546C fidelity samples payload did not contain a samples list.")
        return checks, issues

    checks["sample_count"] = len(samples)
    if not samples:
        issues.append("546C fidelity samples payload did not contain any curated samples.")
    if fidelity_payload.get("status") != "curated-fidelity-samples":
        issues.append("546C fidelity samples payload reported an unexpected status.")
    if fidelity_summary:
        if fidelity_summary.get("status") != fidelity_payload.get("status"):
            issues.append("546C article codec summary fidelity status did not match 546C_fidelity_samples.json.")
        if fidelity_summary.get("sample_count") != len(samples):
            issues.append("546C article codec summary fidelity sample count did not match 546C_fidelity_samples.json.")

    semantic_tree_format = fidelity_payload.get("semantic_tree_format")
    if not isinstance(semantic_tree_format, dict):
        issues.append("546C fidelity samples payload did not include semantic_tree_format metadata.")
    else:
        checks["semantic_tree_format_version"] = _coerce_int(semantic_tree_format.get("version"))
        resolved_node_types = semantic_tree_format.get("resolved_node_types")
        if checks["semantic_tree_format_version"] is None or int(checks["semantic_tree_format_version"]) < 1:
            issues.append("546C fidelity samples payload reported an invalid semantic tree format version.")
        if not isinstance(resolved_node_types, list):
            issues.append("546C fidelity samples payload did not include resolved semantic node types.")
        else:
            resolved_node_type_names = {str(item) for item in resolved_node_types}
            if not {"article", "text"}.issubset(resolved_node_type_names):
                issues.append("546C fidelity samples payload did not advertise the expected core semantic node types.")
        optional_node_annotations = semantic_tree_format.get("optional_node_annotations")
        if not isinstance(optional_node_annotations, list):
            issues.append("546C fidelity samples payload did not include optional semantic tree annotations.")
        else:
            checks["optional_node_annotation_count"] = len(optional_node_annotations)
            optional_node_annotation_names = {str(item) for item in optional_node_annotations}
            if not {"css_ref_hint", "layout_hint"}.issubset(optional_node_annotation_names):
                issues.append(
                    "546C fidelity samples payload did not advertise the expected optional semantic tree annotations."
                )

    histogram_sizes: dict[str, int] = {}
    for histogram_key in (
        "global_control_kind_histogram",
        "global_meta_bucket_histogram",
        "global_meta_type_histogram",
        "global_semantic_node_histogram",
    ):
        histogram = fidelity_payload.get(histogram_key)
        if isinstance(histogram, dict):
            histogram_sizes[histogram_key] = len(histogram)
            if not histogram:
                issues.append(f"546C fidelity samples payload did not contain a non-empty {histogram_key}.")
        else:
            histogram_sizes[histogram_key] = 0
            issues.append(f"546C fidelity samples payload did not contain a {histogram_key} map.")
    checks["global_histogram_sizes"] = histogram_sizes

    semantic_histogram = fidelity_payload.get("global_semantic_node_histogram")
    if isinstance(semantic_histogram, dict):
        article_root_count = _coerce_int(semantic_histogram.get("article")) or 0
        checks["global_article_root_count"] = article_root_count
        if article_root_count != len(samples):
            issues.append("546C fidelity semantic histogram did not record one article root per sample.")

    css_ref_catalog = fidelity_payload.get("css_ref_catalog")
    if not isinstance(css_ref_catalog, dict):
        issues.append("546C fidelity samples payload did not include css_ref_catalog.")
    else:
        checks["css_ref_catalog_status"] = css_ref_catalog.get("status")
        css_ref_notes = css_ref_catalog.get("notes")
        if css_ref_notes is not None and not isinstance(css_ref_notes, list):
            issues.append("546C fidelity CSS ref catalog did not expose notes as a list.")
        css_refs = css_ref_catalog.get("refs")
        if not isinstance(css_refs, dict):
            issues.append("546C fidelity CSS ref catalog did not contain a refs mapping.")
            css_refs = {}
        checks["css_ref_count"] = len(css_refs)
        if fidelity_summary and fidelity_summary.get("css_ref_count") != len(css_refs):
            issues.append("546C article codec summary CSS ref count did not match 546C_fidelity_samples.json.")
        malformed_css_refs: list[str] = []
        for ref_key, ref_payload in css_refs.items():
            ref_number = _coerce_int(ref_key)
            if ref_number is None or not isinstance(ref_payload, dict):
                malformed_css_refs.append(str(ref_key))
                continue
            if _coerce_int(ref_payload.get("css_ref")) != ref_number:
                malformed_css_refs.append(str(ref_key))
            if len(malformed_css_refs) >= 5:
                break
        if malformed_css_refs:
            issues.append(f"546C fidelity CSS ref catalog contained malformed entries: {malformed_css_refs}.")

    sample_checks = {
        "samples_with_blocks": 0,
        "samples_with_visible_blocks": 0,
        "samples_with_article_root": 0,
        "samples_with_children": 0,
        "samples_with_html_renderer": 0,
        "samples_with_text_nodes": 0,
    }
    sample_issues: list[str] = []
    for sample in samples:
        sample_label = repr(sample.get("headword")) if sample.get("headword") is not None else f"a_index {sample.get('a_index')!r}"
        block_count = _coerce_int(sample.get("block_count")) or 0
        visible_block_count = _coerce_int(sample.get("visible_block_count")) or 0
        if block_count > 0:
            sample_checks["samples_with_blocks"] += 1
        if visible_block_count > 0:
            sample_checks["samples_with_visible_blocks"] += 1

        article_tree = sample.get("article_tree")
        if not isinstance(article_tree, dict):
            sample_issues.append(f"Fidelity sample {sample_label} did not include an article_tree object.")
            continue

        if article_tree.get("node_type") == "article":
            sample_checks["samples_with_article_root"] += 1
        else:
            sample_issues.append(f"Fidelity sample {sample_label} did not keep an article root node.")

        children = article_tree.get("children")
        if isinstance(children, list) and children:
            sample_checks["samples_with_children"] += 1
        elif block_count > 0:
            sample_issues.append(f"Fidelity sample {sample_label} had blocks but no root children in article_tree.")

        if article_tree.get("a_index") != sample.get("a_index"):
            sample_issues.append(f"Fidelity sample {sample_label} article_tree.a_index did not match the sample metadata.")
        if article_tree.get("headword") != sample.get("headword"):
            sample_issues.append(f"Fidelity sample {sample_label} article_tree.headword did not match the sample metadata.")
        if article_tree.get("start_bit") != sample.get("article_start_bit"):
            sample_issues.append(f"Fidelity sample {sample_label} article_tree.start_bit did not match article_start_bit.")
        if article_tree.get("end_bit") != sample.get("article_end_bit"):
            sample_issues.append(f"Fidelity sample {sample_label} article_tree.end_bit did not match article_end_bit.")
        if _coerce_int(article_tree.get("block_count")) != block_count:
            sample_issues.append(f"Fidelity sample {sample_label} article_tree.block_count did not match block_count.")

        actual_node_count = sum(1 for _ in _iter_tree_nodes(article_tree))
        if _coerce_int(sample.get("semantic_node_count")) != actual_node_count:
            sample_issues.append(
                f"Fidelity sample {sample_label} semantic_node_count did not match the traversed article_tree node count."
            )

        text_node_count = sum(1 for node in _iter_tree_nodes(article_tree) if str(node.get("node_type") or "") == "text")
        if text_node_count > 0:
            sample_checks["samples_with_text_nodes"] += 1
        elif visible_block_count > 0:
            sample_issues.append(f"Fidelity sample {sample_label} had visible blocks but no text nodes in article_tree.")

        semantic_node_histogram = sample.get("semantic_node_histogram")
        if not isinstance(semantic_node_histogram, dict):
            sample_issues.append(f"Fidelity sample {sample_label} did not include semantic_node_histogram.")
        elif (_coerce_int(semantic_node_histogram.get("article")) or 0) != 1:
            sample_issues.append(f"Fidelity sample {sample_label} semantic_node_histogram did not count exactly one article root.")

        inspection_html_like = sample.get("inspection_html_like")
        if isinstance(inspection_html_like, str) and inspection_html_like.strip():
            sample_checks["samples_with_html_renderer"] += 1
            stripped_html_like = inspection_html_like.strip()
            if not stripped_html_like.startswith("<article") or not stripped_html_like.endswith("</article>"):
                sample_issues.append(
                    f"Fidelity sample {sample_label} inspection_html_like did not render as an article wrapper."
                )
        else:
            sample_issues.append(f"Fidelity sample {sample_label} did not include inspection_html_like output.")

    checks.update(sample_checks)
    if sample_checks["samples_with_article_root"] != len(samples):
        issues.append("Not every fidelity sample exposed an article-rooted semantic tree.")
    if sample_checks["samples_with_children"] != sample_checks["samples_with_blocks"]:
        issues.append("Not every non-empty fidelity sample tree retained root children.")
    if sample_checks["samples_with_html_renderer"] != len(samples):
        issues.append("Not every fidelity sample included inspection_html_like output.")
    if sample_checks["samples_with_text_nodes"] != sample_checks["samples_with_visible_blocks"]:
        issues.append("Not every fidelity sample with visible blocks retained text nodes in article_tree.")

    if sample_issues:
        issues.extend(sample_issues[:20])
        if len(sample_issues) > 20:
            issues.append(f"Suppressed {len(sample_issues) - 20} additional fidelity sample issue(s).")
    return checks, issues


def _parse_idx(path: Path) -> list[tuple[str, int, int]]:
    data = path.read_bytes()
    position = 0
    entries: list[tuple[str, int, int]] = []
    while position < len(data):
        end = data.index(b"\x00", position)
        word = data[position:end].decode("utf-8")
        position = end + 1
        offset, size = struct.unpack(">II", data[position : position + 8])
        position += 8
        entries.append((word, offset, size))
    return entries


def _parse_syn(path: Path, idx_entries: list[tuple[str, int, int]]) -> dict[str, list[str]]:
    result: defaultdict[str, list[str]] = defaultdict(list)
    if not path.exists():
        return dict(result)
    data = path.read_bytes()
    position = 0
    while position < len(data):
        end = data.index(b"\x00", position)
        word = data[position:end].decode("utf-8")
        position = end + 1
        entry_index = struct.unpack(">I", data[position : position + 4])[0]
        position += 4
        result[word].append(idx_entries[entry_index][0])
    return dict(result)


def _read_dict_bytes(base_path: Path) -> bytes:
    dictzip_path = base_path.with_suffix(".dict.dz")
    raw_path = base_path.with_suffix(".dict")
    if dictzip_path.exists():
        with gzip.open(dictzip_path, "rb") as handle:
            return handle.read()
    return raw_path.read_bytes()


def _lookup_article(entry_map: dict[str, tuple[int, int]], article_bytes: bytes, word: str) -> str:
    offset, size = entry_map[word]
    return article_bytes[offset : offset + size].decode("utf-8")


def _run_stardict_smoke_test(
    pyglossary_path: str,
    default_dir: Path,
    placeholders_dir: Path,
    sample_rows: dict[str, dict[str, object]],
    missing_h_row: dict[str, object] | None,
    *,
    alias_mode: str = ALIAS_MODE_FORMAT_FAITHFUL,
) -> dict[str, object]:
    issues: list[str] = []

    for current_dir in (default_dir, placeholders_dir):
        base_path = current_dir / "546C_abh"
        try:
            subprocess.run(
                [
                    pyglossary_path,
                    str(current_dir / "546C_abh.dsl"),
                    str(base_path.with_suffix(".ifo")),
                    "--read-format=ABBYYLingvoDSL",
                    "--write-format=Stardict",
                    "--sqlite",
                    "--no-color",
                    "-v2",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            issues.append(
                f"pyglossary failed for {current_dir.name}: "
                f"{(exc.stderr or exc.stdout or str(exc)).strip()}"
            )
            return {
                "status": "failed",
                "issues": issues,
            }

    default_idx = _parse_idx(default_dir / "546C_abh.idx")
    default_entry_map = {word: (offset, size) for word, offset, size in default_idx}
    default_syn = _parse_syn(default_dir / "546C_abh.syn", default_idx)
    default_articles = _read_dict_bytes(default_dir / "546C_abh")

    for word, row in sample_rows.items():
        if word not in default_entry_map:
            issues.append(f"StarDict smoke test missing headword {word!r}.")
            continue
        article = _lookup_article(default_entry_map, default_articles, word)
        if row["senses"] and row["senses"][0] not in article:
            issues.append(f"StarDict article for {word!r} did not contain the expected sense preview.")

    if alias_mode == ALIAS_MODE_LEGACY:
        alias_targets = set(default_syn.get("nummer", []))
        expected_alias_targets = NOISY_ALIAS_TARGETS["nummer"]
        missing_alias_targets = sorted(expected_alias_targets - alias_targets)
        if missing_alias_targets:
            issues.append(
                f"Legacy StarDict synonym map for 'nummer' missed expected targets: {missing_alias_targets}."
            )
    else:
        for alias, unexpected_targets in NOISY_ALIAS_TARGETS.items():
            leaked_targets = set(default_syn.get(alias, [])) & unexpected_targets
            if leaked_targets:
                issues.append(
                    f"Format-faithful StarDict synonym map still exported noisy alias {alias!r} for {sorted(leaked_targets)}."
                )
        for alias in NOISY_ALIAS_KEYS + ("e",):
            alias_targets = set(default_syn.get(alias, []))
            if alias_targets:
                issues.append(
                    f"Format-faithful StarDict synonym map still exported noisy alias {alias!r} for {sorted(alias_targets)}."
                )

    if missing_h_row is not None:
        place_idx = _parse_idx(placeholders_dir / "546C_abh.idx")
        place_entry_map = {word: (offset, size) for word, offset, size in place_idx}
        place_articles = _read_dict_bytes(placeholders_dir / "546C_abh")
        headword = str(missing_h_row["headword"])
        if headword not in place_entry_map:
            issues.append(f"Placeholder StarDict output is missing headword {headword!r}.")
        else:
            article = _lookup_article(place_entry_map, place_articles, headword)
            if "No H-layer gloss is available for this entry" not in article:
                issues.append("Placeholder StarDict article did not contain the expected placeholder text.")

    return {
        "status": "ok" if not issues else "failed",
        "issues": issues,
    }


def _run_stardict_smoke_test_single(
    pyglossary_path: str,
    export_dir: Path,
    *,
    stem: str,
    sample_expectations: dict[str, str],
    alias_mode: str = ALIAS_MODE_FORMAT_FAITHFUL,
) -> dict[str, object]:
    base_path = export_dir / stem
    issues: list[str] = []

    try:
        subprocess.run(
            [
                pyglossary_path,
                str(export_dir / f"{stem}.dsl"),
                str(base_path.with_suffix(".ifo")),
                "--read-format=ABBYYLingvoDSL",
                "--write-format=Stardict",
                "--sqlite",
                "--no-color",
                "-v2",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        issues.append((exc.stderr or exc.stdout or str(exc)).strip())
        return {
            "status": "failed",
            "issues": issues,
        }

    idx_entries = _parse_idx(export_dir / f"{stem}.idx")
    entry_map = {word: (offset, size) for word, offset, size in idx_entries}
    syn_map = _parse_syn(export_dir / f"{stem}.syn", idx_entries)
    article_bytes = _read_dict_bytes(base_path)

    for word, expected_text in sample_expectations.items():
        if word not in entry_map:
            issues.append(f"StarDict smoke test missing headword {word!r}.")
            continue
        article = _lookup_article(entry_map, article_bytes, word)
        if expected_text and expected_text not in article:
            issues.append(f"StarDict article for {word!r} did not contain the expected full-article phrase.")

    if alias_mode == ALIAS_MODE_LEGACY:
        alias_targets = set(syn_map.get("nummer", []))
        expected_alias_targets = NOISY_ALIAS_TARGETS["nummer"]
        missing_alias_targets = sorted(expected_alias_targets - alias_targets)
        if missing_alias_targets:
            issues.append(
                f"Legacy StarDict synonym map for 'nummer' missed expected targets: {missing_alias_targets}."
            )
    else:
        for alias, unexpected_targets in NOISY_ALIAS_TARGETS.items():
            leaked_targets = set(syn_map.get(alias, [])) & unexpected_targets
            if leaked_targets:
                issues.append(
                    f"Format-faithful StarDict synonym map still exported noisy alias {alias!r} for {sorted(leaked_targets)}."
                )
        for alias in NOISY_ALIAS_KEYS + ("e",):
            alias_targets = set(syn_map.get(alias, []))
            if alias_targets:
                issues.append(
                    f"Format-faithful StarDict synonym map still exported noisy alias {alias!r} for {sorted(alias_targets)}."
                )

    return {
        "status": "ok" if not issues else "failed",
        "issues": issues,
    }


def validate_546c(
    source: Path,
    output_dir: Path,
    *,
    external_smoke_test: bool = False,
    alias_mode: str = ALIAS_MODE_FORMAT_FAITHFUL,
) -> int:
    blob, clusters, records, dictionary_id = load_dictionary(source)
    if dictionary_id != "546C":
        raise SLD2Error("546C validation is currently implemented only for 546C.sdc.")

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_inspection_summary(source, blob, clusters, records, dictionary_id)
    expected_stats, sample_rows, missing_h_row = _collect_expected_546c_stats(
        blob,
        records,
        alias_mode=alias_mode,
    )
    dictionary_header = parse_dictionary_header(blob, records)
    expected_article_count = int(dictionary_header.get("number_of_articles", 0))

    report = {
        "input": source.name,
        "dictionary_id": dictionary_id,
        "status": "ok",
        "expected_stats": expected_stats,
        "expected_article_count": expected_article_count,
        "sample_headwords": sorted(sample_rows),
        "checks": {},
        "issues": [],
    }
    report["checks"]["alias_mode"] = alias_mode

    work_dir = output_dir / ".validate_546c_work"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        full_dir = work_dir / "full"
        default_dir = work_dir / "default"
        placeholders_dir = work_dir / "placeholders"
        article_codec_dir = work_dir / "article_codec"

        with contextlib.redirect_stdout(io.StringIO()):
            export_546c_artd(source, full_dir, summary, blob, records, alias_mode=alias_mode)
            export_546c_abh(
                source,
                default_dir,
                summary,
                blob,
                records,
                include_missing_h_placeholders=False,
                alias_mode=alias_mode,
            )
            export_546c_abh(
                source,
                placeholders_dir,
                summary,
                blob,
                records,
                include_missing_h_placeholders=True,
                alias_mode=alias_mode,
            )
            analyze_546c_article_codec(source, article_codec_dir)

        full_manifest = _read_json(full_dir / "546C_decoded_manifest.json")
        default_manifest = _read_json(default_dir / "546C_decoded_manifest.json")
        placeholders_manifest = _read_json(placeholders_dir / "546C_decoded_manifest.json")
        full_rows = _read_jsonl(full_dir / "546C_artd_entries.jsonl")
        full_structured_path = full_dir / "546C_artd_structured_entries.jsonl"
        default_rows = _read_jsonl(default_dir / "546C_abh_entries.jsonl")
        placeholders_rows = _read_jsonl(placeholders_dir / "546C_abh_entries.jsonl")

        report["checks"]["full_manifest_stats"] = full_manifest["stats"]
        report["checks"]["legacy_default_manifest_stats"] = default_manifest["stats"]
        report["checks"]["legacy_placeholder_manifest_stats"] = placeholders_manifest["stats"]
        full_export_files = {
            export["file"]
            for export in full_manifest.get("exports", [])
            if isinstance(export, dict) and isinstance(export.get("file"), str)
        }
        report["checks"]["full_manifest_export_files"] = sorted(full_export_files)
        if full_manifest["stats"]["decoded_article_count"] != expected_article_count:
            report["issues"].append("Full manifest decoded_article_count did not match HEAD.NumberOfArticles.")
        if full_manifest["stats"].get("structured_jsonl_entry_count") != expected_article_count:
            report["issues"].append("Full manifest structured_jsonl_entry_count did not match HEAD.NumberOfArticles.")
        if full_manifest["stats"]["dsl_entry_count"] != expected_article_count:
            report["issues"].append("Full DSL export did not cover every decoded article.")
        if full_manifest["stats"]["verified_artq_anchor_count"] != full_manifest["stats"]["artq_anchor_count"]:
            report["issues"].append("Full export did not report exact verification for every restored ARTQ anchor.")
        if "546C_artd_structured_entries.jsonl" not in full_export_files:
            report["issues"].append("Full manifest did not list 546C_artd_structured_entries.jsonl.")
        semantic_tree_format = full_manifest.get("semantic_tree_format")
        report["checks"]["full_manifest_semantic_tree_format"] = semantic_tree_format
        if not isinstance(semantic_tree_format, dict):
            report["issues"].append("Full manifest did not include semantic_tree_format metadata for the structured export.")
        else:
            semantic_tree_format_version = _coerce_int(semantic_tree_format.get("version"))
            if semantic_tree_format_version is None or semantic_tree_format_version < 1:
                report["issues"].append("Full manifest semantic_tree_format.version was missing or invalid.")
            resolved_node_types = semantic_tree_format.get("resolved_node_types")
            if not isinstance(resolved_node_types, list):
                report["issues"].append("Full manifest semantic_tree_format.resolved_node_types was missing or invalid.")
            else:
                resolved_node_type_names = {str(item) for item in resolved_node_types}
                if not {"article", "text"}.issubset(resolved_node_type_names):
                    report["issues"].append(
                        "Full manifest semantic_tree_format did not advertise the expected core semantic node types."
                    )
            optional_node_annotations = semantic_tree_format.get("optional_node_annotations")
            if not isinstance(optional_node_annotations, list):
                report["issues"].append(
                    "Full manifest semantic_tree_format.optional_node_annotations was missing or invalid."
                )
            else:
                optional_node_annotation_names = {str(item) for item in optional_node_annotations}
                if not {"css_ref_hint", "layout_hint"}.issubset(optional_node_annotation_names):
                    report["issues"].append(
                        "Full manifest semantic_tree_format did not advertise the expected optional semantic tree annotations."
                    )

        if default_manifest["stats"]["total_ref_count"] != expected_stats["total_ref_count"]:
            report["issues"].append("Default manifest total_ref_count did not match the expected entry count.")
        if default_manifest["stats"]["dsl_entry_count"] != expected_stats["dsl_entry_count"]:
            report["issues"].append("Default manifest dsl_entry_count did not match the expected ok-entry count.")
        if placeholders_manifest["stats"]["dsl_entry_count"] != expected_stats["total_ref_count"]:
            report["issues"].append("Placeholder manifest did not expand DSL coverage to the full ref count.")
        if placeholders_manifest["stats"]["placeholder_dsl_entry_count"] != expected_stats["missing_h_entry_count"]:
            report["issues"].append("Placeholder manifest did not report the expected missing-H placeholder count.")

        full_row_map = {row["headword"]: row for row in full_rows}
        for headword, expected_row in sample_rows.items():
            actual_row = full_row_map.get(headword)
            if actual_row is None:
                report["issues"].append(f"Full JSONL export is missing sample headword {headword!r}.")
                continue
            if expected_row["senses"] and expected_row["senses"][0] not in actual_row["article_text"]:
                report["issues"].append(
                    f"Full article for {headword!r} did not contain the expected H-layer phrase preview."
                )

        full_structured_checks, full_structured_issues = _validate_546c_structured_jsonl(
            full_rows,
            full_structured_path,
            sample_headwords=set(sample_rows),
        )
        report["checks"]["full_structured_export"] = full_structured_checks
        report["issues"].extend(full_structured_issues)
        structured_jsonl_count = _coerce_int(full_structured_checks.get("row_count")) or 0
        report["checks"]["full_structured_jsonl_count"] = structured_jsonl_count
        if structured_jsonl_count != expected_article_count:
            report["issues"].append("Full structured JSONL export row count did not match HEAD.NumberOfArticles.")
        if full_manifest["stats"].get("structured_jsonl_entry_count") != structured_jsonl_count:
            report["issues"].append("Full manifest structured_jsonl_entry_count did not match the written structured JSONL rows.")

        full_alias_checks, full_alias_issues = _validate_alias_selection(
            full_rows,
            full_manifest["stats"],
            expected_mode=alias_mode,
        )
        report["checks"]["full_alias_selection"] = full_alias_checks
        report["issues"].extend(full_alias_issues)

        default_row_map = {row["headword"]: row for row in default_rows}
        for headword, expected_row in sample_rows.items():
            actual_row = default_row_map.get(headword)
            if actual_row is None:
                report["issues"].append(f"Default JSONL export is missing sample headword {headword!r}.")
                continue
            if expected_row["senses"] and actual_row["senses"][:1] != expected_row["senses"][:1]:
                report["issues"].append(f"Sample headword {headword!r} did not preserve its first sense preview.")

        default_alias_checks, default_alias_issues = _validate_alias_selection(
            default_rows,
            default_manifest["stats"],
            expected_mode=alias_mode,
        )
        report["checks"]["default_alias_selection"] = default_alias_checks
        report["issues"].extend(default_alias_issues)

        article_codec_summary_path = article_codec_dir / "546C_article_codec_summary.json"
        fidelity_samples_path = article_codec_dir / "546C_fidelity_samples.json"
        report["checks"]["article_codec_outputs"] = {
            "summary_exists": article_codec_summary_path.exists(),
            "fidelity_samples_exists": fidelity_samples_path.exists(),
        }
        if not article_codec_summary_path.exists():
            report["issues"].append("analyze-546c-article-codec did not write 546C_article_codec_summary.json.")
        if not fidelity_samples_path.exists():
            report["issues"].append("analyze-546c-article-codec did not write 546C_fidelity_samples.json.")
        if article_codec_summary_path.exists() and fidelity_samples_path.exists():
            article_codec_summary = _read_json(article_codec_summary_path)
            fidelity_samples = _read_json(fidelity_samples_path)
            fidelity_checks, fidelity_issues = _validate_546c_fidelity_samples(article_codec_summary, fidelity_samples)
            report["checks"]["fidelity_samples"] = fidelity_checks
            report["issues"].extend(fidelity_issues)

        full_dsl_escape_issues = _check_dsl_escaping(full_dir / "546C_artd.dsl")
        legacy_dsl_escape_issues = _check_dsl_escaping(default_dir / "546C_abh.dsl")
        report["checks"]["full_dsl_escape_issues"] = full_dsl_escape_issues
        report["checks"]["legacy_dsl_escape_issues"] = legacy_dsl_escape_issues
        if full_dsl_escape_issues:
            report["issues"].append("Full DSL export still contains unescaped Lingvo-style tag text.")
        if legacy_dsl_escape_issues:
            report["issues"].append("Default DSL export still contains unescaped Lingvo-style tag text.")

        if external_smoke_test:
            pyglossary_path = shutil.which("pyglossary")
            if pyglossary_path is None:
                report["checks"]["external_smoke_test"] = {
                    "status": "failed",
                    "issues": ["Requested external smoke test, but `pyglossary` was not found on PATH."],
                }
                report["issues"].append("External smoke test was requested but `pyglossary` is unavailable.")
            else:
                smoke_result = _run_stardict_smoke_test_single(
                    pyglossary_path,
                    full_dir,
                    stem="546C_artd",
                    sample_expectations={
                        headword: str(row["senses"][0])
                        for headword, row in sample_rows.items()
                        if row["senses"]
                    },
                    alias_mode=alias_mode,
                )
                report["checks"]["external_smoke_test"] = smoke_result
                report["issues"].extend(smoke_result["issues"])
        else:
            report["checks"]["external_smoke_test"] = {
                "status": "skipped",
                "issues": [],
            }

        report["checks"]["full_jsonl_count"] = len(full_rows)
        report["checks"]["default_jsonl_count"] = len(default_rows)
        report["checks"]["placeholder_jsonl_count"] = len(placeholders_rows)
        if len(full_rows) != expected_article_count:
            report["issues"].append("Full JSONL export row count did not match HEAD.NumberOfArticles.")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    if report["issues"]:
        report["status"] = "failed"

    report_path = output_dir / "546C_validation_report.json"
    write_json_document(report_path, report)
    print_written_paths([report_path])
    if report["issues"]:
        raise SLD2Error(
            f"546C validation found {len(report['issues'])} issue(s). See {report_path}."
        )
    return 0
