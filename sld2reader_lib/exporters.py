from __future__ import annotations

import json
from pathlib import Path

from .aliasing import ALIAS_MODE_FORMAT_FAITHFUL, ALIAS_MODE_LEGACY
from .artd import iter_546c_full_export_payloads
from .container import load_dictionary
from .inspection import build_inspection_summary, inspection_summary
from .packed import (
    decode_direct_packed_word,
    experimental_direct_warning,
    iter_546c_export_entries,
    iter_direct_packed_words,
    load_direct_packed_table,
)
from .shared import (
    EXPERIMENTAL_DIRECT_PACKED_TABLES,
    MISSING_H_DSL_PLACEHOLDER,
    AbhExportEntry,
    ArtdExportEntry,
    SLD2Error,
    dedupe_preserving_order,
    escape_dsl_article_text,
    escape_dsl_key,
    print_written_paths,
    sanitize_filename,
    write_json_document,
)


def dsl_article_lines(
    entry: AbhExportEntry,
    *,
    missing_h_placeholder: str | None = None,
) -> list[str]:
    if entry.senses:
        return list(entry.senses)
    if entry.status != "ok" and missing_h_placeholder:
        return [missing_h_placeholder]
    return []


def write_546c_dsl_entry(
    handle,
    entry: AbhExportEntry,
    *,
    missing_h_placeholder: str | None = None,
) -> bool:
    senses = dsl_article_lines(entry, missing_h_placeholder=missing_h_placeholder)
    if not senses:
        return False

    keys = [entry.headword, *entry.aliases]
    unique_keys = dedupe_preserving_order(key for key in keys if key)
    for key in unique_keys:
        handle.write(escape_dsl_key(key))
        handle.write("\n")
    if len(senses) == 1:
        handle.write(f"\t{escape_dsl_article_text(senses[0])}\n\n")
        return True
    for index, sense in enumerate(senses, start=1):
        handle.write(f"\t{index}. {escape_dsl_article_text(sense)}\n")
    handle.write("\n")
    return True


def write_546c_artd_dsl_entry(handle, entry: ArtdExportEntry) -> bool:
    if not entry.article_text:
        return False

    keys = [entry.headword, *entry.aliases]
    unique_keys = dedupe_preserving_order(key for key in keys if key)
    for key in unique_keys:
        handle.write(escape_dsl_key(key))
        handle.write("\n")
    for line in entry.article_text.splitlines() or [entry.article_text]:
        handle.write(f"\t{escape_dsl_article_text(line)}\n")
    handle.write("\n")
    return True


def _alias_mode_warning(alias_mode: str) -> str:
    if alias_mode == ALIAS_MODE_LEGACY:
        return (
            "Legacy alias mode is active: every raw B-layer search term is emitted as an exported alias."
        )
    return (
        "Format-faithful alias mode is active: raw B-layer search terms stay in JSON output, "
        "but only display-safe variants are promoted into exported aliases and DSL keys."
    )


def export_readable(source: Path, output_dir: Path) -> int:
    summary = inspection_summary(source)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "input": source.name,
        "dictionary_id": summary["dictionary_id"],
        "friendly_name": summary["friendly_name"],
        "normalized_title": summary["normalized_title"],
        "warnings": summary["warnings"],
        "tables": [],
    }

    for table in summary["readable_tables"]:
        label = sanitize_filename(str(table["label"]))
        file_name = f"{sanitize_filename(source.stem)}_{label}.txt"
        destination = output_dir / file_name
        destination.write_text("\n".join(table["normalized_words"]) + "\n", encoding="utf-8")
        manifest["tables"].append(
            {
                "tag": table["tag"],
                "label": table["label"],
                "word_count": table["normalized_word_count"],
                "warning": table["warning"],
                "file": file_name,
            }
        )

    manifest_path = output_dir / f"{sanitize_filename(source.stem)}_manifest.json"
    write_json_document(manifest_path, manifest)
    print_written_paths([manifest_path, *(output_dir / table["file"] for table in manifest["tables"])])
    if not manifest["tables"]:
        print("No directly readable UTF-16 tables were found.")
    return 0


def export_55ac_decoded(
    source: Path,
    output_dir: Path,
    summary: dict[str, object],
    blob: bytes,
    records,
) -> int:
    layouts = EXPERIMENTAL_DIRECT_PACKED_TABLES["55AC"]
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "input": source.name,
        "dictionary_id": "55AC",
        "friendly_name": summary["friendly_name"],
        "normalized_title": summary["normalized_title"],
        "status": "experimental-direct-decode",
        "warnings": summary["warnings"],
        "tables": [],
    }

    for layout in layouts:
        table = load_direct_packed_table(
            blob,
            records,
            prefix=layout["prefix"],
            label=layout["label"],
            sample_tag=layout["sample_tag"],
        )
        exact_matches = sum(
            1
            for sample in table.checkpoint_samples
            if decode_direct_packed_word(table, sample.sample_index) == sample.word
        )
        file_name = (
            f"{sanitize_filename(source.stem)}_"
            f"{sanitize_filename(table.label)}.experimental.txt"
        )
        destination = output_dir / file_name
        with destination.open("w", encoding="utf-8") as handle:
            for word in iter_direct_packed_words(table):
                handle.write(word)
                handle.write("\n")

        manifest["tables"].append(
            {
                "prefix": table.prefix,
                "label": table.label,
                "entry_count": table.entry_count,
                "checkpoint_sample_count": len(table.checkpoint_samples),
                "checkpoint_exact_match_count": exact_matches,
                "warning": experimental_direct_warning(exact_matches, len(table.checkpoint_samples)),
                "file": file_name,
            }
        )

    manifest_path = output_dir / f"{sanitize_filename(source.stem)}_decoded_manifest.json"
    write_json_document(manifest_path, manifest)
    print_written_paths([manifest_path, *(output_dir / table["file"] for table in manifest["tables"])])
    return 0


def export_546c_abh(
    source: Path,
    output_dir: Path,
    summary: dict[str, object],
    blob: bytes,
    records,
    *,
    include_missing_h_placeholders: bool = False,
    alias_mode: str = ALIAS_MODE_FORMAT_FAITHFUL,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    state, entries = iter_546c_export_entries(blob, records, alias_mode=alias_mode)

    jsonl_name = f"{sanitize_filename(source.stem)}_abh_entries.jsonl"
    dsl_name = f"{sanitize_filename(source.stem)}_abh.dsl"
    jsonl_path = output_dir / jsonl_name
    dsl_path = output_dir / dsl_name

    total_entry_count = 0
    dsl_entry_count = 0
    missing_h_entry_count = 0
    placeholder_dsl_entry_count = 0
    export_alias_count = 0
    raw_search_term_count = 0
    rejected_search_term_count = 0
    entries_with_export_aliases = 0
    entries_with_raw_search_terms = 0

    with jsonl_path.open("w", encoding="utf-8") as jsonl_handle, dsl_path.open("w", encoding="utf-8") as dsl_handle:
        dsl_handle.write(f"#NAME \"{summary['normalized_title'] or summary['file_name']}\"\n")
        dsl_handle.write("#INDEX_LANGUAGE \"Dutch\"\n")
        dsl_handle.write("#CONTENTS_LANGUAGE \"Dutch\"\n")
        dsl_handle.write("\n")

        for entry in entries:
            total_entry_count += 1
            export_alias_count += len(entry.aliases)
            raw_search_term_count += len(entry.raw_search_terms)
            rejected_search_term_count += len(entry.rejected_search_terms)
            if entry.aliases:
                entries_with_export_aliases += 1
            if entry.raw_search_terms:
                entries_with_raw_search_terms += 1
            json.dump(entry.to_json(), jsonl_handle, ensure_ascii=False)
            jsonl_handle.write("\n")

            if entry.status != "ok":
                missing_h_entry_count += 1
            if write_546c_dsl_entry(
                dsl_handle,
                entry,
                missing_h_placeholder=(
                    MISSING_H_DSL_PLACEHOLDER if include_missing_h_placeholders else None
                ),
            ):
                dsl_entry_count += 1
                if entry.status != "ok":
                    placeholder_dsl_entry_count += 1

    warnings = list(summary["warnings"])
    warnings.extend(
        [
            "This export uses A as canonical headwords, B as the raw lookup/search index, and H as gloss/article text.",
            _alias_mode_warning(alias_mode),
            "The deeper ARTD article codec is still unresolved, so this first-pass export does not yet include the original full article bodies.",
        ]
    )
    if include_missing_h_placeholders:
        warnings.append(
            "DSL output includes placeholder articles for refs that have no decoded H-layer gloss."
        )
    manifest = {
        "input": source.name,
        "dictionary_id": "546C",
        "friendly_name": summary["friendly_name"],
        "normalized_title": summary["normalized_title"],
        "status": "first-pass-abh-export",
        "warnings": warnings,
        "options": {
            "include_missing_h_placeholders": include_missing_h_placeholders,
            "alias_mode": alias_mode,
        },
        "stats": {
            "total_ref_count": total_entry_count,
            "dsl_entry_count": dsl_entry_count,
            "missing_h_entry_count": missing_h_entry_count,
            "placeholder_dsl_entry_count": placeholder_dsl_entry_count,
            "export_alias_count": export_alias_count,
            "raw_search_term_count": raw_search_term_count,
            "rejected_search_term_count": rejected_search_term_count,
            "entries_with_export_aliases": entries_with_export_aliases,
            "entries_with_raw_search_terms": entries_with_raw_search_terms,
            "b_unique_ref_count": state["b_unique_ref_count"],
            "h_unique_ref_count": state["h_unique_ref_count"],
            "overlap_ref_count": state["overlap_ref_count"],
            "missing_h_ref_count": state["missing_h_ref_count"],
        },
        "exports": [
            {
                "format": "jsonl",
                "description": (
                    "Structured grouped entries with canonical headwords, exported aliases, raw B-layer search terms, "
                    "senses, and export status."
                ),
                "file": jsonl_name,
            },
            {
                "format": "dsl",
                "description": (
                    f"DSL-style text export using A/B/H mapping with {alias_mode} alias selection."
                    + (
                        " Includes placeholders for entries missing H-layer gloss text."
                        if include_missing_h_placeholders
                        else ""
                    )
                ),
                "file": dsl_name,
            },
        ],
    }
    manifest_path = output_dir / f"{sanitize_filename(source.stem)}_decoded_manifest.json"
    write_json_document(manifest_path, manifest)
    print_written_paths([manifest_path, jsonl_path, dsl_path])
    return 0


def export_546c_artd(
    source: Path,
    output_dir: Path,
    summary: dict[str, object],
    blob: bytes,
    records,
    *,
    include_missing_h_placeholders: bool = False,
    alias_mode: str = ALIAS_MODE_FORMAT_FAITHFUL,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    state, entry_payloads = iter_546c_full_export_payloads(
        blob,
        records,
        include_article_tree=True,
        alias_mode=alias_mode,
    )

    jsonl_name = f"{sanitize_filename(source.stem)}_artd_entries.jsonl"
    structured_jsonl_name = f"{sanitize_filename(source.stem)}_artd_structured_entries.jsonl"
    dsl_name = f"{sanitize_filename(source.stem)}_artd.dsl"
    jsonl_path = output_dir / jsonl_name
    structured_jsonl_path = output_dir / structured_jsonl_name
    dsl_path = output_dir / dsl_name

    total_article_count = 0
    structured_entry_count = 0
    dsl_entry_count = 0
    empty_article_count = 0
    export_alias_count = 0
    raw_search_term_count = 0
    rejected_search_term_count = 0
    entries_with_export_aliases = 0
    entries_with_raw_search_terms = 0

    with (
        jsonl_path.open("w", encoding="utf-8") as jsonl_handle,
        structured_jsonl_path.open("w", encoding="utf-8") as structured_jsonl_handle,
        dsl_path.open("w", encoding="utf-8") as dsl_handle,
    ):
        dsl_handle.write(f"#NAME \"{summary['normalized_title'] or summary['file_name']}\"\n")
        dsl_handle.write("#INDEX_LANGUAGE \"Dutch\"\n")
        dsl_handle.write("#CONTENTS_LANGUAGE \"Dutch\"\n")
        dsl_handle.write("\n")

        for payload in entry_payloads:
            entry = payload["entry"]
            total_article_count += 1
            export_alias_count += len(entry.aliases)
            raw_search_term_count += len(entry.raw_search_terms)
            rejected_search_term_count += len(entry.rejected_search_terms)
            if entry.aliases:
                entries_with_export_aliases += 1
            if entry.raw_search_terms:
                entries_with_raw_search_terms += 1
            json.dump(entry.to_json(), jsonl_handle, ensure_ascii=False)
            jsonl_handle.write("\n")
            json.dump(
                entry.to_structured_json(
                    article_tree=payload["article_tree"],
                    semantic_node_count=payload.get("semantic_node_count"),
                    unresolved_node_count=payload.get("unresolved_node_count"),
                ),
                structured_jsonl_handle,
                ensure_ascii=False,
            )
            structured_jsonl_handle.write("\n")
            structured_entry_count += 1
            if entry.status != "ok":
                empty_article_count += 1
            if write_546c_artd_dsl_entry(dsl_handle, entry):
                dsl_entry_count += 1

    warnings = list(summary["warnings"])
    warnings.extend(
        [
            "This export renders full 546C article bodies from restored ARTQ anchors and sequential ARTD/ARTT decode.",
            _alias_mode_warning(alias_mode),
            "The companion structured JSONL preserves the semantic article tree for every decoded entry but omits the HTML-like inspection renderer to keep full-corpus output practical.",
        ]
    )
    if include_missing_h_placeholders:
        warnings.append(
            "The --include-missing-h-placeholders option is ignored for the full ARTD export because every A article is decoded directly."
        )

    manifest = {
        "input": source.name,
        "dictionary_id": "546C",
        "friendly_name": summary["friendly_name"],
        "normalized_title": summary["normalized_title"],
        "status": "full-article-artd-export",
        "warnings": warnings,
        "options": {
            "include_missing_h_placeholders": include_missing_h_placeholders,
            "ignored_missing_h_placeholders": include_missing_h_placeholders,
            "alias_mode": alias_mode,
        },
        "stats": {
            "decoded_article_count": total_article_count,
            "structured_jsonl_entry_count": structured_entry_count,
            "dsl_entry_count": dsl_entry_count,
            "empty_article_count": empty_article_count,
            "export_alias_count": export_alias_count,
            "raw_search_term_count": raw_search_term_count,
            "rejected_search_term_count": rejected_search_term_count,
            "entries_with_export_aliases": entries_with_export_aliases,
            "entries_with_raw_search_terms": entries_with_raw_search_terms,
            "artq_anchor_count": state["artq_anchor_count"],
            "verified_artq_anchor_count": state["artq_anchor_count"],
            "effective_artq_restore_hash": state["artq"].get("effective_restore_hash"),
            "artq_restoration_method": state["artq"].get("restoration_method"),
            "used_header_hash_for_artq_restore": state["artq"].get("used_header_hash"),
            "used_unobfuscated_header_hash_for_artq_restore": state["artq"].get(
                "used_unobfuscated_header_hash"
            ),
        },
        "semantic_tree_format": state.get("semantic_tree_format"),
        "exports": [
            {
                "format": "jsonl",
                "description": (
                    "Structured full-article export rendered from sequential ARTD/ARTT decode, with exported aliases "
                    "kept separate from raw B-layer search terms."
                ),
                "file": jsonl_name,
            },
            {
                "format": "jsonl",
                "description": (
                    "Full-corpus semantic article-tree export using the shared 546C stack-based tree builder. "
                    "Omits the HTML-like inspection renderer to keep the artifact size practical."
                ),
                "file": structured_jsonl_name,
            },
            {
                "format": "dsl",
                "description": f"DSL-style full article export rendered from sequential ARTD/ARTT decode with {alias_mode} alias selection.",
                "file": dsl_name,
            },
        ],
    }
    manifest_path = output_dir / f"{sanitize_filename(source.stem)}_decoded_manifest.json"
    write_json_document(manifest_path, manifest)
    print_written_paths([manifest_path, jsonl_path, structured_jsonl_path, dsl_path])
    return 0


def export_decoded(
    source: Path,
    output_dir: Path,
    *,
    include_missing_h_placeholders: bool = False,
    alias_mode: str = ALIAS_MODE_FORMAT_FAITHFUL,
) -> int:
    blob, clusters, records, dictionary_id = load_dictionary(source)
    summary = build_inspection_summary(source, blob, clusters, records, dictionary_id)

    if dictionary_id == "55AC":
        return export_55ac_decoded(source, output_dir, summary, blob, records)
    if dictionary_id == "546C":
        return export_546c_artd(
            source,
            output_dir,
            summary,
            blob,
            records,
            include_missing_h_placeholders=include_missing_h_placeholders,
            alias_mode=alias_mode,
        )

    raise SLD2Error(
        "Experimental decoded export is currently available only for "
        "the 55AC morphology companion and the 546C Dutch dictionary."
    )
