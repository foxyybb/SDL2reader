from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable

from .container import (
    decoded_section_payload,
    extract_dictionary_id,
    extract_directory_record_count,
    extract_loose_utf16_ascii_runs,
    extract_utf16_ascii_runs,
    load_dictionary,
    parse_container_header,
    parse_dictionary_header,
    parse_inh_fields,
    records_for_tag,
)
from .packed import collect_experimental_direct_tables
from .shared import KNOWN_PROFILES, DirectoryCluster, DirectoryRecord, dedupe_preserving_order, normalize_readable_word


def collect_metadata_strings(blob: bytes, records: Iterable[DirectoryRecord]) -> dict[str, list[str]]:
    by_tag: dict[str, list[str]] = {}
    for tag in ("NAME", "STRL"):
        values: list[str] = []
        for record in records_for_tag(records, tag):
            payload = decoded_section_payload(blob, record)
            values.extend(extract_utf16_ascii_runs(payload))
            values.extend(extract_loose_utf16_ascii_runs(payload))
        by_tag[tag] = dedupe_preserving_order(values)
    return by_tag


def collect_inh_headers(
    blob: bytes,
    records: Iterable[DirectoryRecord],
    dictionary_id: str,
) -> list[dict[str, object]]:
    profile = KNOWN_PROFILES.get(dictionary_id, {})
    label_map = profile.get("inh_labels", {})
    headers: list[dict[str, object]] = []
    for record in sorted((r for r in records if r.tag.endswith("INH")), key=lambda item: (item.tag, item.index)):
        payload = decoded_section_payload(blob, record)
        if len(payload) < 32:
            continue
        fields = parse_inh_fields(payload)
        headers.append(
            {
                "tag": record.tag,
                "label": label_map.get(record.tag, record.tag),
                "entry_count": fields[2],
                "fields": list(fields),
            }
        )
    return headers


def collect_readable_tables(
    blob: bytes,
    records: Iterable[DirectoryRecord],
    dictionary_id: str,
) -> list[dict[str, object]]:
    profile = KNOWN_PROFILES.get(dictionary_id, {})
    label_map = profile.get("table_labels", {})
    tables: list[dict[str, object]] = []

    for record in sorted((r for r in records if r.tag.endswith("TST")), key=lambda item: (item.tag, item.index)):
        payload = decoded_section_payload(blob, record)
        raw_words = extract_utf16_ascii_runs(payload)
        if not raw_words:
            continue
        normalized_words = dedupe_preserving_order(
            normalize_readable_word(word) for word in raw_words if normalize_readable_word(word)
        )
        table = {
            "tag": record.tag,
            "label": label_map.get(record.tag, record.tag),
            "record_index": record.index,
            "raw_word_count": len(raw_words),
            "normalized_word_count": len(normalized_words),
            "sample_words": normalized_words[:25],
            "raw_words": raw_words,
            "normalized_words": normalized_words,
            "warning": (
                "Readable checkpoint table only. For the experimental direct packed export, use export-decoded."
                if dictionary_id == "55AC"
                else "Partial readable table; main payload remains packed."
            ),
        }
        tables.append(table)
    return tables


def section_inventory(records: Iterable[DirectoryRecord]) -> dict[str, int]:
    counter = Counter(record.tag for record in records)
    return dict(sorted(counter.items(), key=lambda item: (item[0])))


def collect_flagged_sections(records: Iterable[DirectoryRecord]) -> list[dict[str, object]]:
    total_counts = Counter(record.tag for record in records)
    flagged_counts = Counter(record.tag for record in records if record.flagged)
    return [
        {
            "tag": tag,
            "flagged_record_count": int(count),
            "total_record_count": int(total_counts[tag]),
        }
        for tag, count in sorted(flagged_counts.items(), key=lambda item: (item[0]))
    ]


def build_inspection_summary(
    path: Path,
    blob: bytes,
    clusters: list[DirectoryCluster],
    records: list[DirectoryRecord],
    dictionary_id: str,
) -> dict[str, object]:
    metadata = collect_metadata_strings(blob, records)
    profile = KNOWN_PROFILES.get(dictionary_id, {})
    friendly_name = profile.get("friendly_name")
    normalized_title = profile.get("normalized_title")
    titles = dedupe_preserving_order(([normalized_title] if normalized_title else []) + metadata.get("STRL", []))
    if not titles:
        titles = dedupe_preserving_order(metadata.get("NAME", []))

    warnings: list[str] = []
    if dictionary_id == "55AC":
        warnings.append(
            "The morphology companion now has an experimental direct DAT/TRE decode path "
            "with exact checkpoint matches, but non-checkpoint rows still need broader validation."
        )
    if dictionary_id == "546C":
        warnings.append(
            "The main dictionary now has both a conservative A/B/H baseline export and a full "
            "ARTD/ARTT article export. The full renderer is end-to-end, but it still flattens "
            "most metadata/control wrappers instead of preserving the original UI structure exactly."
        )
    if not clusters:
        warnings.append("No directory clusters were found in the first 64 KiB.")

    container_header = parse_container_header(blob)
    dictionary_header = parse_dictionary_header(blob, records)
    return {
        "path": str(path),
        "file_name": path.name,
        "file_size": len(blob),
        "magic": blob[:4].decode("ascii", errors="replace"),
        "dictionary_id": dictionary_id,
        "directory_record_count": extract_directory_record_count(blob),
        "container_header": container_header,
        "dictionary_header": dictionary_header,
        "friendly_name": friendly_name,
        "normalized_title": normalized_title,
        "metadata_strings": metadata,
        "titles": titles,
        "directory_clusters": [
            {
                "cluster_index": cluster.cluster_index,
                "start": cluster.start,
                "end": cluster.end,
                "record_count": len(cluster.records),
            }
            for cluster in clusters
        ],
        "section_inventory": section_inventory(records),
        "flagged_sections": collect_flagged_sections(records),
        "inh_headers": collect_inh_headers(blob, records, dictionary_id),
        "readable_tables": collect_readable_tables(blob, records, dictionary_id),
        "experimental_direct_tables": collect_experimental_direct_tables(blob, records, dictionary_id),
        "warnings": warnings,
    }


def inspection_summary(path: Path) -> dict[str, object]:
    return build_inspection_summary(path, *load_dictionary(path))


def format_human_summary(summary: dict[str, object]) -> str:
    lines: list[str] = []
    lines.append(f"File: {summary['file_name']}")
    lines.append(f"Magic: {summary['magic']}")
    dictionary_id = summary.get("dictionary_id") or "(unknown)"
    lines.append(f"Dictionary ID: {dictionary_id}")
    if summary.get("friendly_name"):
        lines.append(f"Known profile: {summary['friendly_name']}")
    if summary.get("normalized_title"):
        lines.append(f"Normalized title: {summary['normalized_title']}")

    container_header = summary.get("container_header", {})
    if container_header:
        lines.append(
            "Container header: "
            f"{container_header.get('resource_count', 0)} resources, "
            f"compressed resources={'yes' if container_header.get('has_compressed_resources') else 'no'}"
        )

    dictionary_header = summary.get("dictionary_header", {})
    if dictionary_header:
        article_tags = [
            dictionary_header.get("articles_data_tag"),
            dictionary_header.get("articles_qa_tag"),
            dictionary_header.get("articles_tree_tag"),
            dictionary_header.get("articles_style_tag"),
        ]
        if all(article_tags):
            lines.append(
                "Dictionary header: "
                f"articles {article_tags[0]}/{article_tags[1]}/{article_tags[2]}/{article_tags[3]}, "
                f"compression method {dictionary_header.get('articles_compression_method')}, "
                f"styles {dictionary_header.get('number_of_styles')} "
                f"(packed={'yes' if dictionary_header.get('has_packed_styles') else 'no'})"
            )

    titles = summary.get("titles", [])
    if titles:
        lines.append("Title and metadata hints:")
        for value in titles[:12]:
            lines.append(f"  - {value}")

    inh_headers = summary.get("inh_headers", [])
    if inh_headers:
        lines.append("INH entry counts:")
        for header in inh_headers:
            label = header["label"]
            entry_count = header["entry_count"]
            lines.append(f"  - {header['tag']} ({label}): {entry_count:,}")

    readable_tables = summary.get("readable_tables", [])
    if readable_tables:
        lines.append("Readable / sample tables:")
        for table in readable_tables:
            sample = ", ".join(table["sample_words"][:8])
            lines.append(
                f"  - {table['tag']} ({table['label']}): "
                f"{table['normalized_word_count']} words; sample: {sample}"
            )

    decoded_tables = summary.get("experimental_direct_tables", [])
    if decoded_tables:
        lines.append("Experimental direct-decode tables:")
        for table in decoded_tables:
            sample = ", ".join(table["checkpoint_words"][:6])
            lines.append(
                f"  - {table['label']} ({table['prefix']}DAT/{table['prefix']}TRE): "
                f"{table['entry_count']:,} entries; "
                f"checkpoint matches {table['checkpoint_exact_match_count']}/"
                f"{table['checkpoint_sample_count']}; sample checkpoints: {sample}"
            )

    clusters = summary.get("directory_clusters", [])
    if clusters:
        lines.append("Directory clusters:")
        for cluster in clusters:
            lines.append(
                f"  - cluster {cluster['cluster_index']}: "
                f"0x{cluster['start']:x}-0x{cluster['end']:x} "
                f"({cluster['record_count']} records)"
            )

    inventory = summary.get("section_inventory", {})
    if inventory:
        lines.append("Section inventory:")
        for tag, count in inventory.items():
            lines.append(f"  - {tag}: {count}")

    flagged_sections = summary.get("flagged_sections", [])
    if flagged_sections:
        lines.append("Container-compressed sections:")
        for section in flagged_sections:
            lines.append(
                f"  - {section['tag']}: "
                f"{section['flagged_record_count']}/{section['total_record_count']} flagged records"
            )

    warnings = summary.get("warnings", [])
    if warnings:
        lines.append("Warnings:")
        for warning in warnings:
            lines.append(f"  - {warning}")
    return "\n".join(lines)
