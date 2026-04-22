from __future__ import annotations

import bisect
from collections import Counter
from functools import lru_cache
import html
import json
import math
import re
import struct
from pathlib import Path

from .aliasing import ALIAS_MODE_FORMAT_FAITHFUL, select_export_aliases
from .container import (
    combine_tag_payload,
    decode_u32_printable,
    decoded_section_payload,
    load_dictionary,
    parse_compressed_resource_header,
    parse_dictionary_header,
    records_for_tag,
    section_payload,
)
from .packed import (
    build_546c_abh_state,
    decode_variable_packed_word,
    iter_546c_export_entries,
    load_variable_packed_family,
    parse_lsb_fixed_value,
)
from .shared import (
    ArtdExportEntry,
    SLD2Error,
    clean_h_body,
    dedupe_preserving_order,
    normalize_a_headword,
    print_written_paths,
    sanitize_preview_text as _sanitize_preview_text,
    sanitize_preview_token as _sanitize_preview_token,
    write_json_document,
)

DEFAULT_SAMPLE_HEADWORDS = (
    "aagje",
    "aanbeveling",
    "ambassadeur",
    "meewerken",
    "06-nummer",
    "101'tje",
    "11 juliviering",
)
ARTICLE_UTF16_ASCII_RUN_RE = re.compile(rb"(?:[\t\x20-\x7e\xa0-\xff]\x00){4,}")
ARTICLE_ASCII_RUN_RE = re.compile(rb"[\t\x20-\x7e\xa0-\xff]{4,}")
ARTT_LABEL_MARKERS = (
    "gen verboafbreking:",
    "vorm:",
    "vrouw:",
    "meervoud:",
    "afleiding:",
    "verkleinvorm:",
    "vergrotende trap:",
    "overtreffende trap:",
    "bijvoeglijk naamwoord:",
    "zelfstandig naamwoord:",
)
ARTT_TOKEN_WINDOW_OFFSET = 4260
ARTT_TOKEN_WINDOW_RECORD_COUNT = 32
ARTT_FRAGMENT_TABLE_OFFSET = 4124
ARTT_FRAGMENT_TABLE_RECORD_WIDTH = 4
ARTT_FRAGMENT_TABLE_MAX_TOKEN_LENGTH = 16
ARTT_FOCUSED_WINDOW_OFFSET = 4260
ARTT_DIRECT_TOKEN_TABLE_OFFSET = 6516
ARTT_DIRECT_TOKEN_TABLE_RECORD_COUNT = 255
ARTT_DIRECT_TOKEN_TABLE_RECORD_WIDTH = 4
ARTD_DIRECT255_RESERVED_TOKEN = "⟦255⟧"
ARTD_DIRECT255_PREVIEW_CHAR_LIMIT = 320
ARTD_DIRECT255_PREVIEW_TOKEN_LIMIT = 512
ARTD_DIRECT255_SEGMENT_LIMIT = 8
ARTD_DIRECT255_EXECUTION_TRACE_TOKEN_LIMIT = 128
ARTICLE_STYLE_META_TYPE_NAMES = (
    "eMetaText",
    "eMetaPhonetics",
    "eMetaImage",
    "eMetaSound",
    "eMetaTable",
    "eMetaTableRow",
    "eMetaTableCol",
    "eMetaParagraph",
    "eMetaLabel",
    "eMetaLink",
    "eMetaHide",
    "eMetaHideControl",
    "eMetaTest",
    "eMetaTestInput",
    "eMetaTestToken",
    "eMetaPopupImage",
    "eMetaUrl",
    "eMetaUiElement",
    "eMetaPopupArticle",
    "eMetaNoBrText",
    "eMetaInfoBlock",
    "eMetaBackgroundImage",
    "eMetaFlashCardsLink",
    "eMetaVideo",
    "eMetaScene",
    "eMetaImageArea",
    "eMetaSlideShow",
    "eMetaVideoSource",
    "eMetaMediaContainer",
    "eMetaTestSpear",
    "eMetaTestTarget",
    "eMetaTestControl",
    "eMetaSwitch",
    "eMetaSwitchControl",
    "eMetaSwitchState",
    "eMetaManagedSwitch",
    "eMetaDiv",
    "eMetaMap",
    "eMetaMapElement",
    "eMetaCaption",
    "eMetaTestResult",
    "eMetaTestResultElement",
    "eMetaTextControl",
    "eMetaTaskBlockEntry",
    "eMetaSidenote",
    "eMetaConstructionSet",
    "eMetaDrawingBlock",
    "eMetaArticleEventHandler",
    "eMetaDemoLink",
    "eMeta_UnusedBroken",
    "eMetaTestContainer",
    "eMetaLegendItem",
    "eMetaAtomicObject",
    "eMetaCrossword",
    "eMetaExternArticle",
    "eMetaList",
    "eMetaLi",
    "eMetaInteractiveObject",
    "eMeta_Unused0",
    "eMetaTimeLine",
    "eMetaTimeLineItem",
    "eMetaAbstractResource",
    "eMetaFormula",
    "eMetaCrosswordHint",
    "eMetaFootnoteBrief",
    "eMetaFootnoteTotal",
)
DIRECT255_REFERENCE_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]{4,}")
MTDD_RECORD5_QUOTIENT_OFFSET = 16
MTDD_RECORD14_QUOTIENT_OFFSET = 7
MTDD_RECORD5_RESIDUE_ORDER = tuple(range(9))
MTDD_RECORD14_RESIDUE_ORDER = (8, 0, 1, 2, 3, 4, 5, 6, 7)
MTDD_RECORD14_POSITION_BY_RESIDUE = {
    int(residue): int(position)
    for position, residue in enumerate(MTDD_RECORD14_RESIDUE_ORDER)
}
ARTQ_SHIFT_MASK_A = int("022222222222", 8)
ARTQ_SHIFT_MASK_B = int("011111111111", 8)
ARTQ_SHIFT_MASK_C = int("04444444444", 8)
VISIBLE_ARTICLE_META_TYPES = frozenset({0, 1})
ARTICLE_SENSE_MARKER_GLYPHS = frozenset("➊➋➌➍➎➏➐➑➒➓")
ARTICLE_SENSE_MARKER_RE = re.compile(r"(?<!^)(?<!\n)([➊➋➌➍➎➏➐➑➒➓])")
ARTICLE_SENSE_MARKER_SPACE_RE = re.compile(r"([➊➋➌➍➎➏➐➑➒➓])(?![\s\n])")
ARTICLE_DUPLICATE_SWITCH_LABEL_RE = re.compile(r"▶\s*([^\n▶▼]{1,200}?)\s*▼\s*\1")
ARTICLE_AT_CONTROL_RE = re.compile(r"^@([0-9a-f]+)(?:\x02([^\x03]*)\x03)?$", re.IGNORECASE)
ARTICLE_HASH_CONTROL_RE = re.compile(r"^#([0-9a-f]+)$", re.IGNORECASE)
ARTICLE_FTS_PAYLOAD_RE = re.compile(r"^fts-(\d+)$")
ARTICLE_SWITCH_PAYLOAD_RE = re.compile(r"^switch(\d+)$")
ARTICLE_TABLE_CELL_ROLE_HINTS = {
    0x1: "header-like-cell",
    0x2: "header-like-cell",
    0x3: "sense-like-cell",
    0x4: "body-like-cell",
    0xB: "separator-like-cell",
    0xC: "separator-like-cell",
}
ARTICLE_LINK_VARIANTS = {
    9: "article-ref",
    16: "url",
    18: "popup-article",
}
ARTICLE_CONTAINER_VARIANTS = {
    36: "div",
    58: "list",
    59: "list-item",
}
ARTICLE_SEMANTIC_TREE_FORMAT_VERSION = 1
ARTICLE_SEMANTIC_TREE_RESOLVED_NODE_TYPES = (
    "article",
    "table",
    "row",
    "cell",
    "paragraph",
    "anchor",
    "search-anchor",
    "link",
    "switch-control",
    "switch",
    "switch-state",
    "container",
    "text",
)
ARTICLE_SEMANTIC_TREE_FALLBACK_NODE_TYPES = (
    "unresolved-structure",
    "unmatched-close",
)


def get_546c_semantic_tree_format_metadata() -> dict[str, object]:
    return {
        "version": ARTICLE_SEMANTIC_TREE_FORMAT_VERSION,
        "resolved_node_types": list(ARTICLE_SEMANTIC_TREE_RESOLVED_NODE_TYPES),
        "explicit_fallback_nodes": list(ARTICLE_SEMANTIC_TREE_FALLBACK_NODE_TYPES),
        "optional_node_annotations": ["css_ref_hint", "layout_hint"],
    }


def _restore_artq_shift_bit(raw_shift_bit: int, qa_hash: int) -> int:
    decoded = raw_shift_bit ^ qa_hash
    return (
        ((decoded & ARTQ_SHIFT_MASK_A) >> 1)
        | ((decoded & ARTQ_SHIFT_MASK_B) << 1)
        | (raw_shift_bit & ARTQ_SHIFT_MASK_C)
    ) & 0xFFFFFFFF


def _artq_offsets_are_viable(offsets: list[int], artd_bit_length: int) -> bool:
    if not offsets or offsets[0] != 0:
        return False
    return all(0 <= current <= nxt <= artd_bit_length for current, nxt in zip(offsets, offsets[1:]))


def parse_artq_table(blob: bytes, records) -> tuple[dict[str, object], list[dict[str, int]]]:
    payload = combine_tag_payload(blob, records, "ARTQ", required=True)
    if len(payload) < 20:
        raise SLD2Error("ARTQ payload is shorter than its expected 20-byte header.")

    header_size, record_width, unknown_1, unknown_2, record_count = struct.unpack_from("<5I", payload)
    expected_size = header_size + record_count * record_width
    if expected_size != len(payload):
        raise SLD2Error(
            f"ARTQ size does not match its header "
            f"({expected_size} expected, got {len(payload)})."
        )
    if record_width != 8:
        raise SLD2Error(f"Unsupported ARTQ record width {record_width}; expected 8 bytes.")

    raw_pairs = [
        struct.unpack_from("<II", payload, header_size + record_index * record_width)
        for record_index in range(record_count)
    ]
    a_starts = [a_start for a_start, _ in raw_pairs]
    monotonic_a_starts = all(a_starts[index] <= a_starts[index + 1] for index in range(len(a_starts) - 1))
    if not monotonic_a_starts:
        raise SLD2Error("ARTQ A-index lane is not monotonic.")

    raw_bit_offsets = [bit_offset for _, bit_offset in raw_pairs]
    artd_bit_length = len(combine_tag_payload(blob, records, "ARTD", required=True)) * 8
    dictionary_header = parse_dictionary_header(blob, records)
    header_hash = dictionary_header.get("hash") if dictionary_header else None
    dict_id = dictionary_header.get("dict_id") if dictionary_header else None
    number_of_articles = dictionary_header.get("number_of_articles") if dictionary_header else None
    unobfuscated_header_hash = None
    if (
        isinstance(header_hash, int)
        and isinstance(dict_id, int)
        and isinstance(number_of_articles, int)
    ):
        unobfuscated_header_hash = int(header_hash) ^ int(dict_id) ^ int(number_of_articles)

    restored_with_header_hash: list[int] | None = None
    if isinstance(header_hash, int):
        restored_with_header_hash = [
            _restore_artq_shift_bit(raw_shift_bit, header_hash) for raw_shift_bit in raw_bit_offsets
        ]
    restored_with_unobfuscated_header_hash: list[int] | None = None
    if isinstance(unobfuscated_header_hash, int):
        restored_with_unobfuscated_header_hash = [
            _restore_artq_shift_bit(raw_shift_bit, unobfuscated_header_hash)
            for raw_shift_bit in raw_bit_offsets
        ]

    header_hash_restores_valid_offsets = bool(
        restored_with_header_hash and _artq_offsets_are_viable(restored_with_header_hash, artd_bit_length)
    )
    unobfuscated_header_hash_restores_valid_offsets = bool(
        restored_with_unobfuscated_header_hash
        and _artq_offsets_are_viable(restored_with_unobfuscated_header_hash, artd_bit_length)
    )
    restoration_method = "empirical_first_raw_shift_bit"
    effective_restore_hash = raw_bit_offsets[0]
    if header_hash_restores_valid_offsets and isinstance(header_hash, int):
        restoration_method = "header_hash"
        effective_restore_hash = int(header_hash)
    elif unobfuscated_header_hash_restores_valid_offsets and isinstance(unobfuscated_header_hash, int):
        restoration_method = "unobfuscated_header_hash"
        effective_restore_hash = int(unobfuscated_header_hash)
    restored_bit_offsets = [
        _restore_artq_shift_bit(raw_shift_bit, effective_restore_hash) for raw_shift_bit in raw_bit_offsets
    ]
    if not _artq_offsets_are_viable(restored_bit_offsets, artd_bit_length):
        raise SLD2Error("Restored ARTQ offsets did not produce a monotonic in-range ARTD anchor list.")

    pairs = [
        {
            "a_start": int(a_start),
            "raw_artd_start_bit": int(raw_shift_bit),
            "artd_start_bit": int(restored_bit_offset),
        }
        for (a_start, raw_shift_bit), restored_bit_offset in zip(raw_pairs, restored_bit_offsets)
    ]
    return (
        {
            "header_size": header_size,
            "record_width": record_width,
            "unknown_1": unknown_1,
            "unknown_2": unknown_2,
            "record_count": record_count,
            "a_starts_monotonic": monotonic_a_starts,
            "raw_bit_offsets_monotonic": all(
                raw_bit_offsets[index] <= raw_bit_offsets[index + 1]
                for index in range(len(raw_bit_offsets) - 1)
            ),
            "bit_offsets_monotonic": all(
                restored_bit_offsets[index] <= restored_bit_offsets[index + 1]
                for index in range(len(restored_bit_offsets) - 1)
            ),
            "artd_bit_length": artd_bit_length,
            "header_hash": header_hash,
            "unobfuscated_header_hash": unobfuscated_header_hash,
            "first_raw_shift_bit": raw_bit_offsets[0] if raw_bit_offsets else None,
            "effective_restore_hash": effective_restore_hash,
            "restoration_method": restoration_method,
            "used_header_hash": header_hash_restores_valid_offsets,
            "used_unobfuscated_header_hash": unobfuscated_header_hash_restores_valid_offsets,
            "restored_first_bit_offset": restored_bit_offsets[0] if restored_bit_offsets else None,
            "restored_last_bit_offset": restored_bit_offsets[-1] if restored_bit_offsets else None,
        },
        pairs,
    )


def build_artd_frames(blob: bytes, records) -> tuple[dict[str, object], list[dict[str, int]]]:
    header, pairs = parse_artq_table(blob, records)
    artd_payload = combine_tag_payload(blob, records, "ARTD", required=True)
    a_family = load_variable_packed_family(blob, records, prefix="A", label="Canonical headwords")
    artd_bits = len(artd_payload) * 8

    physical_order = sorted(enumerate(pairs), key=lambda item: int(item[1]["artd_start_bit"]))
    physical_positions: dict[int, tuple[int, int]] = {}
    for rank, (frame_index, pair) in enumerate(physical_order):
        start_bit = int(pair["artd_start_bit"])
        end_bit = int(physical_order[rank + 1][1]["artd_start_bit"]) if rank + 1 < len(physical_order) else artd_bits
        if start_bit > end_bit:
            raise SLD2Error(
                f"ARTQ physical ordering produced a negative ARTD span at frame {frame_index}."
            )
        physical_positions[frame_index] = (rank, end_bit)

    frames: list[dict[str, int]] = []
    for frame_index, pair in enumerate(pairs):
        a_start = int(pair["a_start"])
        raw_artd_start_bit = int(pair["raw_artd_start_bit"])
        artd_start_bit = int(pair["artd_start_bit"])
        a_end = int(pairs[frame_index + 1]["a_start"]) if frame_index + 1 < len(pairs) else a_family.entry_count
        physical_rank, artd_end_bit = physical_positions[frame_index]
        frames.append(
            {
                "frame_index": frame_index,
                "a_start": a_start,
                "a_end": a_end,
                "a_count": a_end - a_start,
                "raw_artd_start_bit": raw_artd_start_bit,
                "artd_start_bit": artd_start_bit,
                "artd_end_bit": artd_end_bit,
                "artd_bit_length": artd_end_bit - artd_start_bit,
                "physical_rank": physical_rank,
            }
        )

    header["artd_bit_length"] = artd_bits
    header["a_entry_count"] = a_family.entry_count
    return header, frames


def find_artd_frame(frames: list[dict[str, int]], a_index: int) -> dict[str, int]:
    starts = [frame["a_start"] for frame in frames]
    position = bisect.bisect_right(starts, a_index) - 1
    if position < 0:
        raise SLD2Error(f"No ARTD frame covers A index {a_index}.")
    frame = frames[position]
    if not (frame["a_start"] <= a_index < frame["a_end"]):
        raise SLD2Error(f"A index {a_index} fell outside the resolved ARTD frame range.")
    return frame


def build_546c_artd_corpus(
    blob: bytes,
    records,
    *,
    sample_limit: int = 24,
) -> tuple[dict[str, int | bool], list[dict[str, int]], list[dict[str, object]]]:
    header, frames = build_artd_frames(blob, records)
    a_family = load_variable_packed_family(blob, records, prefix="A", label="Canonical headwords")

    def decode_a(index: int) -> str:
        return normalize_a_headword(decode_variable_packed_word(a_family, index))

    selected: list[dict[str, object]] = []
    seen_headwords: set[str] = set()
    specific_hits = set()

    for entry in iter_546c_export_entries(blob, records)[1]:
        headword = entry.headword
        if not headword or headword in seen_headwords:
            continue

        should_include = False
        category = ""
        if headword in DEFAULT_SAMPLE_HEADWORDS:
            should_include = True
            category = "specific-headword"
            specific_hits.add(headword)
        elif len(entry.raw_search_terms) >= 2 and len(
            [row for row in selected if row["category"] == "lookup-term-heavy"]
        ) < 5:
            should_include = True
            category = "lookup-term-heavy"
        elif len(entry.senses) >= 5 and len([row for row in selected if row["category"] == "multi-sense"]) < 5:
            should_include = True
            category = "multi-sense"
        elif entry.status != "ok" and len([row for row in selected if row["category"] == "missing-h"]) < 5:
            should_include = True
            category = "missing-h"
        elif any(char in headword for char in "-'0123456789") and len(
            [row for row in selected if row["category"] == "punctuated"]
        ) < 5:
            should_include = True
            category = "punctuated"

        if not should_include:
            continue

        frame = find_artd_frame(frames, entry.a_index)
        frame_headwords = [
            decode_a(index)
            for index in range(frame["a_start"], min(frame["a_end"], frame["a_start"] + 3))
        ]
        selected.append(
            {
                "category": category,
                "headword": headword,
                "ref": entry.ref,
                "a_index": entry.a_index,
                "status": entry.status,
                "aliases": list(entry.aliases[:5]),
                "raw_search_terms": list(entry.raw_search_terms[:5]),
                "rejected_search_terms": list(entry.rejected_search_terms[:5]),
                "senses_preview": list(entry.senses[:3]),
                "frame_index": frame["frame_index"],
                "frame_a_start": frame["a_start"],
                "frame_a_end": frame["a_end"],
                "frame_headword_preview": frame_headwords,
                "artd_start_bit": frame["artd_start_bit"],
                "artd_end_bit": frame["artd_end_bit"],
                "artd_bit_length": frame["artd_bit_length"],
                "physical_rank": frame["physical_rank"],
            }
        )
        seen_headwords.add(headword)
        if len(selected) >= sample_limit and specific_hits.issuperset(DEFAULT_SAMPLE_HEADWORDS):
            break

    header["sample_count"] = len(selected)
    return header, frames, selected


class _ArtCharChainDecoder:
    __slots__ = ("payload", "code_size", "code_count", "code_table_offset", "char_data_offset")

    def __init__(self, payload: bytes) -> None:
        if len(payload) < 16:
            raise SLD2Error("ARTT section is shorter than the expected 16-byte CharChain header.")
        header_size, code_size, code_count, _reserved = struct.unpack_from("<4I", payload)
        code_table_offset = header_size
        char_data_offset = code_table_offset + code_count * 4
        if header_size != 16 or len(payload) < char_data_offset:
            raise SLD2Error(
                "ARTT sequential decode currently expects 16-byte CharChain sections with an in-range code table."
            )
        self.payload = payload
        self.code_size = code_size
        self.code_count = code_count
        self.code_table_offset = code_table_offset
        self.char_data_offset = char_data_offset

    def decode_values(self, artd_payload: bytes, start_bit: int) -> tuple[list[int], int, list[int]]:
        bit_position = start_bit
        decoded_values: list[int] = []
        codes: list[int] = []
        while True:
            code = parse_lsb_fixed_value(artd_payload, bit_position, self.code_size)
            bit_position += self.code_size
            codes.append(code)
            if code >= self.code_count:
                raise SLD2Error(f"ARTT code {code} is out of range for a table with {self.code_count} codes.")
            shift, length = struct.unpack_from("<HH", self.payload, self.code_table_offset + code * 4)
            if length == 0:
                raise SLD2Error("ARTT token length is zero, so sequential CharChain decode cannot advance.")
            start = self.char_data_offset + shift * 2
            end = start + length * 2
            if end > len(self.payload):
                raise SLD2Error("ARTT token data extends beyond the decoded section payload.")
            values = struct.unpack_from("<" + "H" * length, self.payload, start)
            for value in values:
                if value == 0:
                    return decoded_values, bit_position, codes
                decoded_values.append(value)

    def decode_text(self, artd_payload: bytes, start_bit: int) -> tuple[str, int, list[int]]:
        decoded_values, end_bit, codes = self.decode_values(artd_payload, start_bit)
        return "".join(chr(value) for value in decoded_values), end_bit, codes


def _load_546c_style_rows(blob: bytes, records) -> dict[int, dict[str, object]]:
    arts_payload = b"".join(decoded_section_payload(blob, record) for record in records_for_tag(records, "ARTS"))
    parsed = _parse_arts_styles(arts_payload)
    return {
        int(style["index"]): style
        for style in parsed.get("styles", [])
        if isinstance(style.get("index"), int)
    }


def _fixup_artd_block_text(text: str) -> str:
    return text.replace("\\%0A", "\n")


def _classify_546c_meta_bucket(meta_type: object) -> str:
    if not isinstance(meta_type, int):
        return "unknown-meta"
    if meta_type in VISIBLE_ARTICLE_META_TYPES:
        return "visible-text"
    if meta_type in {4, 5, 6}:
        return "table-structure"
    if meta_type == 7:
        return "paragraph-structure"
    if meta_type == 8:
        return "label-structure"
    if meta_type in {9, 16, 18, 50}:
        return "link-structure"
    if meta_type in {10, 11}:
        return "visibility-structure"
    if meta_type in {32, 33, 34, 35}:
        return "switch-structure"
    if meta_type in {36, 58, 59}:
        return "container-structure"
    return "other-meta"


def _classify_546c_control_kind(text: str) -> str:
    if not text:
        return "empty"
    if text == "close":
        return "close"
    if text.startswith("@") and "switch" in text:
        return "switch-control"
    if text.startswith("@") and "fts-" in text:
        return "search-tag"
    if text.startswith("@"):
        return "at-control"
    if text.startswith("#"):
        return "hash-control"
    return "opaque-control"


def _build_546c_article_block(
    *,
    block_index: int,
    style_index: int,
    style_row: dict[str, object],
    meta_type: object,
    start_bit: int,
    end_bit: int,
    code_count: int,
    text: str,
) -> dict[str, object]:
    variant = (
        style_row.get("default_variant", {})
        if isinstance(style_row.get("default_variant"), dict)
        else {}
    )
    prefix = str(variant.get("prefix", ""))
    postfix = str(variant.get("postfix", ""))
    style_visible = bool(variant.get("visible", False))
    style_level = variant.get("level")
    normalized_text = _fixup_artd_block_text(text)
    visible_text = ""
    if meta_type in VISIBLE_ARTICLE_META_TYPES:
        visible_text = _fixup_artd_block_text(f"{prefix}{text}{postfix}")
    meta_bucket = _classify_546c_meta_bucket(meta_type)
    return {
        "block_index": block_index,
        "style_index": style_index,
        "style_tag": style_row.get("tag"),
        "style_meta_type": meta_type,
        "style_meta_type_name": _style_meta_type_name(meta_type),
        "style_meta_bucket": meta_bucket,
        "style_visible": style_visible,
        "style_level": style_level,
        "style_prefix": prefix,
        "style_postfix": postfix,
        "start_bit": start_bit,
        "end_bit": end_bit,
        "code_count": code_count,
        "raw_text": text,
        "normalized_text": normalized_text,
        "visible_text": visible_text,
        "is_visible_block": bool(visible_text),
        "control_kind": "visible-text"
        if meta_bucket == "visible-text"
        else _classify_546c_control_kind(normalized_text),
    }


def _parse_546c_control_token(text: str) -> dict[str, object]:
    if not text:
        return {"token_type": "empty"}
    if text == "close":
        return {"token_type": "close"}

    match = ARTICLE_AT_CONTROL_RE.fullmatch(text)
    if match:
        meta_ref = int(match.group(1), 16)
        payload_text = match.group(2)
        parsed: dict[str, object] = {
            "token_type": "meta-ref",
            "meta_ref": meta_ref,
        }
        if payload_text is not None:
            parsed["payload_text"] = payload_text
            switch_match = ARTICLE_SWITCH_PAYLOAD_RE.fullmatch(payload_text)
            if switch_match:
                parsed["payload_kind"] = "switch"
                parsed["switch_id"] = int(switch_match.group(1), 10)
            else:
                fts_match = ARTICLE_FTS_PAYLOAD_RE.fullmatch(payload_text)
                if fts_match:
                    parsed["payload_kind"] = "search-anchor"
                    parsed["fts_id"] = int(fts_match.group(1), 10)
                elif payload_text.startswith(("http://", "https://")):
                    parsed["payload_kind"] = "url"
                    parsed["href"] = payload_text
                else:
                    parsed["payload_kind"] = "opaque"
        return parsed

    match = ARTICLE_HASH_CONTROL_RE.fullmatch(text)
    if match:
        return {
            "token_type": "css-ref",
            "css_ref": int(match.group(1), 16),
        }

    return {
        "token_type": "opaque",
        "payload_text": text,
    }


def _resolve_546c_semantic_node_spec(
    block: dict[str, object],
    parsed_token: dict[str, object],
) -> dict[str, object]:
    meta_type = block.get("style_meta_type")
    meta_type_name = block.get("style_meta_type_name") or "unknown-meta"
    control_kind = str(block.get("control_kind") or "")
    meta_ref = parsed_token.get("meta_ref")

    if control_kind == "visible-text":
        return {
            "node_type": "text",
            "semantic_status": "known",
        }
    if meta_type == 4:
        return {"node_type": "table", "semantic_status": "known"}
    if meta_type == 5:
        return {"node_type": "row", "semantic_status": "known"}
    if meta_type == 6:
        node_spec: dict[str, object] = {
            "node_type": "cell",
            "semantic_status": "known",
        }
        if isinstance(meta_ref, int) and meta_ref in ARTICLE_TABLE_CELL_ROLE_HINTS:
            node_spec["role_hint"] = ARTICLE_TABLE_CELL_ROLE_HINTS[meta_ref]
            node_spec["role_hint_status"] = "tentative"
        return node_spec
    if meta_type == 7:
        return {"node_type": "paragraph", "semantic_status": "known"}
    if meta_type == 8:
        if parsed_token.get("payload_kind") == "search-anchor" or control_kind == "search-tag":
            return {
                "node_type": "search-anchor",
                "semantic_status": "known",
                "semantic_variant": "fts-marker",
            }
        return {
            "node_type": "anchor",
            "semantic_status": "tentative",
            "semantic_variant": "label-wrapper",
        }
    if meta_type in ARTICLE_LINK_VARIANTS:
        return {
            "node_type": "link",
            "semantic_status": "known",
            "semantic_variant": ARTICLE_LINK_VARIANTS[int(meta_type)],
        }
    if meta_type == 32:
        return {"node_type": "switch", "semantic_status": "known"}
    if meta_type == 33:
        return {
            "node_type": "switch-control",
            "semantic_status": "known",
            "semantic_variant": "control-wrapper",
        }
    if meta_type == 34:
        return {"node_type": "switch-state", "semantic_status": "known"}
    if meta_type == 35:
        return {
            "node_type": "switch-control",
            "semantic_status": "known",
            "semantic_variant": "managed-switch-ref",
        }
    if meta_type in ARTICLE_CONTAINER_VARIANTS:
        return {
            "node_type": "container",
            "semantic_status": "known",
            "semantic_variant": ARTICLE_CONTAINER_VARIANTS[int(meta_type)],
        }
    return {
        "node_type": "unresolved-structure",
        "semantic_status": "unresolved",
        "semantic_variant": str(meta_type_name),
    }


def _build_546c_text_tree_node(block: dict[str, object]) -> dict[str, object]:
    text = str(block.get("visible_text") or block.get("normalized_text") or "")
    return {
        "node_type": "text",
        "semantic_status": "known",
        "block_index": int(block["block_index"]),
        "start_bit": int(block["start_bit"]),
        "end_bit": int(block["end_bit"]),
        "style_index": int(block["style_index"]),
        "style_tag": block.get("style_tag"),
        "style_meta_type": block.get("style_meta_type"),
        "style_meta_type_name": block.get("style_meta_type_name"),
        "style_meta_bucket": block.get("style_meta_bucket"),
        "style_visible": bool(block.get("style_visible")),
        "style_level": block.get("style_level"),
        "control_kind": block.get("control_kind"),
        "raw_text": block.get("raw_text"),
        "normalized_text": block.get("normalized_text"),
        "visible_text": block.get("visible_text"),
        "text": text,
    }


def _build_546c_semantic_tree_node(
    block: dict[str, object],
    *,
    parsed_token: dict[str, object],
    semantic_spec: dict[str, object],
    css_ref_catalog: dict[int, dict[str, object]] | None = None,
) -> dict[str, object]:
    node = {
        "node_type": semantic_spec["node_type"],
        "semantic_status": semantic_spec.get("semantic_status", "known"),
        "open_block_index": int(block["block_index"]),
        "close_block_index": None,
        "start_bit": int(block["start_bit"]),
        "end_bit": int(block["end_bit"]),
        "style_index": int(block["style_index"]),
        "style_tag": block.get("style_tag"),
        "style_meta_type": block.get("style_meta_type"),
        "style_meta_type_name": block.get("style_meta_type_name"),
        "style_meta_bucket": block.get("style_meta_bucket"),
        "style_visible": bool(block.get("style_visible")),
        "style_level": block.get("style_level"),
        "control_kind": block.get("control_kind"),
        "raw_text": block.get("raw_text"),
        "normalized_text": block.get("normalized_text"),
        "visible_text": block.get("visible_text"),
        "close_status": "open",
        "children": [],
    }
    if semantic_spec.get("semantic_variant") is not None:
        node["semantic_variant"] = semantic_spec["semantic_variant"]
    if semantic_spec.get("role_hint") is not None:
        node["role_hint"] = semantic_spec["role_hint"]
    if semantic_spec.get("role_hint_status") is not None:
        node["role_hint_status"] = semantic_spec["role_hint_status"]
    if isinstance(parsed_token.get("meta_ref"), int):
        node["meta_ref"] = int(parsed_token["meta_ref"])
    if isinstance(parsed_token.get("css_ref"), int):
        css_ref = int(parsed_token["css_ref"])
        node["css_ref"] = css_ref
        if css_ref_catalog and css_ref in css_ref_catalog:
            node_hint = css_ref_catalog[css_ref].get("node_hint")
            if isinstance(node_hint, dict):
                node["css_ref_hint"] = dict(node_hint)
    if isinstance(parsed_token.get("switch_id"), int):
        node["switch_id"] = int(parsed_token["switch_id"])
    if isinstance(parsed_token.get("fts_id"), int):
        node["fts_id"] = int(parsed_token["fts_id"])
    if parsed_token.get("payload_text") is not None:
        node["payload_text"] = parsed_token["payload_text"]
    if parsed_token.get("payload_kind") is not None:
        node["payload_kind"] = parsed_token["payload_kind"]
    if parsed_token.get("href") is not None:
        node["href"] = parsed_token["href"]
    return node


def _collect_546c_direct_text_children(node: dict[str, object]) -> str:
    return "".join(
        str(child.get("text") or child.get("visible_text") or child.get("normalized_text") or "")
        for child in node.get("children", [])
        if isinstance(child, dict) and child.get("node_type") == "text"
    )


def _normalize_546c_layout_text(text: object) -> str:
    return str(text).replace("\u200b", "").replace("\xa0", " ").strip()


def _looks_like_546c_marker_wrapper_text(text: object) -> bool:
    normalized = _normalize_546c_layout_text(text)
    if not normalized:
        return False
    if all(char in ARTICLE_SENSE_MARKER_GLYPHS for char in normalized):
        return True
    return all((not char.isalnum()) and not char.isspace() for char in normalized)


def _annotate_546c_css_layout_hints(node: dict[str, object]) -> None:
    children = [child for child in node.get("children", []) if isinstance(child, dict)]
    for child in children:
        _annotate_546c_css_layout_hints(child)

    for index, child in enumerate(children):
        css_ref = child.get("css_ref")
        if not isinstance(css_ref, int) or str(node.get("node_type") or "") != "cell":
            continue
        next_sibling = next((sibling for sibling in children[index + 1 :] if isinstance(sibling, dict)), None)
        if css_ref == 0:
            direct_text = _collect_546c_direct_text_children(child)
            if _looks_like_546c_marker_wrapper_text(direct_text):
                child["layout_hint"] = {
                    "status": "tentative",
                    "role": "marker-lane-wrapper",
                    "summary": "wraps sense-marker glyphs in the narrow marker lane",
                    "spacing_hint": "leading marker lane",
                }
        elif css_ref == 1 and not child.get("children") and next_sibling is not None:
            child["layout_hint"] = {
                "status": "tentative",
                "role": "body-prefix-spacer",
                "summary": "empty spacer-like wrapper before the visible body content",
                "spacing_hint": "leading body indent",
            }

    node_type = str(node.get("node_type") or "")
    if node_type == "cell" and children:
        first_child = children[0]
        first_layout_hint = first_child.get("layout_hint") if isinstance(first_child, dict) else None
        if isinstance(first_layout_hint, dict):
            role = first_layout_hint.get("role")
            if role == "marker-lane-wrapper":
                node["layout_hint"] = {
                    "status": "tentative",
                    "role": "marker-cell",
                    "summary": "cell is dedicated to the sense-marker lane",
                    "source_css_refs": [0],
                }
            elif role == "body-prefix-spacer":
                node["layout_hint"] = {
                    "status": "tentative",
                    "role": "body-cell",
                    "summary": "cell starts with a spacer-like wrapper before visible content",
                    "source_css_refs": [1],
                }
    elif node_type == "row":
        cell_children = [child for child in children if str(child.get("node_type") or "") == "cell"]
        if len(cell_children) >= 2:
            first_layout_hint = cell_children[0].get("layout_hint")
            second_layout_hint = cell_children[1].get("layout_hint")
            if (
                isinstance(first_layout_hint, dict)
                and first_layout_hint.get("role") == "marker-cell"
                and isinstance(second_layout_hint, dict)
                and second_layout_hint.get("role") == "body-cell"
            ):
                node["layout_hint"] = {
                    "status": "tentative",
                    "role": "two-column-sense-row",
                    "summary": "row pairs a marker lane with the main body cell",
                    "source_css_refs": [0, 1],
                }


def _mark_546c_semantic_node_closed(
    node: dict[str, object],
    *,
    end_bit: int,
    close_block_index: int | None = None,
    close_status: str = "closed",
) -> None:
    node["end_bit"] = int(end_bit)
    node["close_block_index"] = close_block_index
    node["close_status"] = close_status


def build_546c_article_semantic_tree(
    blocks: list[dict[str, object]],
    *,
    article_start_bit: int | None = None,
    article_end_bit: int | None = None,
    article_meta: dict[str, object] | None = None,
    css_ref_catalog: dict[int, dict[str, object]] | None = None,
) -> dict[str, object]:
    resolved_start = (
        int(article_start_bit)
        if article_start_bit is not None
        else int(blocks[0]["start_bit"])
        if blocks
        else 0
    )
    resolved_end = (
        int(article_end_bit)
        if article_end_bit is not None
        else int(blocks[-1]["end_bit"])
        if blocks
        else resolved_start
    )
    root = {
        "node_type": "article",
        "semantic_status": "known",
        "start_bit": resolved_start,
        "end_bit": resolved_end,
        "block_count": len(blocks),
        "children": [],
    }
    if article_meta:
        for key in ("a_index", "headword", "visible_text"):
            if key in article_meta:
                root[key] = article_meta[key]

    stack: list[dict[str, object]] = [root]
    for block in blocks:
        parsed_token = _parse_546c_control_token(str(block.get("normalized_text") or ""))
        control_kind = str(block.get("control_kind") or "")
        if control_kind == "visible-text":
            stack[-1]["children"].append(_build_546c_text_tree_node(block))
            continue

        if parsed_token["token_type"] == "close":
            matched = False
            target_meta_type = block.get("style_meta_type")
            for position in range(len(stack) - 1, 0, -1):
                if stack[position].get("style_meta_type") != target_meta_type:
                    continue
                while len(stack) - 1 > position:
                    dangling = stack.pop()
                    _mark_546c_semantic_node_closed(
                        dangling,
                        end_bit=int(block["start_bit"]),
                        close_block_index=int(block["block_index"]),
                        close_status="auto-closed-before-matching-close",
                    )
                node = stack.pop()
                _mark_546c_semantic_node_closed(
                    node,
                    end_bit=int(block["end_bit"]),
                    close_block_index=int(block["block_index"]),
                    close_status="closed",
                )
                matched = True
                break
            if not matched:
                stack[-1]["children"].append(
                    {
                        "node_type": "unmatched-close",
                        "semantic_status": "unresolved",
                        "block_index": int(block["block_index"]),
                        "start_bit": int(block["start_bit"]),
                        "end_bit": int(block["end_bit"]),
                        "style_index": int(block["style_index"]),
                        "style_tag": block.get("style_tag"),
                        "style_meta_type": block.get("style_meta_type"),
                        "style_meta_type_name": block.get("style_meta_type_name"),
                        "style_meta_bucket": block.get("style_meta_bucket"),
                        "style_visible": bool(block.get("style_visible")),
                        "style_level": block.get("style_level"),
                        "control_kind": block.get("control_kind"),
                        "raw_text": block.get("raw_text"),
                        "normalized_text": block.get("normalized_text"),
                        "visible_text": block.get("visible_text"),
                        "payload_text": block.get("normalized_text"),
                    }
                )
            continue

        semantic_spec = _resolve_546c_semantic_node_spec(block, parsed_token)
        node = _build_546c_semantic_tree_node(
            block,
            parsed_token=parsed_token,
            semantic_spec=semantic_spec,
            css_ref_catalog=css_ref_catalog,
        )
        stack[-1]["children"].append(node)
        stack.append(node)

    while len(stack) > 1:
        dangling = stack.pop()
        _mark_546c_semantic_node_closed(dangling, end_bit=resolved_end, close_status="open-at-end")

    _annotate_546c_css_layout_hints(root)
    return root


def _iter_546c_semantic_tree_nodes(node: dict[str, object]):
    yield node
    for child in node.get("children", []):
        if isinstance(child, dict):
            yield from _iter_546c_semantic_tree_nodes(child)


def _summarize_546c_semantic_tree(tree: dict[str, object]) -> dict[str, object]:
    histogram: Counter[str] = Counter()
    for node in _iter_546c_semantic_tree_nodes(tree):
        histogram[str(node.get("node_type") or "unknown")] += 1
    unresolved_count = sum(
        count
        for node_type, count in histogram.items()
        if node_type.startswith("unresolved") or node_type == "unmatched-close"
    )
    return {
        "node_count": sum(histogram.values()),
        "unresolved_node_count": unresolved_count,
        "node_histogram": dict(sorted(histogram.items(), key=lambda item: item[0])),
    }


def _format_546c_html_like_text(text: object) -> str:
    return html.escape(str(text), quote=False).replace("\n", "\\n")


def _append_546c_html_like_hint_attrs(attrs: list[str], node: dict[str, object]) -> None:
    css_ref_hint = node.get("css_ref_hint")
    if isinstance(css_ref_hint, dict):
        for key, attr_name in (("summary", "css-summary"), ("css_profile", "css-profile")):
            value = css_ref_hint.get(key)
            if value in (None, "", []):
                continue
            attrs.append(f' {attr_name}="{html.escape(str(value), quote=True)}"')

    layout_hint = node.get("layout_hint")
    if isinstance(layout_hint, dict):
        for key, attr_name in (
            ("role", "layout-role"),
            ("spacing_hint", "spacing-hint"),
            ("summary", "layout-summary"),
        ):
            value = layout_hint.get(key)
            if value in (None, "", []):
                continue
            attrs.append(f' {attr_name}="{html.escape(str(value), quote=True)}"')
        source_css_refs = layout_hint.get("source_css_refs")
        if isinstance(source_css_refs, list) and source_css_refs:
            attrs.append(
                f' source-css-refs="{html.escape(",".join(str(ref) for ref in source_css_refs), quote=True)}"'
            )
        layout_status = layout_hint.get("status")
        if layout_status not in (None, "", "known"):
            attrs.append(f' layout-status="{html.escape(str(layout_status), quote=True)}"')


def _render_546c_html_like_node_lines(node: dict[str, object], *, indent: int = 0) -> list[str]:
    pad = "  " * indent
    tag_name = str(node.get("node_type") or "unknown")
    attrs: list[str] = []
    for key, attr_name in (
        ("a_index", "a-index"),
        ("headword", "headword"),
        ("semantic_variant", "semantic-variant"),
        ("role_hint", "role-hint"),
        ("style_tag", "style-tag"),
        ("style_index", "style-index"),
        ("style_meta_type_name", "meta-type"),
        ("meta_ref", "meta-ref"),
        ("css_ref", "css-ref"),
        ("switch_id", "switch-id"),
        ("fts_id", "fts-id"),
        ("href", "href"),
        ("payload_text", "payload"),
    ):
        value = node.get(key)
        if value in (None, "", []):
            continue
        attrs.append(f' {attr_name}="{html.escape(str(value), quote=True)}"')
    _append_546c_html_like_hint_attrs(attrs, node)
    close_status = node.get("close_status")
    if close_status not in (None, "", "closed"):
        attrs.append(f' close-status="{html.escape(str(close_status), quote=True)}"')

    children = node.get("children", [])
    if tag_name == "text":
        text_value = node.get("text") or node.get("visible_text") or node.get("normalized_text") or ""
        return [f"{pad}<text{''.join(attrs)}>{_format_546c_html_like_text(text_value)}</text>"]
    if not children:
        return [f"{pad}<{tag_name}{''.join(attrs)} />"]

    lines = [f"{pad}<{tag_name}{''.join(attrs)}>"]
    for child in children:
        if isinstance(child, dict):
            lines.extend(_render_546c_html_like_node_lines(child, indent=indent + 1))
    lines.append(f"{pad}</{tag_name}>")
    return lines


def render_546c_article_html_like_tree(tree: dict[str, object]) -> str:
    return "\n".join(_render_546c_html_like_node_lines(tree))


def _format_546c_css_profile(entry: dict[str, object]) -> str | None:
    parts: list[str] = []
    cssb_word = entry.get("cssb_packed_word")
    if isinstance(cssb_word, dict):
        low_u16 = cssb_word.get("low_u16")
        high_u16 = cssb_word.get("high_u16")
        if isinstance(low_u16, int):
            parts.append(
                f"CSSB={low_u16}x{int(high_u16)}"
                if isinstance(high_u16, int) and high_u16 != 0
                else f"CSSB={low_u16}"
            )
    cssh_word = entry.get("cssh_packed_word")
    if isinstance(cssh_word, dict):
        low_u16 = cssh_word.get("low_u16")
        high_u16 = cssh_word.get("high_u16")
        if isinstance(low_u16, int) and isinstance(high_u16, int):
            parts.append(f"CSSH={low_u16}x{high_u16}")
    cssp_record = entry.get("cssp_record")
    if isinstance(cssp_record, dict):
        raw_u16 = cssp_record.get("u16")
        if isinstance(raw_u16, list) and raw_u16:
            parts.append("CSSP=" + "/".join(str(int(value)) for value in raw_u16))
    if not parts:
        return None
    return " ".join(parts)


def _build_546c_css_layout_probe(entry: dict[str, object]) -> dict[str, object]:
    probe: dict[str, object] = {
        "status": "tentative",
        "kind": "small-layout-helper",
        "notes": [],
    }
    css_profile = _format_546c_css_profile(entry)
    if css_profile is not None:
        probe["css_profile"] = css_profile

    cssb_word = entry.get("cssb_packed_word")
    if isinstance(cssb_word, dict):
        low_u16 = cssb_word.get("low_u16")
        high_u16 = cssb_word.get("high_u16")
        if isinstance(low_u16, int):
            probe["cssb_low_u16"] = int(low_u16)
        if isinstance(high_u16, int):
            probe["cssb_high_u16"] = int(high_u16)

    cssh_word = entry.get("cssh_packed_word")
    if isinstance(cssh_word, dict):
        low_u16 = cssh_word.get("low_u16")
        high_u16 = cssh_word.get("high_u16")
        if isinstance(low_u16, int) and isinstance(high_u16, int):
            probe["cssh_pair_u16"] = [int(low_u16), int(high_u16)]

    cssp_record = entry.get("cssp_record")
    if isinstance(cssp_record, dict):
        raw_u16 = cssp_record.get("u16")
        if isinstance(raw_u16, list) and raw_u16:
            u16_values = [int(value) for value in raw_u16]
            probe["cssp_u16"] = u16_values
            probe["cssp_lead_u16"] = u16_values[0]
            if len(u16_values) > 1:
                probe["cssp_tail_u16"] = u16_values[1:]

    summary_parts: list[str] = []
    cssp_lead_u16 = probe.get("cssp_lead_u16")
    cssp_tail_u16 = probe.get("cssp_tail_u16")
    if isinstance(cssp_lead_u16, int):
        if isinstance(cssp_tail_u16, list) and cssp_tail_u16:
            summary_parts.append(
                "CSSP lead "
                + str(cssp_lead_u16)
                + " with tail "
                + "/".join(str(int(value)) for value in cssp_tail_u16)
            )
        else:
            summary_parts.append(f"CSSP lead {cssp_lead_u16}")
    cssh_pair_u16 = probe.get("cssh_pair_u16")
    if isinstance(cssh_pair_u16, list) and len(cssh_pair_u16) == 2:
        summary_parts.append(f"CSSH {int(cssh_pair_u16[0])}x{int(cssh_pair_u16[1])}")
    cssb_low_u16 = probe.get("cssb_low_u16")
    cssb_high_u16 = probe.get("cssb_high_u16")
    if isinstance(cssb_low_u16, int):
        summary_parts.append(
            f"CSSB {cssb_low_u16}x{int(cssb_high_u16)}"
            if isinstance(cssb_high_u16, int) and cssb_high_u16 != 0
            else f"CSSB {cssb_low_u16}"
        )
    if summary_parts:
        probe["summary"] = "; ".join(summary_parts)
    return probe


def _build_546c_css_ref_node_hint(layout_probe: dict[str, object]) -> dict[str, object]:
    hint = {
        "status": str(layout_probe.get("status") or "tentative"),
        "summary": str(layout_probe.get("summary") or "tentative CSS layout helper"),
    }
    css_profile = layout_probe.get("css_profile")
    if isinstance(css_profile, str) and css_profile:
        hint["css_profile"] = css_profile
    return hint


def _build_546c_css_ref_catalog(
    *,
    blob: bytes,
    records,
    used_refs: set[int],
    include_all_refs: bool = False,
) -> tuple[dict[int, dict[str, object]], dict[str, object]]:
    cssb_summary = _summarize_css_table("CSSB", combine_tag_payload(blob, records, "CSSB", required=True))
    cssh_summary = _summarize_css_table("CSSH", combine_tag_payload(blob, records, "CSSH", required=True))
    cssp_summary = _summarize_css_table("CSSP", combine_tag_payload(blob, records, "CSSP", required=True))
    cssb_words = list(cssb_summary.get("packed_words", []))
    cssh_words = list(cssh_summary.get("packed_words", []))
    cssp_records = list(cssp_summary.get("trailing_six_u16_records", []))
    sorted_refs = sorted(int(ref) for ref in used_refs)
    if include_all_refs:
        max_ref_count = max(len(cssb_words), len(cssh_words), len(cssp_records))
        sorted_refs = sorted(set(sorted_refs) | set(range(max_ref_count)))
    if not sorted_refs:
        return {}, {"status": "unused", "refs": {}}

    catalog_by_ref: dict[int, dict[str, object]] = {}
    for ref in sorted_refs:
        entry: dict[str, object] = {"css_ref": ref}
        if ref < len(cssb_words):
            entry["cssb_packed_word"] = {
                "word_index": int(cssb_words[ref]["word_index"]),
                "low_u16": int(cssb_words[ref]["low_u16"]),
                "high_u16": int(cssb_words[ref]["high_u16"]),
            }
        if ref < len(cssh_words):
            entry["cssh_packed_word"] = {
                "word_index": int(cssh_words[ref]["word_index"]),
                "low_u16": int(cssh_words[ref]["low_u16"]),
                "high_u16": int(cssh_words[ref]["high_u16"]),
            }
        if ref < len(cssp_records):
            entry["cssp_record"] = {
                "record_index": int(cssp_records[ref]["record_index"]),
                "u16": [int(value) for value in cssp_records[ref]["u16"]],
            }
        entry["layout_probe"] = _build_546c_css_layout_probe(entry)
        catalog_by_ref[ref] = entry

    cssp_tails = [
        tuple(int(value) for value in entry["layout_probe"]["cssp_tail_u16"])
        for entry in catalog_by_ref.values()
        if isinstance(entry.get("layout_probe"), dict)
        and isinstance(entry["layout_probe"].get("cssp_tail_u16"), list)
        and entry["layout_probe"]["cssp_tail_u16"]
    ]
    if cssp_tails and len(set(cssp_tails)) == 1:
        shared_cssp_tail = [int(value) for value in cssp_tails[0]]
        shared_tail_text = "/".join(str(value) for value in shared_cssp_tail)
        for entry in catalog_by_ref.values():
            layout_probe = entry.get("layout_probe")
            if not isinstance(layout_probe, dict):
                continue
            layout_probe["shared_cssp_tail_u16"] = shared_cssp_tail
            notes = layout_probe.setdefault("notes", [])
            if isinstance(notes, list):
                notes.append(
                    "Known live CSS refs share CSSP tail "
                    + shared_tail_text
                    + "; only the leading CSSP value varies between the recurring helpers."
                )

    for entry in catalog_by_ref.values():
        layout_probe = entry.get("layout_probe")
        if isinstance(layout_probe, dict):
            entry["node_hint"] = _build_546c_css_ref_node_hint(layout_probe)

    return (
        catalog_by_ref,
        {
            "status": "lightweight-css-ref-catalog",
            "notes": [
                "#n refs are preserved directly on container-like nodes in the semantic tree.",
                "Known live refs currently collapse to a shared CSSP tail with ref-specific lead values, so applied hints stay tentative and spacing-oriented.",
                "Applied node hints currently only label the recurring marker-lane / body-prefix pattern; unknown CSS slots remain explicit as raw numeric rows.",
            ],
            "refs": {str(ref): catalog_by_ref[ref] for ref in sorted(catalog_by_ref)},
        },
    )


def render_546c_article_visible_text(blocks: list[dict[str, object]]) -> str:
    text = "".join(str(block.get("visible_text", "")) for block in blocks if block.get("visible_text"))
    text = text.replace("\u200b", "").replace("\xa0", " ").replace("\u2001", " ")
    text = ARTICLE_DUPLICATE_SWITCH_LABEL_RE.sub(lambda match: f"\n{match.group(1).strip()}:\n", text)
    text = ARTICLE_SENSE_MARKER_RE.sub(r"\n\1", text)
    text = ARTICLE_SENSE_MARKER_SPACE_RE.sub(r"\1 ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_546c_article_decoder_context(blob: bytes, records) -> dict[str, object]:
    dictionary_header = parse_dictionary_header(blob, records)
    artq_header, frames = build_artd_frames(blob, records)
    artd_payload = combine_tag_payload(blob, records, "ARTD", required=True)
    style_rows = _load_546c_style_rows(blob, records)
    trees = {
        record.index: _ArtCharChainDecoder(decoded_section_payload(blob, record))
        for record in records_for_tag(records, "ARTT")
    }
    if 0 not in trees:
        raise SLD2Error("ARTT section 0 is missing, so article decoding cannot start.")

    a_family = load_variable_packed_family(blob, records, prefix="A", label="Canonical headwords")
    article_count = a_family.entry_count
    expected_article_count = dictionary_header.get("number_of_articles") if dictionary_header else None
    if isinstance(expected_article_count, int) and expected_article_count != article_count:
        raise SLD2Error(
            f"546C article count mismatch: HEAD reports {expected_article_count}, but A has {article_count} rows."
        )

    return {
        "dictionary_header": dictionary_header,
        "artq_header": artq_header,
        "frames": frames,
        "artd_payload": artd_payload,
        "style_rows": style_rows,
        "trees": trees,
        "article_count": article_count,
        "artq_anchor_by_a_index": {int(frame["a_start"]): int(frame["artd_start_bit"]) for frame in frames},
    }


def iter_546c_decoded_articles(blob: bytes, records) -> tuple[dict[str, object], object]:
    context = _load_546c_article_decoder_context(blob, records)
    artd_payload = context["artd_payload"]
    style_rows = context["style_rows"]
    trees = context["trees"]
    wordtype_tree = trees[0]
    anchor_by_a_index = context["artq_anchor_by_a_index"]
    article_count = int(context["article_count"])

    def generate():
        current_bit = 0
        for a_index in range(article_count):
            expected_anchor = anchor_by_a_index.get(a_index)
            matched_artq_anchor = expected_anchor is not None
            if matched_artq_anchor and current_bit != expected_anchor:
                raise SLD2Error(
                    f"Sequential article decode drifted at A index {a_index}: "
                    f"expected ARTQ anchor {expected_anchor}, got {current_bit}."
                )

            start_bit = current_bit
            wordtypes, current_bit, wordtype_codes = wordtype_tree.decode_values(artd_payload, current_bit)
            blocks: list[dict[str, object]] = []
            for block_index, style_index in enumerate(wordtypes):
                tree = trees.get(style_index)
                if tree is None:
                    raise SLD2Error(f"ARTT section {style_index} is missing.")
                style_row = style_rows.get(style_index, {})
                variant = (
                    style_row.get("default_variant", {})
                    if isinstance(style_row.get("default_variant"), dict)
                    else {}
                )
                meta_type = variant.get("text_type")
                text, end_bit, codes = tree.decode_text(artd_payload, current_bit)
                blocks.append(
                    _build_546c_article_block(
                        block_index=block_index,
                        style_index=style_index,
                        style_row=style_row,
                        meta_type=meta_type,
                        start_bit=current_bit,
                        end_bit=end_bit,
                        code_count=len(codes),
                        text=text,
                    )
                )
                current_bit = end_bit

            yield {
                "a_index": a_index,
                "start_bit": start_bit,
                "end_bit": current_bit,
                "wordtype_count": len(wordtypes),
                "wordtype_codes": wordtype_codes,
                "wordtypes": wordtypes,
                "matched_artq_anchor": matched_artq_anchor,
                "blocks": blocks,
                "visible_text": render_546c_article_visible_text(blocks),
            }

    return context, generate()


def _summarize_fidelity_sample_corpus(
    *,
    blob: bytes,
    records,
    sample_entries: list[dict[str, object]],
) -> dict[str, object]:
    sample_map = {
        int(entry["a_index"]): entry
        for entry in sample_entries
        if isinstance(entry.get("a_index"), int)
    }
    if not sample_map:
        return {
            "status": "unavailable",
            "notes": ["No curated sample entries were available for fidelity analysis."],
        }

    control_kind_histogram: Counter[str] = Counter()
    meta_bucket_histogram: Counter[str] = Counter()
    meta_type_histogram: Counter[str] = Counter()
    semantic_node_histogram: Counter[str] = Counter()
    control_examples: dict[str, list[str]] = {}
    samples: list[dict[str, object]] = []
    selected_samples: list[tuple[dict[str, object], dict[str, object], list[dict[str, object]]]] = []
    used_css_refs: set[int] = set()
    remaining_indexes = set(sample_map)

    _context, articles = iter_546c_decoded_articles(blob, records)
    for article in articles:
        a_index = int(article["a_index"])
        if a_index not in remaining_indexes:
            continue
        sample_entry = sample_map[a_index]
        blocks = list(article["blocks"])
        for block in blocks:
            control_kind = str(block["control_kind"])
            meta_bucket = str(block["style_meta_bucket"])
            meta_type_name = str(block["style_meta_type_name"])
            control_kind_histogram[control_kind] += 1
            meta_bucket_histogram[meta_bucket] += 1
            meta_type_histogram[meta_type_name] += 1
            if control_kind != "visible-text" and block["normalized_text"]:
                bucket_examples = control_examples.setdefault(control_kind, [])
                if block["normalized_text"] not in bucket_examples and len(bucket_examples) < 6:
                    bucket_examples.append(str(block["normalized_text"]))
            parsed_token = _parse_546c_control_token(str(block["normalized_text"]))
            if isinstance(parsed_token.get("css_ref"), int):
                used_css_refs.add(int(parsed_token["css_ref"]))

        selected_samples.append((sample_entry, article, blocks))
        remaining_indexes.remove(a_index)
        if not remaining_indexes:
            break

    css_ref_catalog, css_ref_catalog_payload = _build_546c_css_ref_catalog(
        blob=blob,
        records=records,
        used_refs=used_css_refs,
    )
    for sample_entry, article, blocks in selected_samples:
        a_index = int(article["a_index"])
        article_tree = build_546c_article_semantic_tree(
            blocks,
            article_start_bit=int(article["start_bit"]),
            article_end_bit=int(article["end_bit"]),
            article_meta={
                "a_index": a_index,
                "headword": sample_entry.get("headword"),
                "visible_text": article["visible_text"],
            },
            css_ref_catalog=css_ref_catalog,
        )
        tree_summary = _summarize_546c_semantic_tree(article_tree)
        for node_type, count in tree_summary["node_histogram"].items():
            semantic_node_histogram[str(node_type)] += int(count)
        samples.append(
            {
                "category": sample_entry.get("category"),
                "headword": sample_entry.get("headword"),
                "a_index": a_index,
                "ref": sample_entry.get("ref"),
                "aliases": sample_entry.get("aliases", []),
                "raw_search_terms": sample_entry.get("raw_search_terms", []),
                "rejected_search_terms": sample_entry.get("rejected_search_terms", []),
                "h_preview_senses": sample_entry.get("senses_preview", []),
                "article_text": article["visible_text"],
                "article_start_bit": int(article["start_bit"]),
                "article_end_bit": int(article["end_bit"]),
                "matched_artq_anchor": bool(article["matched_artq_anchor"]),
                "wordtype_count": int(article["wordtype_count"]),
                "block_count": len(blocks),
                "visible_block_count": sum(1 for block in blocks if block["is_visible_block"]),
                "semantic_node_count": int(tree_summary["node_count"]),
                "unresolved_node_count": int(tree_summary["unresolved_node_count"]),
                "control_kind_histogram": dict(
                    sorted(Counter(str(block["control_kind"]) for block in blocks).items(), key=lambda item: item[0])
                ),
                "meta_bucket_histogram": dict(
                    sorted(
                        Counter(str(block["style_meta_bucket"]) for block in blocks).items(),
                        key=lambda item: item[0],
                    )
                ),
                "semantic_node_histogram": tree_summary["node_histogram"],
                "article_tree": article_tree,
                "inspection_html_like": render_546c_article_html_like_tree(article_tree),
                "blocks": blocks,
            }
        )

    return {
        "status": "curated-fidelity-samples",
        "canonical_outputs": {
            "source_of_truth": "structured article IR / JSON tree",
            "inspection_renderer": "HTML-like inspection tree",
            "derived_outputs": ["plain text", "DSL"],
        },
        "semantic_tree_format": get_546c_semantic_tree_format_metadata(),
        "implemented_slice": [
            "decoded 546C blocks now lift into a stack-based semantic tree instead of only flat block arrays",
            "wrapper/control nodes that still lack a final interpretation remain explicit in the JSON tree",
            "curated samples now include an HTML-like inspection renderer alongside the nested article tree",
            "known CSS refs now map to tentative layout hints on wrapper/cell/row nodes while the raw CSS rows stay explicit",
        ],
        "main_blockers": [
            "deeper semantic interpretation of the remaining wrapper/control variants",
            "layout fidelity beyond tentative CSS helper hints is still provisional",
            "incomplete explanation of the ARTQ restore hash",
        ],
        "working_theories": [
            "ARTS tags and meta text types likely anchor most recurring article semantics.",
            "Control strings such as close/@n/#n/switch*/fts-* likely act as structural markers more than article text.",
            "CSS*/MTDH/MTDD may matter for higher-fidelity rendering, but they are no longer blockers for core article access.",
        ],
        "css_ref_catalog": css_ref_catalog_payload,
        "global_control_kind_histogram": dict(sorted(control_kind_histogram.items(), key=lambda item: item[0])),
        "global_meta_bucket_histogram": dict(sorted(meta_bucket_histogram.items(), key=lambda item: item[0])),
        "global_meta_type_histogram": dict(sorted(meta_type_histogram.items(), key=lambda item: item[0])),
        "global_semantic_node_histogram": dict(sorted(semantic_node_histogram.items(), key=lambda item: item[0])),
        "control_examples": dict(sorted(control_examples.items(), key=lambda item: item[0])),
        "samples": samples,
    }


def iter_546c_full_export_payloads(
    blob: bytes,
    records,
    *,
    include_article_tree: bool = False,
    alias_mode: str = ALIAS_MODE_FORMAT_FAITHFUL,
) -> tuple[dict[str, object], object]:
    abh_state = build_546c_abh_state(blob, records)
    article_context, articles = iter_546c_decoded_articles(blob, records)
    css_ref_catalog, _css_ref_catalog_payload = (
        _build_546c_css_ref_catalog(
            blob=blob,
            records=records,
            used_refs=set(),
            include_all_refs=True,
        )
        if include_article_tree
        else ({}, {})
    )
    a_family = abh_state["a_family"]
    h_family = abh_state["h_family"]
    raw_search_terms_by_ref = abh_state["raw_search_terms_by_ref"]
    term_stats_by_term = abh_state["term_stats_by_term"]
    h_rows_by_ref = abh_state["h_rows_by_ref"]

    @lru_cache(maxsize=None)
    def decode_a(index: int) -> str:
        return normalize_a_headword(decode_variable_packed_word(a_family, index))

    @lru_cache(maxsize=None)
    def decode_h(index: int) -> str:
        return decode_variable_packed_word(h_family, index)

    raw_search_terms_by_a_index: dict[int, list[str]] = {}
    legacy_refs_by_a_index: dict[int, list[int]] = {}
    for ref in sorted(raw_search_terms_by_ref):
        a_index = ref // 2
        raw_search_terms_by_a_index.setdefault(a_index, []).extend(sorted(raw_search_terms_by_ref[ref]))
        legacy_refs_by_a_index.setdefault(a_index, []).append(ref)
    for ref in sorted(h_rows_by_ref):
        a_index = ref // 2
        refs = legacy_refs_by_a_index.setdefault(a_index, [])
        if ref not in refs:
            refs.append(ref)

    h_preview_senses_by_a_index: dict[int, list[str]] = {}
    for ref in sorted(h_rows_by_ref):
        a_index = ref // 2
        headword = decode_a(a_index)
        previews = h_preview_senses_by_a_index.setdefault(a_index, [])
        for h_index in h_rows_by_ref[ref]:
            body = clean_h_body(decode_h(h_index), headword)
            if body and body not in previews:
                previews.append(body)

    def generate():
        for article in articles:
            a_index = int(article["a_index"])
            headword = decode_a(a_index)
            selection = select_export_aliases(
                headword,
                dedupe_preserving_order(raw_search_terms_by_a_index.get(a_index, [])),
                term_stats_by_term,
                alias_mode=alias_mode,
            )
            aliases = list(selection.export_aliases)
            raw_search_terms = list(selection.raw_search_terms)
            rejected_search_terms = list(selection.rejected_search_terms)
            resolved_headword = headword or (
                aliases[0] if aliases else (raw_search_terms[0] if raw_search_terms else f"article-{a_index}")
            )
            if resolved_headword in aliases:
                aliases.remove(resolved_headword)
            if resolved_headword in raw_search_terms:
                raw_search_terms.remove(resolved_headword)
            if resolved_headword in rejected_search_terms:
                rejected_search_terms.remove(resolved_headword)
            entry = ArtdExportEntry(
                a_index=a_index,
                headword=resolved_headword,
                aliases=tuple(aliases),
                raw_search_terms=tuple(raw_search_terms),
                rejected_search_terms=tuple(rejected_search_terms),
                alias_selection_mode=alias_mode,
                legacy_refs=tuple(legacy_refs_by_a_index.get(a_index, [])),
                h_preview_senses=tuple(h_preview_senses_by_a_index.get(a_index, [])),
                article_text=str(article["visible_text"]),
                article_start_bit=int(article["start_bit"]),
                article_end_bit=int(article["end_bit"]),
                wordtype_count=int(article["wordtype_count"]),
                block_count=len(article["blocks"]),
                status="ok" if article["visible_text"] else "empty_article",
            )
            payload: dict[str, object] = {"entry": entry}
            if include_article_tree:
                article_tree = build_546c_article_semantic_tree(
                    article["blocks"],
                    article_start_bit=int(article["start_bit"]),
                    article_end_bit=int(article["end_bit"]),
                    article_meta={
                        "a_index": a_index,
                        "headword": resolved_headword,
                        "visible_text": article["visible_text"],
                    },
                    css_ref_catalog=css_ref_catalog,
                )
                tree_summary = _summarize_546c_semantic_tree(article_tree)
                payload["article_tree"] = article_tree
                payload["semantic_node_count"] = int(tree_summary["node_count"])
                payload["unresolved_node_count"] = int(tree_summary["unresolved_node_count"])
            yield payload

    return (
        {
            "article_count": int(article_context["article_count"]),
            "artq_anchor_count": len(article_context["frames"]),
            "artq": article_context["artq_header"],
            "alias_selection_mode": alias_mode,
            "semantic_tree_format": get_546c_semantic_tree_format_metadata()
            if include_article_tree
            else None,
        },
        generate(),
    )


def iter_546c_full_export_entries(
    blob: bytes,
    records,
    *,
    alias_mode: str = ALIAS_MODE_FORMAT_FAITHFUL,
) -> tuple[dict[str, object], object]:
    state, payloads = iter_546c_full_export_payloads(
        blob,
        records,
        include_article_tree=False,
        alias_mode=alias_mode,
    )

    def generate():
        for payload in payloads:
            yield payload["entry"]

    return state, generate()


def analyze_546c_artd(source: Path, output_dir: Path, *, sample_limit: int = 24) -> int:
    blob, clusters, records, dictionary_id = load_dictionary(source)
    if dictionary_id != "546C":
        raise SLD2Error("ARTD analysis is currently implemented only for 546C.sdc.")

    output_dir.mkdir(parents=True, exist_ok=True)
    header, frames, corpus = build_546c_artd_corpus(blob, records, sample_limit=sample_limit)

    manifest = {
        "input": source.name,
        "dictionary_id": dictionary_id,
        "status": "artd-framing-analysis",
        "artq": header,
        "outputs": [
            {
                "format": "json",
                "description": "High-level ARTD analysis manifest and curated sample corpus.",
                "file": "546C_artd_analysis.json",
            },
            {
                "format": "jsonl",
                "description": "ARTQ/ARTD frame table with A-index ranges and physical bit spans.",
                "file": "546C_artd_frames.jsonl",
            },
            {
                "format": "json",
                "description": "Curated sample corpus tying current A/B/H export rows back to ARTQ/ARTD frames.",
                "file": "546C_artd_corpus.json",
            },
        ],
    }
    manifest_path = output_dir / "546C_artd_analysis.json"
    frames_path = output_dir / "546C_artd_frames.jsonl"
    corpus_path = output_dir / "546C_artd_corpus.json"

    write_json_document(manifest_path, manifest)
    write_json_document(corpus_path, corpus)
    with frames_path.open("w", encoding="utf-8") as handle:
        for frame in frames:
            handle.write(structured_json_line(frame))

    print_written_paths([manifest_path, frames_path, corpus_path])
    return 0


def _classify_article_text_run(text: str) -> str:
    if text.startswith(("http://", "https://")):
        return "url"
    if any(marker in text for marker in ARTT_LABEL_MARKERS):
        return "label"
    if "[" in text:
        return "phonetic"
    if text.count("@") >= 2 or ("A" in text and "Z" in text and len(set(text)) >= 16):
        return "alphabet"
    return "generic"


def _scan_utf16_ascii_runs(payload: bytes) -> list[dict[str, object]]:
    runs: list[dict[str, object]] = []
    for match in ARTICLE_UTF16_ASCII_RUN_RE.finditer(payload):
        text = match.group().decode("utf-16le", errors="ignore")
        runs.append(
            {
                "start": match.start(),
                "end": match.end(),
                "char_length": len(text),
                "text": text,
                "classification": _classify_article_text_run(text),
            }
        )
    return runs


def _scan_loose_utf16_ascii_runs(payload: bytes, *, min_chars: int = 4, noise_budget: int = 6) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    current: list[str] = []
    current_start: int | None = None
    last_good_end: int | None = None
    noise = 0
    index = 0

    while index + 1 < len(payload):
        byte = payload[index]
        next_byte = payload[index + 1]
        if 32 <= byte <= 126 and next_byte == 0:
            if current_start is None:
                current_start = index
            current.append(chr(byte))
            last_good_end = index + 2
            noise = 0
            index += 2
            continue

        if current:
            noise += 1
            if noise <= noise_budget:
                index += 1
                continue
            text = "".join(current).strip()
            if len(text) >= min_chars and current_start is not None and last_good_end is not None:
                results.append(
                    {
                        "start": current_start,
                        "end": last_good_end,
                        "char_length": len(text),
                        "text": text,
                        "classification": _classify_article_text_run(text),
                    }
                )
            current = []
            current_start = None
            last_good_end = None
            noise = 0

        index += 1

    text = "".join(current).strip()
    if len(text) >= min_chars and current_start is not None and last_good_end is not None:
        results.append(
            {
                "start": current_start,
                "end": last_good_end,
                "char_length": len(text),
                "text": text,
                "classification": _classify_article_text_run(text),
            }
        )
    return results


def _scan_ascii_runs(payload: bytes, *, limit: int | None = None) -> list[dict[str, object]]:
    runs: list[dict[str, object]] = []
    for match_index, match in enumerate(ARTICLE_ASCII_RUN_RE.finditer(payload)):
        if limit is not None and match_index >= limit:
            break
        text = match.group().decode("latin-1", errors="ignore")
        runs.append(
            {
                "start": match.start(),
                "end": match.end(),
                "length": len(text),
                "text": text,
            }
        )
    return runs


def _extract_packed_u32_words(payload: bytes, *, limit: int | None = None) -> list[dict[str, int]]:
    word_count = len(payload) // 4
    if limit is not None:
        word_count = min(word_count, limit)
    words = []
    for word_index in range(word_count):
        offset = word_index * 4
        value = struct.unpack_from("<I", payload, offset)[0]
        words.append(
            {
                "word_index": word_index,
                "offset": offset,
                "u32": value,
                "low_u16": value & 0xFFFF,
                "high_u16": value >> 16,
            }
        )
    return words


def _build_article_regions(size: int, boundaries: list[int], *, header_size: int = 16) -> list[dict[str, int]]:
    cuts = [header_size]
    for value in boundaries:
        if header_size < value < size and value not in cuts:
            cuts.append(value)
    cuts.append(size)
    cuts.sort()
    return [
        {
            "start": cuts[index],
            "end": cuts[index + 1],
            "size": cuts[index + 1] - cuts[index],
        }
        for index in range(len(cuts) - 1)
    ]


def _score_candidate_token(text: str) -> int:
    if not text or len(text) > 16:
        return -20
    score = 0
    vowels = set("aeiouyäëïöüɪʏəœɔAEIOUYÄËÏÖÜ")
    for char in text:
        codepoint = ord(char)
        if char == "\x00":
            score -= 4
            continue
        if "A" <= char <= "Z" or "a" <= char <= "z" or "0" <= char <= "9":
            score += 3
            continue
        if char in " -.:/()[]'@&+*;":
            score += 2
            continue
        if 0x00C0 <= codepoint <= 0x02AF:
            score += 2
            continue
        if 0x3000 <= codepoint < 0xE000:
            score -= 6
            continue
        score -= 1
    if any(char in vowels for char in text):
        score += 2
    return score


def _decode_artt_char_pool_token(payload: bytes, *, char_pool_base: int, char_pool_offset: int, length: int) -> str:
    if length <= 0:
        return ""
    absolute_offset = char_pool_base + char_pool_offset * 2
    end = absolute_offset + length * 2
    if absolute_offset < 0 or end > len(payload):
        return ""
    return payload[absolute_offset:end].decode("utf-16le", errors="ignore")


def _decode_artt_shared_pool_token(
    payload: bytes,
    *,
    token_data_start: int,
    char_pool_offset: int,
    length: int,
    offset_bias: int,
) -> tuple[int, str]:
    if length <= 0:
        return token_data_start, ""
    absolute_offset = token_data_start + (char_pool_offset - offset_bias) * 2
    end = absolute_offset + length * 2
    if absolute_offset < 0 or end > len(payload):
        return absolute_offset, ""
    return absolute_offset, payload[absolute_offset:end].decode("utf-16le", errors="ignore")


def _normalize_artt_label_projection_text(text: str) -> str:
    return " ".join(text.replace("\x00", "").split())


def _collect_artt_label_phrase_hits(
    tokens: list[str],
    *,
    label_markers: tuple[str, ...],
    max_label_tokens: int,
    normalize: bool = False,
) -> list[dict[str, object]]:
    label_phrase_hits = []
    for marker in label_markers:
        marker_key = _normalize_artt_label_projection_text(marker) if normalize else marker
        hits_for_marker = []
        for token_count in range(1, max_label_tokens + 1):
            for start_index in range(0, len(tokens) - token_count + 1):
                joined = "".join(tokens[start_index : start_index + token_count])
                candidate = _normalize_artt_label_projection_text(joined) if normalize else joined
                if candidate != marker_key:
                    continue
                hit_summary = {
                    "start_record_index": start_index,
                    "token_count": token_count,
                    "tokens": [
                        _sanitize_preview_token(token)
                        for token in tokens[start_index : start_index + token_count]
                    ],
                }
                if normalize:
                    hit_summary["normalized_text"] = candidate
                hits_for_marker.append(hit_summary)
        if hits_for_marker:
            label_phrase_hits.append(
                {
                    "marker": marker,
                    "hits": hits_for_marker,
                }
            )
    return label_phrase_hits


def _summarize_artt_label_inventory_subrange(
    label_phrase_hits: list[dict[str, object]],
) -> dict[str, object]:
    flattened_hits: list[dict[str, object]] = []
    for marker_entry in label_phrase_hits:
        marker = str(marker_entry.get("marker", ""))
        for hit in marker_entry.get("hits", []):
            start_record_index = int(hit["start_record_index"])
            token_count = int(hit["token_count"])
            flattened_hits.append(
                {
                    "marker": marker,
                    "start_record_index": start_record_index,
                    "end_record_index": start_record_index + token_count - 1,
                    "token_count": token_count,
                    "tokens": list(hit.get("tokens", [])),
                    "normalized_text": str(hit.get("normalized_text") or marker),
                }
            )
    if not flattened_hits:
        return {}
    flattened_hits.sort(
        key=lambda item: (
            int(item["start_record_index"]),
            int(item["end_record_index"]),
            str(item["marker"]),
        )
    )
    return {
        "start_record_index": int(flattened_hits[0]["start_record_index"]),
        "end_record_index": int(max(int(hit["end_record_index"]) for hit in flattened_hits)),
        "record_count": (
            int(max(int(hit["end_record_index"]) for hit in flattened_hits))
            - int(flattened_hits[0]["start_record_index"])
            + 1
        ),
        "marker_count": len(flattened_hits),
        "markers": flattened_hits,
    }


def _summarize_artt_pre_direct_label_mirror(
    *,
    label_runs: list[dict[str, object]],
    token_tables_summary: dict[str, object],
    token_tables_payload: dict[str, object],
) -> dict[str, object]:
    pre_direct_inventory_probe = token_tables_summary.get("pre_direct_inventory_probe", {})
    projection = (
        pre_direct_inventory_probe.get("shared_pool_projection", {})
        if isinstance(pre_direct_inventory_probe, dict)
        else {}
    )
    label_subrange = (
        projection.get("normalized_label_inventory_subrange", {})
        if isinstance(projection, dict)
        else {}
    )
    markers = label_subrange.get("markers", []) if isinstance(label_subrange, dict) else []
    if not markers:
        return {}

    direct_table = next(
        (table for table in token_tables_payload.get("tables", []) if table.get("name") == "direct255"),
        {},
    )
    fragment_table = next(
        (table for table in token_tables_payload.get("tables", []) if table.get("name") == "fragment66"),
        {},
    )
    direct_tokens = {
        str(record.get("token", ""))
        for record in direct_table.get("records", [])
        if isinstance(record, dict)
    }
    direct_token_offsets: dict[str, set[int]] = {}
    for record in direct_table.get("records", []):
        if not isinstance(record, dict):
            continue
        token = str(record.get("token", ""))
        offset = int(record.get("absolute_offset", -1))
        direct_token_offsets.setdefault(token, set()).add(offset)
    fragment_tokens = {
        str(record.get("token", ""))
        for record in fragment_table.get("records", [])
        if isinstance(record, dict)
    }

    marker_mirrors = []
    for marker in markers:
        normalized_text = _normalize_artt_label_projection_text(str(marker.get("normalized_text") or ""))
        later_label_run = next(
            (
                run
                for run in label_runs
                if _normalize_artt_label_projection_text(str(run.get("text") or "")) == normalized_text
            ),
            None,
        )
        tokens = [str(token) for token in marker.get("tokens", [])]
        marker_mirrors.append(
            {
                "marker": normalized_text,
                "pre_direct_start_record_index": int(marker["start_record_index"]),
                "pre_direct_end_record_index": int(marker["end_record_index"]),
                "token_count": int(marker["token_count"]),
                "tokens": tokens,
                "later_artt_label_start": (
                    int(later_label_run["start"]) if isinstance(later_label_run, dict) else None
                ),
                "later_artt_label_end": (
                    int(later_label_run["end"]) if isinstance(later_label_run, dict) else None
                ),
                "later_artt_label_text": (
                    str(later_label_run["text"]) if isinstance(later_label_run, dict) else None
                ),
                "exact_token_overlap_with_direct255_count": sum(token in direct_tokens for token in tokens),
                "exact_token_overlap_with_fragment66_count": sum(
                    token in fragment_tokens for token in tokens
                ),
            }
        )

    later_label_order = [
        _normalize_artt_label_projection_text(str(run.get("text") or ""))
        for run in label_runs
        if _normalize_artt_label_projection_text(str(run.get("text") or "")) in ARTT_LABEL_MARKERS
    ]
    marker_order = [str(item["marker"]) for item in marker_mirrors]
    return {
        "marker_count": len(marker_mirrors),
        "pre_direct_start_record_index": int(label_subrange["start_record_index"]),
        "pre_direct_end_record_index": int(label_subrange["end_record_index"]),
        "later_artt_label_count": len(later_label_order),
        "all_markers_found_in_later_artt_labels": all(
            item["later_artt_label_start"] is not None for item in marker_mirrors
        ),
        "later_artt_label_order_matches": later_label_order == marker_order,
        "exact_token_overlap_with_direct255_count": sum(
            int(item["exact_token_overlap_with_direct255_count"]) for item in marker_mirrors
        ),
        "exact_token_overlap_with_fragment66_count": sum(
            int(item["exact_token_overlap_with_fragment66_count"]) for item in marker_mirrors
        ),
        "marker_mirrors": marker_mirrors,
    }


def _summarize_artt_pre_direct_ngram_inventory(
    *,
    token_tables_payload: dict[str, object],
) -> dict[str, object]:
    pre_direct_inventory_probe = token_tables_payload.get("pre_direct_inventory_probe", {})
    projection = (
        pre_direct_inventory_probe.get("shared_pool_projection", {})
        if isinstance(pre_direct_inventory_probe, dict)
        else {}
    )
    records = projection.get("records", []) if isinstance(projection, dict) else []
    if not records:
        return {}

    direct_table = next(
        (table for table in token_tables_payload.get("tables", []) if table.get("name") == "direct255"),
        {},
    )
    fragment_table = next(
        (table for table in token_tables_payload.get("tables", []) if table.get("name") == "fragment66"),
        {},
    )
    direct_tokens = {
        str(record.get("token", ""))
        for record in direct_table.get("records", [])
        if isinstance(record, dict)
    }
    direct_token_offsets: dict[str, set[int]] = {}
    for record in direct_table.get("records", []):
        if not isinstance(record, dict):
            continue
        token = str(record.get("token", ""))
        absolute_offset = int(record.get("absolute_offset", -1))
        direct_token_offsets.setdefault(token, set()).add(absolute_offset)
    fragment_tokens = {
        str(record.get("token", ""))
        for record in fragment_table.get("records", [])
        if isinstance(record, dict)
    }

    band_summaries = []
    record_index = 0
    while record_index < len(records):
        start_index = record_index
        token_length = int(records[start_index]["length"])
        while record_index + 1 < len(records) and int(records[record_index + 1]["length"]) == token_length:
            record_index += 1
        end_index = record_index
        band_records = records[start_index : end_index + 1]
        char_pool_offsets = [int(record["char_pool_offset"]) for record in band_records]
        steps = [
            char_pool_offsets[index + 1] - char_pool_offsets[index]
            for index in range(len(char_pool_offsets) - 1)
        ]
        step_histogram = Counter(int(step) for step in steps)
        band_tokens = [str(record["token"]) for record in band_records]
        band_token_offsets = [
            (str(record["token"]), int(record["absolute_offset"])) for record in band_records
        ]
        unique_tokens = set(band_tokens)
        band_number = len(band_summaries) + 1
        band_summaries.append(
            {
                "band_number": band_number,
                "token_length": token_length,
                "record_start_index": start_index,
                "record_end_index": end_index,
                "record_count": len(band_records),
                "unique_token_count": len(unique_tokens),
                "char_pool_offset_start": char_pool_offsets[0],
                "char_pool_offset_end": char_pool_offsets[-1],
                "absolute_offset_start": int(band_records[0]["absolute_offset"]),
                "absolute_offset_end": int(band_records[-1]["absolute_offset"]) + token_length * 2,
                "uniform_char_pool_step_matches_length": bool(steps) and all(
                    int(step) == token_length for step in steps
                ),
                "step_histogram": {
                    str(step): int(count)
                    for step, count in sorted(step_histogram.items())
                },
                "exact_token_overlap_with_direct255_count": len(unique_tokens & direct_tokens),
                "same_shared_pool_slice_overlap_with_direct255_count": len(
                    {
                        token
                        for token, absolute_offset in band_token_offsets
                        if absolute_offset in direct_token_offsets.get(token, set())
                    }
                ),
                "exact_token_overlap_with_fragment66_count": len(unique_tokens & fragment_tokens),
                "first_tokens": [_sanitize_preview_token(token) for token in band_tokens[:6]],
                "last_tokens": [_sanitize_preview_token(token) for token in band_tokens[-6:]],
            }
        )
        record_index += 1

    return {
        "band_count": len(band_summaries),
        "all_bands_step_match_token_length": all(
            bool(band["uniform_char_pool_step_matches_length"]) for band in band_summaries
        ),
        "bands": band_summaries,
    }


def _summarize_artt_pre_direct_control_probe(
    *,
    frame_samples: list[dict[str, object]],
    direct255_table: list[dict[str, object]],
    class_table: list[int],
    dispatch_master_bases: list[dict[str, object]],
    late_master_stream_alignment: dict[str, object],
    artt_summary: dict[str, object],
    token_tables_payload: dict[str, object],
) -> dict[str, object]:
    pre_direct_inventory_probe = token_tables_payload.get("pre_direct_inventory_probe", {})
    projection = (
        pre_direct_inventory_probe.get("shared_pool_projection", {})
        if isinstance(pre_direct_inventory_probe, dict)
        else {}
    )
    pre_direct_records = projection.get("records", []) if isinstance(projection, dict) else []
    ngram_inventory = (
        artt_summary.get("pre_direct_ngram_inventory", {})
        if isinstance(artt_summary.get("pre_direct_ngram_inventory"), dict)
        else {}
    )
    bands = list(ngram_inventory.get("bands", [])) if isinstance(ngram_inventory, dict) else []
    label_mirror = (
        artt_summary.get("pre_direct_label_mirror", {})
        if isinstance(artt_summary.get("pre_direct_label_mirror"), dict)
        else {}
    )
    from .artd_preview import _decode_direct255_codes, _is_direct255_hard_boundary

    if not pre_direct_records or not bands or not label_mirror:
        return {}

    label_start = int(label_mirror.get("pre_direct_start_record_index", -1))
    label_end = int(label_mirror.get("pre_direct_end_record_index", -1))
    if label_start < 0 or label_end < label_start:
        return {}

    record_count = len(pre_direct_records)
    inventory_tokens = [str(record.get("token", "")) for record in pre_direct_records]
    char_pool_offsets = [int(record.get("char_pool_offset", -1)) for record in pre_direct_records]
    char_pool_offset_starts = set(char_pool_offsets)

    def band_number_for_index(index: int) -> int | None:
        for band in bands:
            if int(band["record_start_index"]) <= index <= int(band["record_end_index"]):
                return int(band["band_number"])
        return None

    def band_number_for_char_pool_offset(value: int) -> int | None:
        for band in bands:
            if int(band["char_pool_offset_start"]) <= value <= int(band["char_pool_offset_end"]):
                return int(band["band_number"])
        return None

    observed_codes = [int(code) for sample in frame_samples for code in sample.get("best_shift_codes", [])]
    observed_tokens, _, _ = _decode_direct255_codes(observed_codes, direct255_table)
    hard_boundary_codes = [
        int(code)
        for code, token in zip(observed_codes, observed_tokens)
        if _is_direct255_hard_boundary(token)
    ]
    observed_quotients = sorted({int(code) // 9 for code in observed_codes})

    inventory_summary = {
        "record_count": record_count,
        "label_subrange": {
            "start_record_index": label_start,
            "end_record_index": label_end,
            "record_count": label_end - label_start + 1,
        },
        "bands": [
            {
                "band_number": int(band["band_number"]),
                "token_length": int(band["token_length"]),
                "record_start_index": int(band["record_start_index"]),
                "record_end_index": int(band["record_end_index"]),
                "record_count": int(band["record_count"]),
                "char_pool_offset_start": int(band["char_pool_offset_start"]),
                "char_pool_offset_end": int(band["char_pool_offset_end"]),
            }
            for band in bands
        ],
    }

    def summarize_candidate_indexes(name: str, formula: str, indexes: list[int]) -> dict[str, object]:
        unique_indexes = sorted({int(index) for index in indexes if 0 <= int(index) < record_count})
        reachable_bands = Counter(
            band_number
            for index in unique_indexes
            if (band_number := band_number_for_index(int(index))) is not None
        )
        reachable_label_indexes = [
            int(index)
            for index in unique_indexes
            if label_start <= int(index) <= label_end
        ]
        return {
            "name": name,
            "formula": formula,
            "reachable_index_min": min(unique_indexes) if unique_indexes else None,
            "reachable_index_max": max(unique_indexes) if unique_indexes else None,
            "reachable_index_count": len(unique_indexes),
            "reachable_bands": [
                {
                    "band_number": int(band_number),
                    "reachable_index_count": int(count),
                }
                for band_number, count in sorted(reachable_bands.items())
            ],
            "covers_all_7_bands": len(reachable_bands) == len(bands),
            "reachable_label_index_count": len(reachable_label_indexes),
            "reachable_label_ratio_over_formula_domain": (
                round(len(reachable_label_indexes) / len(unique_indexes), 4)
                if unique_indexes
                else 0.0
            ),
            "reachable_label_indexes": reachable_label_indexes,
            "reachable_label_tokens_head": [
                inventory_tokens[index] for index in reachable_label_indexes[:12]
            ],
        }

    def summarize_candidate_index_samples(indexes: list[int]) -> dict[str, object]:
        mapped_indexes = [int(index) for index in indexes if 0 <= int(index) < record_count]
        band_hits = Counter(
            band_number
            for index in mapped_indexes
            if (band_number := band_number_for_index(int(index))) is not None
        )
        label_hits = [int(index) for index in mapped_indexes if label_start <= int(index) <= label_end]
        top_label_indexes = Counter(label_hits)
        return {
            "mapped_token_count": len(mapped_indexes),
            "band_hit_counts": {str(band): int(count) for band, count in sorted(band_hits.items())},
            "label_hit_count": len(label_hits),
            "label_hit_ratio": round(len(label_hits) / len(mapped_indexes), 4) if mapped_indexes else 0.0,
            "top_label_indexes": [
                {
                    "index": int(index),
                    "token": inventory_tokens[int(index)],
                    "count": int(count),
                }
                for index, count in top_label_indexes.most_common(12)
            ],
        }

    all_raw_codes = list(range(min(len(class_table), 256)))
    candidate_index_families = [
        {
            "name": "class-table-byte",
            "formula": "inventory_index = class_table[raw_code]",
            "full_indexes": [int(class_table[code]) for code in all_raw_codes],
            "observed_indexes": [int(class_table[code]) for code in observed_codes if 0 <= int(code) < len(class_table)],
            "boundary_indexes": [int(class_table[code]) for code in hard_boundary_codes if 0 <= int(code) < len(class_table)],
        },
        {
            "name": "record5-linear-slot",
            "formula": "inventory_index = 9*(quotient + 16) + residue = raw_code + 144",
            "full_indexes": [int(code) + 9 * MTDD_RECORD5_QUOTIENT_OFFSET for code in all_raw_codes],
            "observed_indexes": [int(code) + 9 * MTDD_RECORD5_QUOTIENT_OFFSET for code in observed_codes],
            "boundary_indexes": [int(code) + 9 * MTDD_RECORD5_QUOTIENT_OFFSET for code in hard_boundary_codes],
        },
        {
            "name": "record14-linear-slot",
            "formula": "inventory_index = 9*(quotient + 7) + position_by_residue[residue]",
            "full_indexes": [
                9 * ((int(code) // 9) + MTDD_RECORD14_QUOTIENT_OFFSET)
                + int(MTDD_RECORD14_POSITION_BY_RESIDUE.get(int(code) % 9, 0))
                for code in all_raw_codes
            ],
            "observed_indexes": [
                9 * ((int(code) // 9) + MTDD_RECORD14_QUOTIENT_OFFSET)
                + int(MTDD_RECORD14_POSITION_BY_RESIDUE.get(int(code) % 9, 0))
                for code in observed_codes
            ],
            "boundary_indexes": [
                9 * ((int(code) // 9) + MTDD_RECORD14_QUOTIENT_OFFSET)
                + int(MTDD_RECORD14_POSITION_BY_RESIDUE.get(int(code) % 9, 0))
                for code in hard_boundary_codes
            ],
        },
    ]

    candidate_record_index_families = [
        summarize_candidate_indexes(entry["name"], entry["formula"], entry["full_indexes"])
        for entry in candidate_index_families
    ]
    candidate_record_index_samples = [
        {
            "name": entry["name"],
            "formula": entry["formula"],
            "observed": summarize_candidate_index_samples(entry["observed_indexes"]),
            "hard_boundaries": summarize_candidate_index_samples(entry["boundary_indexes"]),
        }
        for entry in candidate_index_families
    ]

    def summarize_char_pool_family(name: str, formula: str, values: list[int]) -> dict[str, object]:
        unique_values = sorted({int(value) for value in values})
        band_range_hits = Counter(
            band_number
            for value in unique_values
            if (band_number := band_number_for_char_pool_offset(int(value))) is not None
        )
        exact_token_starts = [int(value) for value in unique_values if int(value) in char_pool_offset_starts]
        exact_starts_by_band = Counter(
            band_number
            for value in exact_token_starts
            if (band_number := band_number_for_char_pool_offset(int(value))) is not None
        )
        return {
            "name": name,
            "formula": formula,
            "unique_value_min": min(unique_values) if unique_values else None,
            "unique_value_max": max(unique_values) if unique_values else None,
            "unique_value_count": len(unique_values),
            "band_range_hits": {str(band): int(count) for band, count in sorted(band_range_hits.items())},
            "exact_token_start_count": len(exact_token_starts),
            "exact_token_start_ratio": (
                round(len(exact_token_starts) / len(unique_values), 4) if unique_values else 0.0
            ),
            "exact_token_start_values_head": exact_token_starts[:15],
            "exact_token_starts_by_band": {
                str(band): int(count) for band, count in sorted(exact_starts_by_band.items())
            },
        }

    record5_master_base = next(
        (
            int(entry["master_stream_row_offset"])
            for entry in dispatch_master_bases
            if int(entry.get("record_index", -1)) == 5
        ),
        None,
    )
    record14_master_base = next(
        (
            int(entry["master_stream_row_offset"])
            for entry in dispatch_master_bases
            if int(entry.get("record_index", -1)) == 14
        ),
        None,
    )
    candidate_char_pool_offset_families = []
    if record5_master_base is not None:
        candidate_char_pool_offset_families.append(
            summarize_char_pool_family(
                "record5-master-row",
                f"char_pool_offset = quotient + {record5_master_base}",
                [int(quotient) + int(record5_master_base) for quotient in observed_quotients],
            )
        )
    if record14_master_base is not None:
        candidate_char_pool_offset_families.append(
            summarize_char_pool_family(
                "record14-master-row",
                f"char_pool_offset = quotient + {record14_master_base}",
                [int(quotient) + int(record14_master_base) for quotient in observed_quotients],
            )
        )
    if late_master_stream_alignment:
        if late_master_stream_alignment.get("start_row") is not None:
            candidate_char_pool_offset_families.append(
                summarize_char_pool_family(
                    "late-segment0-start-row",
                    f"char_pool_offset = {int(late_master_stream_alignment['start_row'])}",
                    [int(late_master_stream_alignment["start_row"])],
                )
            )
        if late_master_stream_alignment.get("segment0_end_row") is not None:
            candidate_char_pool_offset_families.append(
                summarize_char_pool_family(
                    "late-segment0-end-row",
                    f"char_pool_offset = {int(late_master_stream_alignment['segment0_end_row'])}",
                    [int(late_master_stream_alignment["segment0_end_row"])],
                )
            )

    structural_record5_ratio = next(
        (
            float(item.get("reachable_label_ratio_over_formula_domain", 0.0))
            for item in candidate_record_index_families
            if item.get("name") == "record5-linear-slot"
        ),
        0.0,
    )
    observed_record5_ratio = next(
        (
            float(item.get("observed", {}).get("label_hit_ratio", 0.0))
            for item in candidate_record_index_samples
            if item.get("name") == "record5-linear-slot"
        ),
        0.0,
    )
    observed_record14_ratio = next(
        (
            float(item.get("observed", {}).get("label_hit_ratio", 0.0))
            for item in candidate_record_index_samples
            if item.get("name") == "record14-linear-slot"
        ),
        0.0,
    )
    return {
        "inventory": inventory_summary,
        "observed_best_shift_stream": {
            "frame_count": len(frame_samples),
            "observed_code_count": len(observed_codes),
            "observed_boundary_code_count": len(hard_boundary_codes),
        },
        "dispatch_master_stream_bases": [
            {
                "record_index": int(entry["record_index"]),
                "local_row_formula": str(entry["local_row_formula"]),
                "local_row_offset": int(entry["local_row_offset"]),
                "master_stream_row_formula": str(entry["master_stream_row_formula"]),
                "master_stream_row_offset": int(entry["master_stream_row_offset"]),
                "master_stream_start_mod9": int(entry["master_stream_start_mod9"]),
            }
            for entry in dispatch_master_bases
            if entry.get("record_index") in (5, 14)
        ],
        "late_master_stream_alignment": (
            {
                "start_row": int(late_master_stream_alignment["start_row"]),
                "start_lane_index": int(late_master_stream_alignment["start_lane_index"]),
                "segment0_end_row": int(late_master_stream_alignment["segment0_end_row"]),
                "segment0_end_lane_index": int(late_master_stream_alignment["segment0_end_lane_index"]),
            }
            if late_master_stream_alignment
            and late_master_stream_alignment.get("start_row") is not None
            and late_master_stream_alignment.get("segment0_end_row") is not None
            else {}
        ),
        "candidate_record_index_families": candidate_record_index_families,
        "candidate_record_index_samples": candidate_record_index_samples,
        "candidate_char_pool_offset_families": candidate_char_pool_offset_families,
        "negative_result": {
            "validated_control_path_selects_all_7_bands": False,
            "validated_control_path_selects_full_label_subrange": False,
            "record5_observed_label_hit_ratio": round(observed_record5_ratio, 4),
            "record5_structural_label_coverage_ratio": round(structural_record5_ratio, 4),
            "record14_observed_label_hit_ratio": round(observed_record14_ratio, 4),
            "summary": (
                "No validated MTDD/ARTD control path currently addresses the full 7-band pre-direct "
                "ARTT inventory. The class-table byte mapping never reaches the label subrange, the "
                "record5 linear slot mapping hits the label band only at roughly its structural coverage "
                "rate, the record14 linear slot mapping reaches only a small prefix of the label band, "
                "and the current master-row/late-row char-pool probes do not land consistently on exact "
                "n-gram starts."
            ),
        },
    }


def _classify_artt_token(text: str) -> str:
    if not text:
        return "empty"
    if "\x00" in text:
        return "boundary"
    if any(0x0250 <= ord(char) <= 0x02AF for char in text) or "[" in text or "]" in text:
        return "phonetic"
    if all(char.isalpha() or char in " -.:/()'&+" for char in text):
        return "text"
    return "mixed"


def _extract_artt_fragment_table(payload: bytes, *, token_data_start: int) -> dict[str, object]:
    record_offset = ARTT_FRAGMENT_TABLE_OFFSET
    if record_offset + ARTT_FRAGMENT_TABLE_RECORD_WIDTH > len(payload):
        return {
            "name": "fragment66",
            "record_offset": record_offset,
            "record_width": ARTT_FRAGMENT_TABLE_RECORD_WIDTH,
            "record_count": 0,
            "offset_bias": None,
            "token_data_start": token_data_start,
            "records": [],
            "classification_counts": {},
        }

    first_length, first_offset = struct.unpack_from("<HH", payload, record_offset)
    offset_bias = first_offset
    previous_offset = first_offset - 1
    records: list[dict[str, object]] = []
    record_index = 0
    while record_offset + record_index * ARTT_FRAGMENT_TABLE_RECORD_WIDTH + ARTT_FRAGMENT_TABLE_RECORD_WIDTH <= len(payload):
        current_offset = record_offset + record_index * ARTT_FRAGMENT_TABLE_RECORD_WIDTH
        length, char_pool_offset = struct.unpack_from("<HH", payload, current_offset)
        if (
            length <= 0
            or length > ARTT_FRAGMENT_TABLE_MAX_TOKEN_LENGTH
            or char_pool_offset < previous_offset
        ):
            break
        absolute_offset, text = _decode_artt_shared_pool_token(
            payload,
            token_data_start=token_data_start,
            char_pool_offset=char_pool_offset,
            length=length,
            offset_bias=offset_bias,
        )
        if not text:
            break
        records.append(
            {
                "record_index": record_index,
                "record_offset": current_offset,
                "length": length,
                "char_pool_offset": char_pool_offset,
                "absolute_offset": absolute_offset,
                "token": text,
                "classification": _classify_artt_token(text),
            }
        )
        previous_offset = char_pool_offset
        record_index += 1

    counts = Counter(str(record["classification"]) for record in records)
    focused_window_index = None
    focused_window_records: list[dict[str, object]] = []
    if records and record_offset <= ARTT_FOCUSED_WINDOW_OFFSET < record_offset + len(records) * ARTT_FRAGMENT_TABLE_RECORD_WIDTH:
        focused_window_index = (ARTT_FOCUSED_WINDOW_OFFSET - record_offset) // ARTT_FRAGMENT_TABLE_RECORD_WIDTH
        focused_window_records = records[focused_window_index:]

    return {
        "name": "fragment66",
        "record_offset": record_offset,
        "record_width": ARTT_FRAGMENT_TABLE_RECORD_WIDTH,
        "record_count": len(records),
        "offset_bias": offset_bias,
        "token_data_start": token_data_start,
        "classification_counts": dict(counts),
        "focused_window": {
            "record_offset": ARTT_FOCUSED_WINDOW_OFFSET,
            "record_index": focused_window_index,
            "record_count": len(focused_window_records),
            "records": focused_window_records,
        },
        "records": records,
    }


def _extract_artt_direct_token_table(payload: bytes) -> dict[str, object]:
    record_offset = ARTT_DIRECT_TOKEN_TABLE_OFFSET
    record_count = ARTT_DIRECT_TOKEN_TABLE_RECORD_COUNT
    record_width = ARTT_DIRECT_TOKEN_TABLE_RECORD_WIDTH
    token_data_start = record_offset + record_count * record_width
    records: list[dict[str, object]] = []
    for record_index in range(record_count):
        current_offset = record_offset + record_index * record_width
        length, char_pool_offset = struct.unpack_from("<HH", payload, current_offset)
        absolute_offset, text = _decode_artt_shared_pool_token(
            payload,
            token_data_start=token_data_start,
            char_pool_offset=char_pool_offset,
            length=length,
            offset_bias=1,
        )
        records.append(
            {
                "record_index": record_index,
                "record_offset": current_offset,
                "length": length,
                "char_pool_offset": char_pool_offset,
                "absolute_offset": absolute_offset,
                "token": text,
                "classification": _classify_artt_token(text),
            }
        )

    counts = Counter(str(record["classification"]) for record in records)
    token_data_end = max((int(record["absolute_offset"]) + int(record["length"]) * 2 for record in records), default=token_data_start)
    return {
        "name": "direct255",
        "record_offset": record_offset,
        "record_width": record_width,
        "record_count": record_count,
        "offset_bias": 1,
        "token_data_start": token_data_start,
        "token_data_end": token_data_end,
        "classification_counts": dict(counts),
        "records": records,
    }


def _scan_artt_monotone_hh_runs(
    payload: bytes,
    *,
    region_start: int,
    region_end: int,
    min_records: int = 32,
    max_token_length: int = 32,
) -> list[dict[str, object]]:
    region_start = max(0, region_start)
    region_end = min(len(payload), region_end)
    runs: list[dict[str, object]] = []
    for record_offset in range(region_start, region_end, 4):
        record_count = 0
        previous_offset = -1
        length_histogram: Counter[int] = Counter()
        while record_offset + record_count * 4 + 4 <= region_end:
            length, char_pool_offset = struct.unpack_from("<HH", payload, record_offset + record_count * 4)
            if length <= 0 or length > max_token_length or char_pool_offset < previous_offset:
                break
            previous_offset = char_pool_offset
            length_histogram[int(length)] += 1
            record_count += 1
        if record_count < min_records:
            continue
        runs.append(
            {
                "record_offset": record_offset,
                "record_width": 4,
                "record_count": record_count,
                "record_end": record_offset + record_count * 4,
                "first_char_pool_offset": (
                    struct.unpack_from("<HH", payload, record_offset)[1] if record_count else None
                ),
                "length_histogram": {
                    str(length): int(count)
                    for length, count in sorted(length_histogram.items())
                },
            }
        )
    runs.sort(
        key=lambda run: (
            int(run["record_count"]),
            -int(run["record_offset"]),
        ),
        reverse=True,
    )
    return runs


def _project_artt_monotone_run_shared_pool(
    payload: bytes,
    *,
    record_offset: int,
    record_count: int,
    token_data_start: int,
    offset_bias: int,
    label_markers: tuple[str, ...] = ARTT_LABEL_MARKERS,
    sample_limit_per_length: int = 12,
    max_label_tokens: int = 12,
) -> dict[str, object]:
    records: list[dict[str, object]] = []
    length_samples: dict[int, list[str]] = {}
    classification_counts: Counter[str] = Counter()
    tokens: list[str] = []
    for record_index in range(record_count):
        current_offset = record_offset + record_index * 4
        length, char_pool_offset = struct.unpack_from("<HH", payload, current_offset)
        absolute_offset, text = _decode_artt_shared_pool_token(
            payload,
            token_data_start=token_data_start,
            char_pool_offset=char_pool_offset,
            length=length,
            offset_bias=offset_bias,
        )
        classification = _classify_artt_token(text)
        tokens.append(text)
        classification_counts[classification] += 1
        if len(length_samples.setdefault(int(length), [])) < sample_limit_per_length:
            length_samples[int(length)].append(_sanitize_preview_token(text))
        records.append(
            {
                "record_index": record_index,
                "record_offset": current_offset,
                "length": int(length),
                "char_pool_offset": int(char_pool_offset),
                "absolute_offset": int(absolute_offset),
                "token": text,
                "classification": classification,
            }
        )
    label_phrase_hits = _collect_artt_label_phrase_hits(
        tokens,
        label_markers=label_markers,
        max_label_tokens=max_label_tokens,
    )
    normalized_label_phrase_hits = _collect_artt_label_phrase_hits(
        tokens,
        label_markers=label_markers,
        max_label_tokens=max_label_tokens,
        normalize=True,
    )
    normalized_label_inventory_subrange = _summarize_artt_label_inventory_subrange(
        normalized_label_phrase_hits
    )
    return {
        "token_data_start": token_data_start,
        "offset_bias": offset_bias,
        "classification_counts": dict(classification_counts),
        "length_band_samples": {
            str(length): samples
            for length, samples in sorted(length_samples.items())
        },
        "label_phrase_hits": label_phrase_hits,
        "normalized_label_phrase_hits": normalized_label_phrase_hits,
        "normalized_label_inventory_subrange": normalized_label_inventory_subrange,
        "records": records,
    }


def _summarize_artt_pre_direct_inventory_probe(
    payload: bytes,
    *,
    fragment_table: dict[str, object],
    direct_table: dict[str, object],
) -> dict[str, object]:
    from .artd_preview import _decode_direct255_codes, _is_direct255_hard_boundary

    fragment_offset = int(fragment_table["record_offset"])
    fragment_end = fragment_offset + int(fragment_table["record_count"]) * int(fragment_table["record_width"])
    direct_offset = int(direct_table["record_offset"])
    all_runs = _scan_artt_monotone_hh_runs(
        payload,
        region_start=0,
        region_end=direct_offset,
    )
    pre_fragment_runs = [
        run for run in all_runs if int(run["record_offset"]) < fragment_offset
    ]
    post_fragment_runs = _scan_artt_monotone_hh_runs(
        payload,
        region_start=fragment_end,
        region_end=direct_offset,
    )
    best_pre_fragment_run = min(
        (
            run
            for run in pre_fragment_runs
            if int(run["record_count"]) == max(int(item["record_count"]) for item in pre_fragment_runs)
        ),
        key=lambda run: int(run["record_offset"]),
    ) if pre_fragment_runs else None
    best_fragment_or_post_run = next(
        (
            run
            for run in all_runs
            if int(run["record_offset"]) >= fragment_offset
        ),
        None,
    )
    projection = {}
    fragment66_suffix = {}
    if best_pre_fragment_run is not None:
        projection = _project_artt_monotone_run_shared_pool(
            payload,
            record_offset=int(best_pre_fragment_run["record_offset"]),
            record_count=int(best_pre_fragment_run["record_count"]),
            token_data_start=int(direct_table["token_data_start"]),
            offset_bias=1,
        )
        suffix_start_record_index = (fragment_offset - int(best_pre_fragment_run["record_offset"])) // 4
        suffix_record_count = max(0, int(best_pre_fragment_run["record_count"]) - suffix_start_record_index)
        shared_pool_suffix_preview = [
            _sanitize_preview_token(str(record["token"]))
            for record in projection.get("records", [])[suffix_start_record_index : suffix_start_record_index + 8]
        ]
        fragment_local_preview = [
            _sanitize_preview_token(str(record["token"]))
            for record in fragment_table.get("records", [])[:8]
        ]
        fragment66_suffix = {
            "is_physical_suffix": (
                int(best_pre_fragment_run["record_end"]) == fragment_end
                and suffix_start_record_index >= 0
            ),
            "suffix_start_record_index": suffix_start_record_index,
            "suffix_record_count": suffix_record_count,
            "shared_pool_projection_matches_fragment66_local_decode": shared_pool_suffix_preview == fragment_local_preview,
            "shared_pool_projection_preview": shared_pool_suffix_preview,
            "fragment66_local_preview": fragment_local_preview,
        }
    return {
        "pre_fragment_monotone_runs": pre_fragment_runs[:8],
        "best_pre_fragment_run": best_pre_fragment_run,
        "best_fragment_or_post_run": best_fragment_or_post_run,
        "post_fragment_monotone_runs": post_fragment_runs[:8],
        "shared_pool_projection": projection,
        "fragment66_suffix": fragment66_suffix,
    }


def _extract_artt_token_tables(payload: bytes) -> dict[str, object]:
    direct_table = _extract_artt_direct_token_table(payload)
    token_data_start = int(direct_table["token_data_start"])
    fragment_table = _extract_artt_fragment_table(payload, token_data_start=token_data_start)
    pre_direct_inventory_probe = _summarize_artt_pre_direct_inventory_probe(
        payload,
        fragment_table=fragment_table,
        direct_table=direct_table,
    )
    shared_pool_end = max(
        int(direct_table["token_data_end"]),
        max(
            (int(record["absolute_offset"]) + int(record["length"]) * 2 for record in fragment_table["records"]),
            default=token_data_start,
        ),
    )
    shared_preview_text = payload[token_data_start : min(shared_pool_end, token_data_start + 320)].decode(
        "utf-16le",
        errors="ignore",
    )
    return {
        "status": "confirmed-shared-pool",
        "shared_token_pool_start": token_data_start,
        "shared_token_pool_end": shared_pool_end,
        "shared_token_pool_preview": shared_preview_text,
        "pre_direct_inventory_probe": pre_direct_inventory_probe,
        "tables": [fragment_table, direct_table],
    }


def _summarize_artt_token_tables(token_tables: dict[str, object]) -> dict[str, object]:
    tables = token_tables["tables"]
    pre_direct_inventory_probe = token_tables.get("pre_direct_inventory_probe", {})
    summary_tables = []
    for table in tables:
        summary_tables.append(
            {
                "name": table["name"],
                "record_offset": table["record_offset"],
                "record_width": table["record_width"],
                "record_count": table["record_count"],
                "offset_bias": table["offset_bias"],
                "classification_counts": table["classification_counts"],
                "sample_tokens": [record["token"] for record in table["records"][:12]],
            }
        )
    fragment_table = next((table for table in tables if table["name"] == "fragment66"), None)
    focused_window = fragment_table["focused_window"] if fragment_table else None
    return {
        "status": token_tables["status"],
        "shared_token_pool_start": token_tables["shared_token_pool_start"],
        "shared_token_pool_end": token_tables["shared_token_pool_end"],
        "shared_token_pool_preview": token_tables["shared_token_pool_preview"][:160],
        "tables": summary_tables,
        "focused_window_4260": {
            "record_offset": focused_window["record_offset"],
            "record_index": focused_window["record_index"],
            "record_count": focused_window["record_count"],
            "sample_tokens": [record["token"] for record in focused_window["records"][:12]],
        }
        if focused_window
        else None,
        "pre_direct_inventory_probe": {
            "best_pre_fragment_run": pre_direct_inventory_probe.get("best_pre_fragment_run"),
            "best_fragment_or_post_run": pre_direct_inventory_probe.get("best_fragment_or_post_run"),
            "post_fragment_monotone_runs": pre_direct_inventory_probe.get("post_fragment_monotone_runs", [])[:4],
            "shared_pool_projection": {
                "offset_bias": (
                    int(pre_direct_inventory_probe["shared_pool_projection"]["offset_bias"])
                    if isinstance(pre_direct_inventory_probe.get("shared_pool_projection"), dict)
                    and "offset_bias" in pre_direct_inventory_probe["shared_pool_projection"]
                    else None
                ),
                "label_phrase_hits": (
                    pre_direct_inventory_probe.get("shared_pool_projection", {}).get("label_phrase_hits", [])
                    if isinstance(pre_direct_inventory_probe.get("shared_pool_projection"), dict)
                    else []
                ),
                "normalized_label_phrase_hits": (
                    pre_direct_inventory_probe.get("shared_pool_projection", {}).get(
                        "normalized_label_phrase_hits", []
                    )
                    if isinstance(pre_direct_inventory_probe.get("shared_pool_projection"), dict)
                    else []
                ),
                "normalized_label_inventory_subrange": (
                    pre_direct_inventory_probe.get("shared_pool_projection", {}).get(
                        "normalized_label_inventory_subrange", {}
                    )
                    if isinstance(pre_direct_inventory_probe.get("shared_pool_projection"), dict)
                    else {}
                ),
                "length_band_samples": (
                    pre_direct_inventory_probe.get("shared_pool_projection", {}).get("length_band_samples", {})
                    if isinstance(pre_direct_inventory_probe.get("shared_pool_projection"), dict)
                    else {}
                ),
            },
            "fragment66_suffix": pre_direct_inventory_probe.get("fragment66_suffix", {}),
        },
    }


def _analyze_artt_token_window(payload: bytes) -> dict[str, object]:
    if ARTT_TOKEN_WINDOW_OFFSET + ARTT_TOKEN_WINDOW_RECORD_COUNT * 4 > len(payload):
        return {
            "record_offset": ARTT_TOKEN_WINDOW_OFFSET,
            "record_count": 0,
            "search_range": {"start": 0, "end": 0, "step": 2},
            "best_char_pool_base": None,
            "top_candidates": [],
            "records": [],
        }

    records = [
        struct.unpack_from("<HH", payload, ARTT_TOKEN_WINDOW_OFFSET + record_index * 4)
        for record_index in range(ARTT_TOKEN_WINDOW_RECORD_COUNT)
    ]

    top_candidates: list[dict[str, object]] = []
    for char_pool_base in range(5200, 5601, 2):
        decoded = [
            _decode_artt_char_pool_token(
                payload,
                char_pool_base=char_pool_base,
                char_pool_offset=char_pool_offset,
                length=length,
            )
            for length, char_pool_offset in records[:12]
        ]
        score = sum(_score_candidate_token(token) for token in decoded)
        top_candidates.append(
            {
                "char_pool_base": char_pool_base,
                "score": score,
                "sample_tokens": decoded[:6],
            }
        )
    top_candidates.sort(key=lambda item: int(item["score"]), reverse=True)
    best_char_pool_base = int(top_candidates[0]["char_pool_base"])

    return {
        "record_offset": ARTT_TOKEN_WINDOW_OFFSET,
        "record_count": len(records),
        "search_range": {"start": 5200, "end": 5600, "step": 2},
        "best_char_pool_base": best_char_pool_base,
        "top_candidates": top_candidates[:5],
        "records": [
            {
                "record_index": record_index,
                "record_offset": ARTT_TOKEN_WINDOW_OFFSET + record_index * 4,
                "length": length,
                "char_pool_offset": char_pool_offset,
                "token": _decode_artt_char_pool_token(
                    payload,
                    char_pool_base=best_char_pool_base,
                    char_pool_offset=char_pool_offset,
                    length=length,
                ),
            }
            for record_index, (length, char_pool_offset) in enumerate(records)
        ],
    }


def _decode_utf16_cstr(payload: bytes) -> str:
    return payload.decode("utf-16le", errors="replace").split("\x00", 1)[0]


def _decode_artt_char_chain_section_token(payload: bytes, code: int) -> str:
    if len(payload) < 16:
        return ""
    header_size, _code_size, code_count, _reserved = struct.unpack_from("<4I", payload)
    if code < 0 or code >= code_count:
        return ""
    code_table_offset = header_size
    char_data_offset = code_table_offset + code_count * 4
    if len(payload) < char_data_offset:
        return ""
    shift, length = struct.unpack_from("<HH", payload, code_table_offset + code * 4)
    start = char_data_offset + shift * 2
    end = start + length * 2
    if end > len(payload):
        return ""
    token = payload[start:end].decode("utf-16le", errors="replace").rstrip("\x00")
    if not token and length:
        token = "\x00"
    return token


def _style_meta_type_name(text_type: object) -> str | None:
    if not isinstance(text_type, int):
        return None
    if 0 <= text_type < len(ARTICLE_STYLE_META_TYPE_NAMES):
        return ARTICLE_STYLE_META_TYPE_NAMES[text_type]
    return None


def _align_bit_position_to_next_byte(bit_position: int) -> tuple[int, int]:
    aligned = (bit_position + 7) & ~7
    return aligned, aligned - bit_position


def _decode_artt_char_chain_values(
    artd_payload: bytes,
    tree_payload: bytes,
    start_bit: int,
) -> tuple[list[int], int, list[int]]:
    if len(tree_payload) < 16:
        raise SLD2Error("ARTT section is shorter than the expected 16-byte CharChain header.")
    header_size, code_size, code_count, _reserved = struct.unpack_from("<4I", tree_payload)
    code_table_offset = header_size
    char_data_offset = code_table_offset + code_count * 4
    if header_size != 16 or len(tree_payload) < char_data_offset:
        raise SLD2Error(
            "ARTT sequential decode currently expects 16-byte CharChain sections with an in-range code table."
        )

    bit_position = start_bit
    decoded_values: list[int] = []
    codes: list[int] = []
    while True:
        code = parse_lsb_fixed_value(artd_payload, bit_position, code_size)
        bit_position += code_size
        codes.append(code)
        if code >= code_count:
            raise SLD2Error(f"ARTT code {code} is out of range for a table with {code_count} codes.")
        shift, length = struct.unpack_from("<HH", tree_payload, code_table_offset + code * 4)
        if length == 0:
            raise SLD2Error("ARTT token length is zero, so sequential CharChain decode cannot advance.")
        start = char_data_offset + shift * 2
        end = start + length * 2
        if end > len(tree_payload):
            raise SLD2Error("ARTT token data extends beyond the decoded section payload.")
        values = list(struct.unpack_from("<" + "H" * length, tree_payload, start))
        for value in values:
            if value == 0:
                return decoded_values, bit_position, codes
            decoded_values.append(value)


def _decode_artt_char_chain_text(
    artd_payload: bytes,
    tree_payload: bytes,
    start_bit: int,
) -> tuple[str, int, list[int]]:
    decoded_values, end_bit, codes = _decode_artt_char_chain_values(artd_payload, tree_payload, start_bit)
    return "".join(chr(value) for value in decoded_values), end_bit, codes


def _summarize_artd_sequential_decode_probe(
    *,
    blob: bytes,
    records: list[object],
    frames: list[dict[str, int]],
    corpus: list[dict[str, object]],
    arts_summary: dict[str, object],
    frame_limit: int = 12,
    block_limit: int = 12,
) -> dict[str, object]:
    del arts_summary
    sample_indexes: list[int] = []
    for value in [0, 1, 2, 16, 33, *(int(row["a_index"]) for row in corpus)]:
        if value not in sample_indexes:
            sample_indexes.append(value)
        if len(sample_indexes) >= frame_limit:
            break
    target_indexes = set(sample_indexes)
    max_index = max(sample_indexes) if sample_indexes else 0

    _context, articles = iter_546c_decoded_articles(blob, records)
    frame_reports: list[dict[str, object]] = []
    verified_anchors: list[dict[str, int]] = []

    for article in articles:
        a_index = int(article["a_index"])
        if article["matched_artq_anchor"]:
            verified_anchors.append(
                {
                    "a_index": a_index,
                    "start_bit": int(article["start_bit"]),
                }
            )
        if a_index in target_indexes:
            block_reports = [
                {
                    "block_index": int(block["block_index"]),
                    "style_index": int(block["style_index"]),
                    "style_tag": block["style_tag"],
                    "style_meta_type": block["style_meta_type"],
                    "style_meta_type_name": block["style_meta_type_name"],
                    "start_bit": int(block["start_bit"]),
                    "end_bit": int(block["end_bit"]),
                    "code_count": int(block["code_count"]),
                    "text_preview": _sanitize_preview_text(str(block["normalized_text"])),
                }
                for block in article["blocks"][:block_limit]
            ]
            frame = find_artd_frame(frames, a_index)
            frame_reports.append(
                {
                    "a_index": a_index,
                    "frame_index": int(frame["frame_index"]),
                    "a_start": int(frame["a_start"]),
                    "a_end": int(frame["a_end"]),
                    "artd_start_bit": int(article["start_bit"]),
                    "artd_end_bit": int(article["end_bit"]),
                    "matched_artq_anchor": bool(article["matched_artq_anchor"]),
                    "wordtype_count": int(article["wordtype_count"]),
                    "wordtypes_head": list(article["wordtypes"][:32]),
                    "wordtype_code_count": len(article["wordtype_codes"]),
                    "visible_text_preview": _sanitize_preview_text(str(article["visible_text"]))[
                        :ARTD_DIRECT255_PREVIEW_CHAR_LIMIT
                    ],
                    "blocks_head": block_reports,
                }
            )
        if a_index >= max_index and len(frame_reports) >= len(target_indexes):
            break

    notes = [
        "Restoring ARTQ shift bits yields monotonic in-range article anchors starting at bit 0.",
        "From those restored anchors, ARTT section 0 decodes full wordtype streams and the per-style ARTT sections then decode the complete article blocks with no special post-wordtype byte align.",
        "The sampled articles now render coherent visible text directly from ARTD/ARTT, including article 0's phrase 'een van de bloedgroepen' and exact boundary hits at restored QA anchors such as A indexes 0, 16, and 33.",
    ]

    return {
        "status": "restored-sequential-decode",
        "sample_article_count": len(frame_reports),
        "verified_anchor_count": len(verified_anchors),
        "verified_anchors_head": verified_anchors[:16],
        "notes": notes,
        "frames": frame_reports,
    }


def _summarize_artt_indexed_sections(blob: bytes, records: list[object]) -> dict[str, object]:
    section_records = records_for_tag(records, "ARTT")
    sections: list[dict[str, object]] = []
    raw_combined_offset = 0
    compression_types = Counter()
    char_chain_sections = 0
    code255_sections: list[dict[str, object]] = []

    for record in section_records:
        raw_payload = section_payload(blob, record)
        decoded_payload = decoded_section_payload(blob, record)
        section: dict[str, object] = {
            "index": record.index,
            "raw_size_bytes": record.size,
            "decoded_size_bytes": len(decoded_payload),
            "flagged": record.flagged,
            "raw_combined_offset_start": raw_combined_offset,
            "raw_combined_offset_end": raw_combined_offset + record.size,
            "raw_storage": "container-compressed" if record.flagged else "raw",
        }
        raw_combined_offset += record.size

        if record.flagged:
            wrapper = parse_compressed_resource_header(raw_payload)
            if wrapper:
                compression_types[int(wrapper["compression_type"])] += 1
                section["container_wrapper"] = wrapper

        if len(decoded_payload) >= 16:
            header_size, code_size, code_count, reserved = struct.unpack_from("<4I", decoded_payload)
            if header_size == 16 and len(decoded_payload) >= header_size + code_count * 4:
                preview_tokens = [
                    _sanitize_preview_token(_decode_artt_char_chain_section_token(decoded_payload, code))
                    for code in range(min(code_count, 12))
                ]
                preview_classifications = Counter(
                    _classify_artt_token(_decode_artt_char_chain_section_token(decoded_payload, code))
                    for code in range(min(code_count, 32))
                )
                char_chain_sections += 1
                section["decoded_storage"] = "char-chain"
                section["char_chain_header"] = {
                    "struct_size": header_size,
                    "code_size": code_size,
                    "code_count": code_count,
                    "reserved": reserved,
                }
                section["preview_tokens"] = preview_tokens
                section["preview_classifications"] = dict(
                    sorted(preview_classifications.items(), key=lambda item: (item[0]))
                )
                if code_count == 255 and code_size == 8:
                    code255_sections.append(
                        {
                            "index": record.index,
                            "preview_tokens": preview_tokens,
                        }
                    )
                sections.append(section)
                continue

        section["decoded_storage"] = "raw"
        section["header_u32"] = (
            list(struct.unpack_from("<4I", decoded_payload)) if len(decoded_payload) >= 16 else []
        )
        sections.append(section)

    def locate_combined_offset(offset: int) -> dict[str, object] | None:
        for section in sections:
            start = int(section["raw_combined_offset_start"])
            end = int(section["raw_combined_offset_end"])
            if start <= offset < end:
                return {
                    "raw_combined_offset": offset,
                    "section_index": int(section["index"]),
                    "raw_section_local_offset": offset - start,
                    "flagged": bool(section["flagged"]),
                    "raw_storage": section["raw_storage"],
                    "decoded_storage": section.get("decoded_storage"),
                    "char_chain_header": section.get("char_chain_header"),
                }
        return None

    return {
        "record_count": len(section_records),
        "container_compressed_record_count": sum(1 for section in sections if section["flagged"]),
        "char_chain_record_count": char_chain_sections,
        "compression_type_histogram": dict(sorted(compression_types.items(), key=lambda item: item[0])),
        "code255_sections": code255_sections,
        "raw_combined_offset_locations": {
            "direct255_offset_6516": locate_combined_offset(ARTT_DIRECT_TOKEN_TABLE_OFFSET),
            "char_pool_base_7536": locate_combined_offset(7536),
            "fragment66_offset_4124": locate_combined_offset(ARTT_FRAGMENT_TABLE_OFFSET),
            "token_window_offset_4260": locate_combined_offset(ARTT_TOKEN_WINDOW_OFFSET),
        },
        "sections": sections,
    }


def _parse_arts_styles(payload: bytes) -> dict[str, object]:
    styles: list[dict[str, object]] = []
    offset = 0
    while offset + 128 <= len(payload):
        (
            struct_size,
            total_size,
            language,
            number_of_variants,
            size_of_style_variant,
            default_variant_index,
            number_of_usages,
            size_of_style_usage,
        ) = struct.unpack_from("<8I", payload, offset)
        if struct_size < 128 or total_size == 0 or offset + total_size > len(payload):
            break

        style_payload = payload[offset : offset + total_size]
        style: dict[str, object] = {
            "index": len(styles),
            "offset": offset,
            "struct_size": struct_size,
            "total_size": total_size,
            "language_code": language,
            "language_code_ascii": decode_u32_printable(language),
            "number_of_variants": number_of_variants,
            "size_of_style_variant": size_of_style_variant,
            "default_variant_index": default_variant_index,
            "number_of_usages": number_of_usages,
            "size_of_style_usage": size_of_style_usage,
            "tag": _decode_utf16_cstr(style_payload[32:96]),
        }

        usage_offset = struct_size
        usage_size = number_of_usages * size_of_style_usage
        if size_of_style_usage == 4 and usage_offset + usage_size <= len(style_payload):
            style["usages"] = list(
                struct.unpack_from("<" + "I" * number_of_usages, style_payload, usage_offset)
            )

        variant_offset = usage_offset + usage_size
        if (
            number_of_variants
            and size_of_style_variant >= 152
            and variant_offset + size_of_style_variant <= len(style_payload)
        ):
            variant_payload = style_payload[variant_offset : variant_offset + size_of_style_variant]
            variant_fields = struct.unpack_from("<21I", variant_payload)
            style["default_variant"] = {
                "struct_size": variant_fields[0],
                "variant_type": variant_fields[1],
                "visible": bool(variant_fields[2]),
                "text_type": variant_fields[3],
                "level": variant_fields[4],
                "color_rgba": list(variant_fields[5:9]),
                "background_color_rgba": list(variant_fields[9:13]),
                "bold": variant_fields[13],
                "italic": bool(variant_fields[14]),
                "underline": variant_fields[15],
                "strikethrough": bool(variant_fields[16]),
                "text_size": variant_fields[17],
                "line_height": variant_fields[18],
                "font_family": variant_fields[19],
                "font_name": variant_fields[20],
                "prefix": _decode_utf16_cstr(variant_payload[84:118]),
                "postfix": _decode_utf16_cstr(variant_payload[118:152]),
            }

        styles.append(style)
        offset += total_size

    return {
        "parsed_style_count": len(styles),
        "fully_consumed": offset == len(payload),
        "styles": styles,
    }


def _summarize_arts(*, blob: bytes, records: list[object], dictionary_header: dict[str, object]) -> dict[str, object]:
    record_summaries: list[dict[str, object]] = []
    compression_types = Counter()
    decoded_payloads: list[bytes] = []
    for record in records_for_tag(records, "ARTS"):
        record_summary: dict[str, object] = {
            "index": record.index,
            "raw_size_bytes": record.size,
            "flagged": record.flagged,
        }
        record_payload = section_payload(blob, record)
        decoded_payload = decoded_section_payload(blob, record)
        decoded_payloads.append(decoded_payload)
        record_summary["decoded_size_bytes"] = len(decoded_payload)
        if record.flagged:
            wrapper = parse_compressed_resource_header(record_payload)
            if wrapper:
                compression_types[int(wrapper["compression_type"])] += 1
                record_summary["container_wrapper"] = wrapper
            record_summary["raw_storage"] = "container-compressed"
        else:
            record_summary["raw_storage"] = "raw"
        record_summary["decoded_header_u32"] = (
            list(struct.unpack_from("<4I", decoded_payload)) if len(decoded_payload) >= 16 else []
        )
        record_summaries.append(record_summary)

    payload = b"".join(decoded_payloads)
    readable_runs = _scan_loose_utf16_ascii_runs(payload)
    parsed_styles = _parse_arts_styles(payload)
    return {
        "decoded_size_bytes": len(payload),
        "style_count": dictionary_header.get("number_of_styles"),
        "has_packed_styles": dictionary_header.get("has_packed_styles"),
        "record_count": len(record_summaries),
        "container_compressed_record_count": sum(1 for record in record_summaries if record["flagged"]),
        "compression_type_histogram": dict(sorted(compression_types.items(), key=lambda item: item[0])),
        "records": record_summaries,
        "readable_run_count": len(readable_runs),
        "readable_runs": readable_runs,
        "parsed_style_count": parsed_styles["parsed_style_count"],
        "styles_fully_consumed": parsed_styles["fully_consumed"],
        "styles": parsed_styles["styles"],
    }


def _summarize_artt(payload: bytes) -> dict[str, object]:
    header_u32 = list(struct.unpack_from("<4I", payload)) if len(payload) >= 16 else []
    boundaries = header_u32[1:] if len(header_u32) >= 4 else []
    utf16_runs = _scan_utf16_ascii_runs(payload)
    token_tables = _extract_artt_token_tables(payload)
    label_runs = [run for run in utf16_runs if run["classification"] == "label"]
    token_tables_summary = _summarize_artt_token_tables(token_tables)
    return {
        "size_bytes": len(payload),
        "header_u32": header_u32,
        "regions": _build_article_regions(len(payload), boundaries, header_size=16),
        "utf16_run_count": len(utf16_runs),
        "utf16_runs": utf16_runs,
        "label_runs": label_runs,
        "token_window": _analyze_artt_token_window(payload),
        "token_tables_summary": token_tables_summary,
        "pre_direct_label_mirror": _summarize_artt_pre_direct_label_mirror(
            label_runs=label_runs,
            token_tables_summary=token_tables_summary,
            token_tables_payload=token_tables,
        ),
        "pre_direct_ngram_inventory": _summarize_artt_pre_direct_ngram_inventory(
            token_tables_payload=token_tables,
        ),
        "token_tables": token_tables,
    }


def _summarize_header_driven_findings(
    dictionary_header: dict[str, object],
    arts_summary: dict[str, object],
    artt_indexed_sections: dict[str, object],
) -> dict[str, object]:
    offset_locations = artt_indexed_sections.get("raw_combined_offset_locations", {})
    direct255_location = offset_locations.get("direct255_offset_6516")
    fragment_location = offset_locations.get("fragment66_offset_4124")
    token_window_location = offset_locations.get("token_window_offset_4260")

    notes: list[str] = []
    if dictionary_header:
        notes.append(
            "HEAD confirms the article resource family as "
            f"{dictionary_header.get('articles_data_tag')}/"
            f"{dictionary_header.get('articles_qa_tag')}/"
            f"{dictionary_header.get('articles_tree_tag')}/"
            f"{dictionary_header.get('articles_style_tag')}."
        )
        notes.append(
            "HEAD also confirms "
            f"ArticlesCompressionMethod={dictionary_header.get('articles_compression_method')}, "
            f"NumberOfStyles={dictionary_header.get('number_of_styles')}, "
            f"HasPackedStyles={1 if dictionary_header.get('has_packed_styles') else 0}."
        )
    if arts_summary.get("container_compressed_record_count"):
        notes.append("Container compression type 1 now decodes cleanly as an LZ4 block.")
        notes.append(
            f"Decoded ARTS yields {arts_summary.get('parsed_style_count')} packed styles "
            f"from {arts_summary.get('record_count')} resource record(s)."
        )
    if direct255_location and not direct255_location.get("flagged"):
        notes.append(
            "The historical direct255 combined offset maps to an uncompressed ARTT section, "
            f"currently section {direct255_location.get('section_index')}."
        )
    if fragment_location and fragment_location.get("flagged"):
        notes.append(
            "The historical fragment66 combined offset lands inside the raw LZ4-compressed payload for "
            f"ARTT section {fragment_location.get('section_index')}; the decoded section itself is now readable."
        )
    if token_window_location and token_window_location.get("flagged"):
        notes.append(
            "The earlier 4260 token-window/probe offsets are likewise raw compressed-body offsets, "
            "so the decoded per-section ARTT tables should now be treated as the primary view."
        )

    return {
        "article_resource_tags": {
            "data": dictionary_header.get("articles_data_tag"),
            "qa": dictionary_header.get("articles_qa_tag"),
            "tree": dictionary_header.get("articles_tree_tag"),
            "style": dictionary_header.get("articles_style_tag"),
        },
        "articles_compression_method": dictionary_header.get("articles_compression_method"),
        "number_of_styles": dictionary_header.get("number_of_styles"),
        "has_packed_styles": dictionary_header.get("has_packed_styles"),
        "container_compression_type": 1 if arts_summary.get("container_compressed_record_count") else None,
        "container_compression_codec": "lz4-block" if arts_summary.get("container_compressed_record_count") else None,
        "parsed_style_count": arts_summary.get("parsed_style_count"),
        "artt_record_count_matches_style_count": dictionary_header.get("number_of_styles")
        == artt_indexed_sections.get("record_count"),
        "arts_style_count_matches_header": dictionary_header.get("number_of_styles")
        == arts_summary.get("parsed_style_count"),
        "notes": notes,
    }


def _summarize_name(payload: bytes) -> dict[str, object]:
    utf16_runs = _scan_utf16_ascii_runs(payload)
    primary_text = str(utf16_runs[0]["text"]) if utf16_runs else ""
    if primary_text.lower().endswith(".ucmp"):
        likely_role = "external-ucmp-resource-name"
    elif primary_text:
        likely_role = "named-resource"
    else:
        likely_role = "unknown"
    return {
        "size_bytes": len(payload),
        "primary_text": primary_text,
        "utf16_run_count": len(utf16_runs),
        "utf16_runs": utf16_runs,
        "likely_role": likely_role,
    }


def _summarize_css_table(tag: str, payload: bytes) -> dict[str, object]:
    role_guesses = {
        "CSSB": "small numeric article-style side table",
        "CSSH": "small numeric article-style header/descriptor table",
        "CSSP": "small numeric article-style paragraph/span table",
    }
    trailing_six_u16_records = []
    if len(payload) >= 8 and (len(payload) - 8) % 12 == 0:
        for record_index in range((len(payload) - 8) // 12):
            offset = 8 + record_index * 12
            trailing_six_u16_records.append(
                {
                    "record_index": record_index,
                    "offset": offset,
                    "u16": list(struct.unpack_from("<6H", payload, offset)),
                }
            )
    utf16_runs = _scan_utf16_ascii_runs(payload)
    ascii_runs = _scan_ascii_runs(payload, limit=8)
    return {
        "size_bytes": len(payload),
        "u32": list(struct.unpack_from("<" + "I" * (len(payload) // 4), payload)) if len(payload) % 4 == 0 else [],
        "u16": list(struct.unpack_from("<" + "H" * (len(payload) // 2), payload)) if len(payload) % 2 == 0 else [],
        "packed_words": _extract_packed_u32_words(payload),
        "ascii_run_count": len(ascii_runs),
        "ascii_runs": ascii_runs,
        "utf16_run_count": len(utf16_runs),
        "utf16_runs": utf16_runs,
        "trailing_six_u16_records": trailing_six_u16_records,
        "likely_role": role_guesses.get(tag, "small numeric style table"),
    }


def _is_ucmp_case_pair_run(text: str) -> bool:
    if len(text) < 20 or len(text) % 2 != 0:
        return False
    pair_count = len(text) // 2
    matching_pairs = sum(
        1
        for left, right in zip(text[0::2], text[1::2])
        if left != right and left.lower() == right.lower()
    )
    return matching_pairs >= max(8, pair_count // 2)


def _is_ucmp_punctuation_run(text: str) -> bool:
    punctuation_count = sum(not char.isalnum() and not char.isspace() for char in text)
    return len(text) >= 12 and punctuation_count >= max(6, len(text) // 4)


def _summarize_ucmp(payload: bytes) -> dict[str, object]:
    utf16_runs = _scan_utf16_ascii_runs(payload)
    ascii_runs = _scan_ascii_runs(payload, limit=12)
    case_pair_runs = [run for run in utf16_runs if _is_ucmp_case_pair_run(str(run["text"]))]
    punctuation_runs = [run for run in utf16_runs if _is_ucmp_punctuation_run(str(run["text"]))]
    alphabet_runs = [
        run
        for run in utf16_runs
        if "ABCDEFGHIJKLMNOPQRSTUVWXYZ" in str(run["text"]) or "abcdefghijklmnopqrstuvwxyz" in str(run["text"])
    ]
    likely_role = "shared unicode mapping/classification resource"
    if not case_pair_runs and not punctuation_runs:
        likely_role = "generic text/helper resource"
    return {
        "size_bytes": len(payload),
        "header_u32": list(struct.unpack_from("<8I", payload)) if len(payload) >= 32 else [],
        "ascii_run_count": len(ascii_runs),
        "ascii_runs": ascii_runs,
        "utf16_run_count": len(utf16_runs),
        "utf16_runs": utf16_runs,
        "case_pair_run_count": len(case_pair_runs),
        "case_pair_runs": case_pair_runs,
        "punctuation_run_count": len(punctuation_runs),
        "punctuation_runs": punctuation_runs,
        "alphabet_run_count": len(alphabet_runs),
        "alphabet_runs": alphabet_runs,
        "likely_role": likely_role,
    }


def _summarize_hcmp(payload: bytes) -> dict[str, object]:
    ascii_runs = _scan_ascii_runs(payload)
    reference_tag = str(ascii_runs[0]["text"]) if ascii_runs else ""
    locale_hint = str(ascii_runs[1]["text"]) if len(ascii_runs) >= 2 else ""
    return {
        "size_bytes": len(payload),
        "header_u32": list(struct.unpack_from("<7I", payload)) if len(payload) >= 28 else [],
        "ascii_run_count": len(ascii_runs),
        "ascii_runs": ascii_runs,
        "reference_tag": reference_tag,
        "locale_hint": locale_hint,
        "likely_role": "shared helper/reference for the named UCMP resource",
    }


def _score_stride_window(data: bytes, stride_bytes: int) -> dict[str, object] | None:
    if stride_bytes <= 0:
        return None
    row_count = len(data) // stride_bytes
    if row_count < 4:
        return None
    sample_columns = min(stride_bytes, 8)
    distinct_counts = [
        len({data[row_index * stride_bytes + column] for row_index in range(row_count)})
        for column in range(sample_columns)
    ]
    score = sum(count / row_count for count in distinct_counts) / sample_columns
    return {
        "stride_bytes": stride_bytes,
        "score": round(score, 4),
        "row_count": row_count,
        "remainder": len(data) % stride_bytes,
        "column_distinct_counts": distinct_counts,
    }


def _infer_mtdd_prefix_layout(
    records: list[dict[str, object]],
    mtdd_payload: bytes,
) -> dict[str, object]:
    preamble_bytes = 34
    if len(records) < 35 or len(mtdd_payload) < preamble_bytes:
        return {}
    sections = []
    mtdd_offset = preamble_bytes
    for record in records[3:35]:
        width_bytes = int(record["u32"][0])
        count = int(record["u32"][1])
        size_bytes = width_bytes * count
        section = {
            "record_index": int(record["record_index"]),
            "mtdh_offset": int(record["offset"]),
            "width_bytes": width_bytes,
            "count": count,
            "size_bytes": size_bytes,
            "mtdd_start": mtdd_offset,
            "mtdd_end": mtdd_offset + size_bytes,
            "empty": size_bytes == 0,
        }
        if size_bytes > 0 and mtdd_offset < len(mtdd_payload):
            section["sample_prefix_hex"] = mtdd_payload[
                mtdd_offset : min(len(mtdd_payload), mtdd_offset + min(size_bytes, 16))
            ].hex()
        sections.append(section)
        mtdd_offset += size_bytes
    return {
        "preamble_bytes": preamble_bytes,
        "preamble_hex": mtdd_payload[:preamble_bytes].hex(),
        "descriptor_record_start": 3,
        "descriptor_record_end": 34,
        "section_count": len(sections),
        "covered_bytes": mtdd_offset - preamble_bytes,
        "coverage_end": mtdd_offset,
        "covers_mtdd_prefix": mtdd_offset <= len(mtdd_payload),
        "sections": sections,
    }


def _u24_le_from_triplet(row: tuple[int, int, int]) -> int:
    return int(row[0]) | (int(row[1]) << 8) | (int(row[2]) << 16)


def _format_u24_hex(value: int) -> str:
    return f"0x{int(value) & 0xFFFFFF:06x}"


def _classify_mtdd_generator_family(word_diffs: list[int]) -> tuple[str, set[int], str]:
    if not word_diffs:
        return ("unknown", set(), "insufficient rows to classify")
    top_diff = Counter(word_diffs).most_common(1)[0][0]
    if top_diff in {0x000200, 0x000201}:
        return (
            "u24_step_0x000200",
            {0x000200, 0x000201},
            "single little-endian 24-bit progression; the middle byte rises by 2 with periodic carry",
        )
    if top_diff == 0x200008:
        return (
            "u24_step_0x200008",
            {0x200008},
            "single little-endian 24-bit progression; rows advance by +0x200008",
        )
    if top_diff == 0x080002:
        return (
            "u24_step_0x080002",
            {0x080002},
            "single little-endian 24-bit progression; rows advance by +0x080002",
        )
    if top_diff in {0x002000, 0x002001}:
        return (
            "u24_step_0x002000",
            {0x002000, 0x002001},
            "single little-endian 24-bit progression; rows advance by +0x002000 with periodic carry",
        )
    if top_diff in {0x000080, 0x000081}:
        return (
            "u24_step_0x000080",
            {0x000080, 0x000081},
            "single little-endian 24-bit progression; rows advance by +0x000080 with periodic carry",
        )
    if top_diff in {0x008000, 0x008001}:
        return (
            "paired_toggle_0x008000",
            {0x008000, 0x008001},
            "two interleaved lanes separated by +0x008000; the paired lanes advance independently",
        )
    return ("unknown", {top_diff}, "no stable generator family classified yet")


def _summarize_mtdd_generator_phase(
    rows: list[tuple[int, int, int]],
    *,
    phase_index: int,
) -> tuple[dict[str, object], set[int]]:
    words = [_u24_le_from_triplet(row) for row in rows]
    word_diffs = [((words[index + 1] - words[index]) & 0xFFFFFF) for index in range(len(words) - 1)]
    family, allowed_word_diffs, description = _classify_mtdd_generator_family(word_diffs)
    summary: dict[str, object] = {
        "phase_index": phase_index,
        "family": family,
        "family_description": description,
        "row_count": len(rows),
        "seed_bytes": list(rows[0]) if rows else None,
        "seed_u24_le": _format_u24_hex(words[0]) if words else None,
        "dominant_u24_deltas": [
            {"u24_le": _format_u24_hex(delta), "count": count}
            for delta, count in Counter(word_diffs).most_common(4)
        ],
        "sample_rows": [list(row) for row in rows[:6]],
        "tail_rows": [list(row) for row in rows[-6:]],
    }
    if family == "paired_toggle_0x008000":
        paired_lanes = []
        for lane_index in range(2):
            lane_rows = rows[lane_index::2]
            lane_words = [_u24_le_from_triplet(row) for row in lane_rows]
            lane_diffs = [
                ((lane_words[index + 1] - lane_words[index]) & 0xFFFFFF)
                for index in range(len(lane_words) - 1)
            ]
            paired_lanes.append(
                {
                    "lane_index": lane_index,
                    "seed_bytes": list(lane_rows[0]) if lane_rows else None,
                    "seed_u24_le": _format_u24_hex(lane_words[0]) if lane_words else None,
                    "dominant_u24_deltas": [
                        {"u24_le": _format_u24_hex(delta), "count": count}
                        for delta, count in Counter(lane_diffs).most_common(3)
                    ],
                    "sample_rows": [list(row) for row in lane_rows[:6]],
                }
            )
        summary["paired_lane_separation_u24_le"] = _format_u24_hex(0x008000)
        summary["paired_lanes"] = paired_lanes
    return summary, allowed_word_diffs


def _locate_mtdd_generator_break(mtdd_payload: bytes, *, start_offset: int) -> int | None:
    rows = [
        tuple(mtdd_payload[offset : offset + 3])
        for offset in range(start_offset, len(mtdd_payload) - 2, 3)
    ]
    if len(rows) < 12:
        return None
    first_bad_offsets = []
    for phase_index in range(3):
        phase_rows = rows[phase_index::3]
        phase_words = [_u24_le_from_triplet(row) for row in phase_rows]
        phase_diffs = [
            ((phase_words[index + 1] - phase_words[index]) & 0xFFFFFF)
            for index in range(len(phase_words) - 1)
        ]
        _, allowed_word_diffs, _ = _classify_mtdd_generator_family(phase_diffs)
        if not allowed_word_diffs:
            continue
        first_bad_index = next(
            (
                index
                for index, delta in enumerate(phase_diffs)
                if delta not in allowed_word_diffs
            ),
            None,
        )
        if first_bad_index is None:
            continue
        bad_global_row = phase_index + 3 * (first_bad_index + 1)
        first_bad_offsets.append(start_offset + bad_global_row * 3)
    return min(first_bad_offsets) if first_bad_offsets else None


def _analyze_mtdd_generator_segments(
    mtdd_payload: bytes,
    *,
    late_offsets: list[int],
    heuristic_phase_end: int | None,
) -> dict[str, object]:
    if len(late_offsets) < 4:
        return {}
    phase_end_offset = _locate_mtdd_generator_break(mtdd_payload, start_offset=int(late_offsets[-1]))
    if phase_end_offset is None:
        phase_end_offset = heuristic_phase_end
    if phase_end_offset is None or phase_end_offset <= int(late_offsets[-1]):
        return {}

    segment_ranges = [
        (int(late_offsets[index]), int(late_offsets[index + 1]))
        for index in range(len(late_offsets) - 1)
    ]
    segment_ranges.append((int(late_offsets[-1]), int(phase_end_offset)))

    family_catalog = {
        "u24_step_0x000200": "single little-endian 24-bit progression with +0x000200 core step",
        "u24_step_0x200008": "single little-endian 24-bit progression with +0x200008 step",
        "paired_toggle_0x008000": (
            "two interleaved lanes separated by +0x008000, each lane carrying its own smaller progression"
        ),
    }
    segments = []
    for segment_index, (start, end) in enumerate(segment_ranges):
        data = mtdd_payload[start:end]
        usable_length = len(data) - (len(data) % 3)
        rows = [tuple(data[offset : offset + 3]) for offset in range(0, usable_length, 3)]
        phases = []
        phase_order = []
        for phase_index in range(3):
            phase_summary, _ = _summarize_mtdd_generator_phase(rows[phase_index::3], phase_index=phase_index)
            phases.append(phase_summary)
            phase_order.append(str(phase_summary["family"]))
        motif_triplets_head = []
        triplet_count = len(rows) // 3
        for motif_index in range(min(4, triplet_count)):
            start_row = motif_index * 3
            motif_triplets_head.append(
                {
                    "motif_index": motif_index,
                    "rows": [list(row) for row in rows[start_row : start_row + 3]],
                }
            )
        segments.append(
            {
                "segment_index": segment_index,
                "start": start,
                "end": end,
                "span_bytes": end - start,
                "row_count_3byte": len(rows),
                "anchored_by_mtdh": segment_index < len(late_offsets) - 1,
                "phase_order": phase_order,
                "motif_triplets_head": motif_triplets_head,
                "phases": phases,
            }
        )

    post_break_preview_rows = []
    if phase_end_offset < len(mtdd_payload):
        preview = mtdd_payload[phase_end_offset : min(len(mtdd_payload), phase_end_offset + 18)]
        post_break_preview_rows = [
            list(preview[offset : offset + 3])
            for offset in range(0, len(preview) - (len(preview) % 3), 3)
        ]

    return {
        "status": "interleaved-3byte-generators",
        "interpretation": (
            "The late MTDD 3-byte phase is better explained as three interleaved generator families "
            "than as plain flat records. Grouping by row_index % 3 exposes simple little-endian "
            "24-bit progressions, while the 9-byte triplets read naturally as one row from each family."
        ),
        "heuristic_window_phase_end": heuristic_phase_end,
        "phase_end_offset": phase_end_offset,
        "phase_end_differs_from_window_heuristic": (
            heuristic_phase_end is not None and int(phase_end_offset) != int(heuristic_phase_end)
        ),
        "family_catalog": family_catalog,
        "segment_count": len(segments),
        "segments": segments,
        "post_break_preview_rows": post_break_preview_rows,
    }


def _infer_mtdd_late_stream(
    records: list[dict[str, object]],
    mtdd_payload: bytes,
) -> dict[str, object]:
    if len(records) < 37:
        return {}
    offsets = []
    for record in records[35:]:
        for slot_index, raw_value in enumerate(record["u32"]):
            low_u16 = int(raw_value) & 0xFFFF
            high_u16 = int(raw_value) >> 16
            if low_u16 == 0:
                continue
            offsets.append(
                {
                    "record_index": int(record["record_index"]),
                    "slot_index": slot_index,
                    "word_index": int(record["record_index"]) * 2 + slot_index,
                    "raw_u32": int(raw_value),
                    "offset": low_u16,
                    "flag": high_u16,
                    "flagged": high_u16 != 0,
                }
            )
    if not offsets:
        return {}
    base_offset = int(offsets[0]["offset"])
    aligned_to_3byte_grid = all((int(entry["offset"]) - base_offset) % 3 == 0 for entry in offsets)
    for entry in offsets:
        entry["relative_bytes"] = int(entry["offset"]) - base_offset
        if aligned_to_3byte_grid:
            entry["row_index_3byte"] = entry["relative_bytes"] // 3

    natural_block_bytes = (
        int(offsets[1]["offset"]) - int(offsets[0]["offset"]) if len(offsets) >= 2 else None
    )
    natural_block_row_count = None
    if (
        natural_block_bytes is not None
        and natural_block_bytes > 0
        and aligned_to_3byte_grid
        and natural_block_bytes % 3 == 0
    ):
        natural_block_row_count = natural_block_bytes // 3

    window_summaries = []
    three_byte_phase_window_count = 0
    three_byte_phase_end = None
    if natural_block_bytes is not None and natural_block_bytes > 0:
        window_start = base_offset
        while window_start + natural_block_bytes <= len(mtdd_payload) and len(window_summaries) < 24:
            window = mtdd_payload[window_start : window_start + natural_block_bytes]
            stride_scores = [
                score
                for score in (
                    _score_stride_window(window, stride_bytes) for stride_bytes in range(2, 10)
                )
                if score is not None
            ]
            if not stride_scores:
                break
            stride_scores.sort(
                key=lambda item: (
                    float(item["score"]),
                    int(item["remainder"]),
                    int(item["stride_bytes"]),
                )
            )
            best = stride_scores[0]
            factor_candidates = [
                item
                for item in stride_scores[1:]
                if int(item["remainder"]) == 0
                and int(best["stride_bytes"]) % int(item["stride_bytes"]) == 0
                and float(item["score"]) <= float(best["score"]) + 0.05
            ]
            if factor_candidates:
                best = min(
                    factor_candidates,
                    key=lambda item: (int(item["stride_bytes"]), float(item["score"])),
                )
            second = next((item for item in stride_scores if item is not best), None)
            window_summaries.append(
                {
                    "start": window_start,
                    "end": window_start + natural_block_bytes,
                    "best_stride_bytes": int(best["stride_bytes"]),
                    "best_score": float(best["score"]),
                    "best_row_count": int(best["row_count"]),
                    "second_best_stride_bytes": (
                        int(second["stride_bytes"]) if second is not None else None
                    ),
                    "second_best_score": float(second["score"]) if second is not None else None,
                }
            )
            if three_byte_phase_end is None:
                if int(best["stride_bytes"]) == 3:
                    three_byte_phase_window_count += 1
                else:
                    three_byte_phase_end = window_start
            window_start += natural_block_bytes
        if three_byte_phase_end is None and three_byte_phase_window_count > 0:
            three_byte_phase_end = base_offset + three_byte_phase_window_count * natural_block_bytes

    heuristic_three_byte_phase_end = three_byte_phase_end
    generator_analysis = _analyze_mtdd_generator_segments(
        mtdd_payload,
        late_offsets=[int(entry["offset"]) for entry in offsets],
        heuristic_phase_end=heuristic_three_byte_phase_end,
    )
    if generator_analysis.get("phase_end_offset") is not None:
        three_byte_phase_end = int(generator_analysis["phase_end_offset"])

    logical_subtables = []
    endpoints = [int(entry["offset"]) for entry in offsets[1:]]
    if three_byte_phase_end is not None and three_byte_phase_end > int(offsets[-1]["offset"]):
        endpoints.append(three_byte_phase_end)
    for index, entry in enumerate(offsets):
        logical_subtable = {
            "offset": int(entry["offset"]),
            "flag": int(entry["flag"]),
            "flagged": bool(entry["flagged"]),
        }
        if aligned_to_3byte_grid:
            logical_subtable["row_index_3byte"] = int(entry["relative_bytes"]) // 3
        if index < len(endpoints):
            end_offset = endpoints[index]
            logical_subtable["end_offset"] = end_offset
            logical_subtable["span_bytes"] = end_offset - int(entry["offset"])
            if aligned_to_3byte_grid and logical_subtable["span_bytes"] % 3 == 0:
                logical_subtable["record_count_3byte"] = logical_subtable["span_bytes"] // 3
        logical_subtables.append(logical_subtable)

    return {
        "offsets": offsets,
        "base_offset": base_offset,
        "aligned_to_3byte_grid": aligned_to_3byte_grid,
        "natural_block_bytes": natural_block_bytes,
        "natural_block_row_count_3byte": natural_block_row_count,
        "heuristic_window_three_byte_phase_end": heuristic_three_byte_phase_end,
        "three_byte_phase_end": three_byte_phase_end,
        "three_byte_phase_window_count": three_byte_phase_window_count,
        "window_summaries": window_summaries,
        "generator_analysis": generator_analysis,
        "logical_subtables": logical_subtables,
    }


def _summarize_mtdh(
    payload: bytes,
    *,
    fragment_table: dict[str, object],
    direct_table: dict[str, object],
    cssh_summary: dict[str, object],
    mtdd_payload: bytes,
) -> dict[str, object]:
    record_width = 8 if len(payload) % 8 == 0 else None
    records = []
    if record_width is not None:
        for record_index in range(len(payload) // record_width):
            offset = record_index * record_width
            records.append(
                {
                    "record_index": record_index,
                    "offset": offset,
                    "u16": list(struct.unpack_from("<4H", payload, offset)),
                    "u32": list(struct.unpack_from("<2I", payload, offset)),
                }
            )
    packed_words = _extract_packed_u32_words(payload)
    descriptor_matches = []
    for word in packed_words:
        width = int(word["low_u16"])
        count = int(word["high_u16"])
        if width == int(fragment_table["record_width"]) and count == int(fragment_table["record_count"]):
            descriptor_matches.append(
                {
                    "target": "ARTT.fragment66",
                    "word_index": word["word_index"],
                    "offset": word["offset"],
                    "width": width,
                    "count": count,
                }
            )
        if (
            cssh_summary["packed_words"]
            and word["u32"] == cssh_summary["packed_words"][0]["u32"]
        ):
            descriptor_matches.append(
                {
                    "target": "CSSH.leading-packed-word",
                    "word_index": word["word_index"],
                    "offset": word["offset"],
                    "width": width,
                    "count": count,
                }
            )
    notable_absences = []
    if not any(
        int(word["low_u16"]) == int(direct_table["record_width"])
        and int(word["high_u16"]) == int(direct_table["record_count"])
        for word in packed_words
    ):
        notable_absences.append("No packed MTDH word cleanly matches the ARTT direct255 table.")
    mtdd_prefix_layout = _infer_mtdd_prefix_layout(records, mtdd_payload)
    mtdd_late_stream = _infer_mtdd_late_stream(records, mtdd_payload)
    coverage_end_link = None
    if mtdd_prefix_layout and mtdd_late_stream:
        coverage_end = int(mtdd_prefix_layout["coverage_end"])
        coverage_end_link = next(
            (
                {
                    "offset": int(entry["offset"]),
                    "record_index": int(entry["record_index"]),
                    "slot_index": int(entry["slot_index"]),
                    "flag": int(entry["flag"]),
                }
                for entry in mtdd_late_stream["offsets"]
                if int(entry["offset"]) == coverage_end
            ),
            None,
        )
        if coverage_end_link is not None:
            mtdd_prefix_layout["coverage_end_matches_late_offset"] = coverage_end_link
    return {
        "size_bytes": len(payload),
        "record_width": record_width,
        "record_count": len(records),
        "records": records,
        "packed_words": packed_words,
        "descriptor_matches": descriptor_matches,
        "notable_absences": notable_absences,
        "mtdd_inference": {
            "descriptor_driven_prefix": mtdd_prefix_layout,
            "late_stream": mtdd_late_stream,
        },
        "likely_role": (
            "mixed descriptor/size table; exact packed-word matches exist for CSSH (16x4) "
            "and the ARTT fragment66 table (4x66), and records 3..34 also model a "
            "34-byte MTDD preamble followed by fixed-width MTDD sections ending at 8578"
        ),
    }


def _summarize_mtdd(
    payload: bytes,
    *,
    mtdh_summary: dict[str, object] | None = None,
) -> dict[str, object]:
    header_u16 = list(struct.unpack_from("<16H", payload)) if len(payload) >= 32 else []
    header_u32 = list(struct.unpack_from("<4I", payload)) if len(payload) >= 16 else []
    ascii_runs = _scan_ascii_runs(payload, limit=40)
    summary = {
        "size_bytes": len(payload),
        "header_u16": header_u16,
        "header_u32": header_u32,
        "ascii_run_count": len(ascii_runs),
        "ascii_runs": ascii_runs,
    }
    if mtdh_summary is not None:
        mtdd_inference = mtdh_summary.get("mtdd_inference")
        if isinstance(mtdd_inference, dict):
            descriptor_prefix = mtdd_inference.get("descriptor_driven_prefix")
            late_stream = mtdd_inference.get("late_stream")
            if isinstance(descriptor_prefix, dict) or isinstance(late_stream, dict):
                summary["mtdh_cross_links"] = {
                    "descriptor_preamble_bytes": (
                        int(descriptor_prefix["preamble_bytes"])
                        if isinstance(descriptor_prefix, dict)
                        and "preamble_bytes" in descriptor_prefix
                        else None
                    ),
                    "descriptor_coverage_end": (
                        int(descriptor_prefix["coverage_end"])
                        if isinstance(descriptor_prefix, dict)
                        and "coverage_end" in descriptor_prefix
                        else None
                    ),
                    "descriptor_section_count": (
                        int(descriptor_prefix["section_count"])
                        if isinstance(descriptor_prefix, dict)
                        and "section_count" in descriptor_prefix
                        else None
                    ),
                    "coverage_end_matches_late_offset": (
                        descriptor_prefix.get("coverage_end_matches_late_offset")
                        if isinstance(descriptor_prefix, dict)
                        else None
                    ),
                    "late_offsets": (
                        [int(entry["offset"]) for entry in late_stream.get("offsets", [])]
                        if isinstance(late_stream, dict)
                        else []
                    ),
                    "late_offsets_align_to_3byte_grid": (
                        bool(late_stream["aligned_to_3byte_grid"])
                        if isinstance(late_stream, dict)
                        and "aligned_to_3byte_grid" in late_stream
                        else None
                    ),
                    "late_three_byte_phase_start": (
                        int(late_stream["base_offset"])
                        if isinstance(late_stream, dict) and "base_offset" in late_stream
                        else None
                    ),
                    "late_three_byte_phase_end": (
                        int(late_stream["three_byte_phase_end"])
                        if isinstance(late_stream, dict)
                        and late_stream.get("three_byte_phase_end") is not None
                        else None
                    ),
                    "late_window_three_byte_phase_end": (
                        int(late_stream["heuristic_window_three_byte_phase_end"])
                        if isinstance(late_stream, dict)
                        and late_stream.get("heuristic_window_three_byte_phase_end") is not None
                        else None
                    ),
                    "late_three_byte_phase_window_count": (
                        int(late_stream["three_byte_phase_window_count"])
                        if isinstance(late_stream, dict)
                        and "three_byte_phase_window_count" in late_stream
                        else None
                    ),
                    "late_generator_phase_end": (
                        int(late_stream["generator_analysis"]["phase_end_offset"])
                        if isinstance(late_stream, dict)
                        and isinstance(late_stream.get("generator_analysis"), dict)
                        and late_stream["generator_analysis"].get("phase_end_offset") is not None
                        else None
                    ),
                    "late_generator_phase_orders": (
                        [
                            segment["phase_order"]
                            for segment in late_stream["generator_analysis"].get("segments", [])
                        ]
                        if isinstance(late_stream, dict)
                        and isinstance(late_stream.get("generator_analysis"), dict)
                        else []
                    ),
                    "late_logical_subtables": (
                        late_stream.get("logical_subtables") if isinstance(late_stream, dict) else []
                    ),
                }
    return summary


def _summarize_codec_relationships(
    *,
    name_summary: dict[str, object],
    artt_summary: dict[str, object],
    css_summaries: dict[str, dict[str, object]],
    hcmp_summary: dict[str, object],
    ucmp_summary: dict[str, object],
    mtdh_summary: dict[str, object],
    mtdd_class_dispatch_probe: dict[str, object],
) -> dict[str, object]:
    name_text = str(name_summary.get("primary_text") or "")
    likely_shared_resources = []
    if name_text.lower().endswith(".ucmp"):
        likely_shared_resources.append("NAME")
    if hcmp_summary.get("reference_tag") == "UCMP":
        likely_shared_resources.append("HCMP")
    if (
        int(ucmp_summary.get("case_pair_run_count", 0)) > 0
        or int(ucmp_summary.get("punctuation_run_count", 0)) > 0
    ):
        likely_shared_resources.append("UCMP")
    likely_article_rendering_resources = [tag for tag, summary in css_summaries.items() if summary["size_bytes"] > 0]
    mtdd_inference = mtdh_summary.get("mtdd_inference", {})
    descriptor_prefix = (
        mtdd_inference.get("descriptor_driven_prefix", {}) if isinstance(mtdd_inference, dict) else {}
    )
    late_stream = mtdd_inference.get("late_stream", {}) if isinstance(mtdd_inference, dict) else {}
    class_table_summary = mtdd_class_dispatch_probe.get("class_table", {})
    combined_68wide_summary = mtdd_class_dispatch_probe.get("combined_68wide_sections", {})
    artt_inventory_probe = (
        artt_summary.get("token_tables_summary", {}).get("pre_direct_inventory_probe", {})
        if isinstance(artt_summary.get("token_tables_summary"), dict)
        else {}
    )
    artt_label_mirror = (
        artt_summary.get("pre_direct_label_mirror", {})
        if isinstance(artt_summary.get("pre_direct_label_mirror"), dict)
        else {}
    )
    artt_ngram_inventory = (
        artt_summary.get("pre_direct_ngram_inventory", {})
        if isinstance(artt_summary.get("pre_direct_ngram_inventory"), dict)
        else {}
    )
    artt_control_probe = (
        mtdd_class_dispatch_probe.get("artt_pre_direct_control_probe", {})
        if isinstance(mtdd_class_dispatch_probe.get("artt_pre_direct_control_probe"), dict)
        else {}
    )
    mtdd_tail_template_direct255_links = (
        mtdd_class_dispatch_probe.get("mtdd_tail_template_direct255_links", {})
        if isinstance(mtdd_class_dispatch_probe.get("mtdd_tail_template_direct255_links"), dict)
        else {}
    )
    return {
        "likely_shared_resources": likely_shared_resources,
        "likely_article_rendering_resources": likely_article_rendering_resources,
        "shared_resource_chain": {
            "name_text": name_text,
            "hcmp_reference_tag": hcmp_summary.get("reference_tag"),
            "hcmp_locale_hint": hcmp_summary.get("locale_hint"),
        },
        "mtdh_exact_links": mtdh_summary["descriptor_matches"],
        "mtdh_mtdd_links": {
            "descriptor_coverage_end": descriptor_prefix.get("coverage_end"),
            "coverage_end_matches_late_offset": descriptor_prefix.get("coverage_end_matches_late_offset"),
            "late_offsets": [entry["offset"] for entry in late_stream.get("offsets", [])],
            "late_three_byte_phase_end": late_stream.get("three_byte_phase_end"),
            "late_generator_phase_end": (
                late_stream.get("generator_analysis", {}).get("phase_end_offset")
                if isinstance(late_stream, dict)
                else None
            ),
        },
        "mtdd_class_dispatch_links": {
            "class_table_mtdd_start": class_table_summary.get("mtdd_start"),
            "class_table_mtdd_end": class_table_summary.get("mtdd_end"),
            "class_value_count": class_table_summary.get("unique_class_value_count"),
            "combined_68wide_class_coverage_count": combined_68wide_summary.get("class_set_overlap_count"),
            "combined_68wide_observed_class_mass_ratio": combined_68wide_summary.get("observed_class_mass_ratio"),
        },
        "artt_inventory_links": {
            "best_pre_fragment_run": artt_inventory_probe.get("best_pre_fragment_run"),
            "best_fragment_or_post_run": artt_inventory_probe.get("best_fragment_or_post_run"),
            "shared_pool_projection_label_phrase_hits": (
                artt_inventory_probe.get("shared_pool_projection", {}).get("label_phrase_hits", [])
                if isinstance(artt_inventory_probe.get("shared_pool_projection"), dict)
                else []
            ),
            "normalized_label_inventory_subrange": (
                artt_inventory_probe.get("shared_pool_projection", {}).get(
                    "normalized_label_inventory_subrange", {}
                )
                if isinstance(artt_inventory_probe.get("shared_pool_projection"), dict)
                else {}
            ),
            "fragment66_suffix": artt_inventory_probe.get("fragment66_suffix", {}),
        },
        "artt_label_mirror": artt_label_mirror,
        "artt_ngram_inventory": artt_ngram_inventory,
        "artt_pre_direct_control_probe": {
            "validated_control_path_selects_all_7_bands": artt_control_probe.get("negative_result", {}).get(
                "validated_control_path_selects_all_7_bands"
            )
            if isinstance(artt_control_probe.get("negative_result"), dict)
            else None,
            "validated_control_path_selects_full_label_subrange": artt_control_probe.get(
                "negative_result", {}
            ).get("validated_control_path_selects_full_label_subrange")
            if isinstance(artt_control_probe.get("negative_result"), dict)
            else None,
            "record5_observed_label_hit_ratio": artt_control_probe.get("negative_result", {}).get(
                "record5_observed_label_hit_ratio"
            )
            if isinstance(artt_control_probe.get("negative_result"), dict)
            else None,
            "record5_structural_label_coverage_ratio": artt_control_probe.get("negative_result", {}).get(
                "record5_structural_label_coverage_ratio"
            )
            if isinstance(artt_control_probe.get("negative_result"), dict)
            else None,
            "record14_observed_label_hit_ratio": artt_control_probe.get("negative_result", {}).get(
                "record14_observed_label_hit_ratio"
            )
            if isinstance(artt_control_probe.get("negative_result"), dict)
            else None,
        },
        "mtdd_tail_template_direct255_links": {
            "family_count": mtdd_tail_template_direct255_links.get("family_count"),
            "families": [
                {
                    "skeleton_tokens": family.get("skeleton_tokens"),
                    "skeleton_direct255_codes": family.get("skeleton_direct255_codes"),
                    "skeleton_is_step32_progression": family.get("skeleton_is_step32_progression"),
                    "variable_windows_are_contiguous_direct255_ranges": family.get(
                        "variable_windows_are_contiguous_direct255_ranges"
                    ),
                    "variable_code_window_length_set": family.get("variable_code_window_length_set"),
                    "variable_code_start_step_set": family.get("variable_code_start_step_set"),
                }
                for family in mtdd_tail_template_direct255_links.get("families", [])[:3]
            ],
        },
        "notable_absences": mtdh_summary["notable_absences"],
        "working_hypothesis": (
            "NAME/HCMP/UCMP still look like shared helper infrastructure and CSSB/CSSH/CSSP still look like "
            "article-rendering side tables, but the main article path is now materially recovered: restore "
            "ARTQ shift bits, decode wordtypes with ARTT section 0, then decode each block with the matching "
            "per-style ARTT section. With restored ARTQ anchors, the sequential decode reaches exact QA "
            "boundaries and yields coherent full article text directly from ARTD/ARTT. MTDH/MTDD remain "
            "structurally interesting, but they are no longer required to explain the core method-2 article "
            "bitstream."
        ),
        "decode_implication": (
            "The remaining work is mostly renderer fidelity rather than fundamental article access: interpret "
            "the metadata/control blocks more faithfully, explain the header-hash versus effective ARTQ-restore "
            "hash mismatch, and decide how preservation-grade exports should retain switch/table/link structure. "
            "UCMP/HCMP and MTDD may still explain ancillary helpers, but they are no longer blockers for an "
            "end-to-end article exporter."
        ),
    }


def analyze_546c_article_codec(source: Path, output_dir: Path, *, sample_limit: int = 24) -> int:
    from .artd_preview import _summarize_mtdd_class_dispatch_probe

    blob, clusters, records, dictionary_id = load_dictionary(source)
    if dictionary_id != "546C":
        raise SLD2Error("Article-codec analysis is currently implemented only for 546C.sdc.")

    output_dir.mkdir(parents=True, exist_ok=True)
    dictionary_header = parse_dictionary_header(blob, records)
    artq_header, frames, corpus = build_546c_artd_corpus(blob, records, sample_limit=sample_limit)
    artd_payload = combine_tag_payload(blob, records, "ARTD", required=True)
    artt_payload = combine_tag_payload(blob, records, "ARTT", required=True)
    name_payload = combine_tag_payload(blob, records, "NAME", required=True)
    cssb_payload = combine_tag_payload(blob, records, "CSSB", required=True)
    cssh_payload = combine_tag_payload(blob, records, "CSSH", required=True)
    cssp_payload = combine_tag_payload(blob, records, "CSSP", required=True)
    hcmp_payload = combine_tag_payload(blob, records, "HCMP", required=True)
    ucmp_payload = combine_tag_payload(blob, records, "UCMP", required=True)
    mtdh_payload = combine_tag_payload(blob, records, "MTDH", required=True)
    mtdd_payload = combine_tag_payload(blob, records, "MTDD", required=True)

    name_summary = _summarize_name(name_payload)
    css_summaries = {
        "CSSB": _summarize_css_table("CSSB", cssb_payload),
        "CSSH": _summarize_css_table("CSSH", cssh_payload),
        "CSSP": _summarize_css_table("CSSP", cssp_payload),
    }
    hcmp_summary = _summarize_hcmp(hcmp_payload)
    ucmp_summary = _summarize_ucmp(ucmp_payload)
    artt_summary = _summarize_artt(artt_payload)
    artt_indexed_sections = _summarize_artt_indexed_sections(blob, records)
    artt_summary["indexed_sections"] = artt_indexed_sections
    artt_summary["combined_payload_caveat"] = (
        "Legacy combined-payload ARTT analysis is retained for comparison, but flagged sections are now "
        "known to be raw LZ4-compressed bodies; use indexed_sections for decoded per-section tables."
    )
    token_tables_payload = artt_summary.pop("token_tables")
    fragment_table = next(
        table for table in token_tables_payload["tables"] if table["name"] == "fragment66"
    )
    direct_table = next(
        table for table in token_tables_payload["tables"] if table["name"] == "direct255"
    )
    mtdh_summary = _summarize_mtdh(
        mtdh_payload,
        fragment_table=fragment_table,
        direct_table=direct_table,
        cssh_summary=css_summaries["CSSH"],
        mtdd_payload=mtdd_payload,
    )
    mtdd_class_dispatch_probe = _summarize_mtdd_class_dispatch_probe(
        mtdh_payload,
        mtdd_payload,
        artd_payload,
        frames,
        corpus,
        fragment_table["records"],
        direct_table["records"],
        artt_summary=artt_summary,
        token_tables_payload=token_tables_payload,
    )
    artt_pre_direct_control_probe = mtdd_class_dispatch_probe.get("artt_pre_direct_control_probe", {})
    if artt_pre_direct_control_probe:
        artt_summary["pre_direct_control_probe"] = artt_pre_direct_control_probe
        token_tables_payload["pre_direct_control_probe"] = artt_pre_direct_control_probe

    arts_summary = _summarize_arts(blob=blob, records=records, dictionary_header=dictionary_header)
    artd_sequential_decode_probe = _summarize_artd_sequential_decode_probe(
        blob=blob,
        records=records,
        frames=frames,
        corpus=corpus,
        arts_summary=arts_summary,
    )
    fidelity_samples = _summarize_fidelity_sample_corpus(
        blob=blob,
        records=records,
        sample_entries=corpus,
    )
    header_driven_findings = _summarize_header_driven_findings(
        dictionary_header=dictionary_header,
        arts_summary=arts_summary,
        artt_indexed_sections=artt_indexed_sections,
    )
    report = {
        "input": source.name,
        "dictionary_id": dictionary_id,
        "status": "article-codec-analysis",
        "dictionary_header": dictionary_header,
        "artq": artq_header,
        "artd": {
            "size_bytes": len(artd_payload),
            "bit_length": len(artd_payload) * 8,
            "frame_count": len(frames),
        },
        "arts": arts_summary,
        "artd_sequential_decode_probe": artd_sequential_decode_probe,
        "fidelity_targets": {
            "canonical_output": "structured article IR / JSON tree",
            "inspection_output": "HTML-like inspection renderer",
            "derived_outputs": ["plain text", "DSL"],
        },
        "fidelity_sample_summary": {
            "status": fidelity_samples.get("status"),
            "sample_count": len(fidelity_samples.get("samples", [])),
            "global_control_kind_histogram": fidelity_samples.get("global_control_kind_histogram", {}),
            "global_meta_bucket_histogram": fidelity_samples.get("global_meta_bucket_histogram", {}),
            "global_semantic_node_histogram": fidelity_samples.get("global_semantic_node_histogram", {}),
            "css_ref_count": len((fidelity_samples.get("css_ref_catalog") or {}).get("refs", {})),
        },
        "name": name_summary,
        "css": css_summaries,
        "hcmp": hcmp_summary,
        "ucmp": ucmp_summary,
        "artt": artt_summary,
        "mtdh": mtdh_summary,
        "mtdd": _summarize_mtdd(mtdd_payload, mtdh_summary=mtdh_summary),
        "mtdd_class_dispatch_probe": mtdd_class_dispatch_probe,
        "codec_relationships": _summarize_codec_relationships(
            name_summary=name_summary,
            artt_summary=artt_summary,
            css_summaries=css_summaries,
            hcmp_summary=hcmp_summary,
            ucmp_summary=ucmp_summary,
            mtdh_summary=mtdh_summary,
            mtdd_class_dispatch_probe=mtdd_class_dispatch_probe,
        ),
        "header_driven_findings": header_driven_findings,
        "sample_entries": corpus,
    }
    token_tables_payload["pre_direct_label_mirror"] = artt_summary.get("pre_direct_label_mirror", {})
    token_tables_payload["pre_direct_ngram_inventory"] = artt_summary.get(
        "pre_direct_ngram_inventory", {}
    )
    token_tables_payload["indexed_sections"] = artt_indexed_sections
    token_tables_payload["header_driven_findings"] = header_driven_findings
    token_tables_payload["combined_payload_caveat"] = artt_summary["combined_payload_caveat"]
    token_tables_payload["artd_sequential_decode_probe"] = artd_sequential_decode_probe

    report_path = output_dir / "546C_article_codec_summary.json"
    token_tables_path = output_dir / "546C_artt_token_tables.json"
    fidelity_samples_path = output_dir / "546C_fidelity_samples.json"
    write_json_document(report_path, report)
    write_json_document(token_tables_path, token_tables_payload)
    write_json_document(fidelity_samples_path, fidelity_samples)
    print_written_paths([report_path, token_tables_path, fidelity_samples_path])
    return 0


def structured_json_line(payload: dict[str, object]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"
