from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

MAGIC = b"SLD2"
SEARCH_LIMIT = 0x10000
TAG_RE = re.compile(rb"^[A-Z]{4}$")
UTF16_ASCII_RE = re.compile(rb"(?:[\t\x20-\x7e\xa0-\xff]\x00){4,}")
FTS_TRAILER_RE = re.compile(r"\s*fts-\d+\s*$")
MISSING_H_DSL_PLACEHOLDER = (
    "No H-layer gloss is available for this entry in the current first-pass export."
)
DIRECT_TRE_PAIR_OFFSET = 0x20
DIRECT_TRE_TOKEN_COUNT = 255
DIRECT_TRE_PAYLOAD_START = DIRECT_TRE_PAIR_OFFSET + DIRECT_TRE_TOKEN_COUNT * 4

KNOWN_PROFILES = {
    "55AC": {
        "friendly_name": "Dutch morphology companion",
        "normalized_title": "Dutch morphology resource",
        "description": (
            "Contains Dutch morphology resources named BaseWordForm and "
            "InflectionAll."
        ),
        "table_labels": {
            "ATST": "BaseWordForm checkpoint samples",
            "BTST": "InflectionAll checkpoint samples",
        },
        "inh_labels": {
            "AINH": "BaseWordForm",
            "BINH": "InflectionAll",
        },
    },
    "546C": {
        "friendly_name": "Dutch main dictionary",
        "normalized_title": "Van Dale Groot woordenboek Nederlands",
        "description": (
            "Appears to be the main Dutch dictionary database, with metadata "
            "fragments matching Van Dale Groot woordenboek Nederlands."
        ),
        "table_labels": {
            "ATST": "ATST readable table",
            "BTST": "BTST readable table",
            "CTST": "CTST readable table",
            "DTST": "DTST readable table",
            "ETST": "ETST readable table",
            "FTST": "FTST readable table",
            "GTST": "GTST readable table",
            "HTST": "HTST readable table",
            "ITST": "ITST readable table",
        },
        "inh_labels": {
            "AINH": "A resource",
            "BINH": "B resource",
            "CINH": "C resource",
            "DINH": "D resource",
            "EINH": "E resource",
            "FINH": "F resource",
            "GINH": "G resource",
            "HINH": "H resource",
            "IINH": "I resource",
        },
    },
}

EXPERIMENTAL_DIRECT_PACKED_TABLES = {
    "55AC": (
        {"prefix": "A", "label": "BaseWordForm", "sample_tag": "ATST"},
        {"prefix": "B", "label": "InflectionAll", "sample_tag": "BTST"},
    ),
}


@dataclass(frozen=True)
class DirectoryRecord:
    cluster_index: int
    record_offset: int
    tag: str
    index: int
    raw_size: int
    size: int
    flagged: bool
    pointer: int


@dataclass(frozen=True)
class DirectoryCluster:
    cluster_index: int
    start: int
    end: int
    records: tuple[DirectoryRecord, ...]


@dataclass(frozen=True)
class PackedSample:
    sample_index: int
    node_id: int
    code: int
    word: str


@dataclass(frozen=True)
class DirectPackedTable:
    prefix: str
    label: str
    entry_count: int
    dat_payload: bytes
    start_offsets: tuple[int, ...]
    tokens: tuple[str, ...]
    checkpoint_samples: tuple[PackedSample, ...]


@dataclass(frozen=True)
class VariablePackedFamily:
    prefix: str
    label: str
    entry_count: int
    dat_payload: bytes
    start_offsets: tuple[int, ...]
    code_width: int
    tokens: tuple[str, ...]
    tre_header: tuple[int, ...]


@dataclass(frozen=True)
class AbhExportEntry:
    ref: int
    a_index: int
    headword: str
    aliases: tuple[str, ...]
    raw_search_terms: tuple[str, ...]
    rejected_search_terms: tuple[str, ...]
    alias_selection_mode: str
    senses: tuple[str, ...]
    status: str

    def to_json(self) -> dict[str, object]:
        return {
            "ref": self.ref,
            "a_index": self.a_index,
            "headword": self.headword,
            "aliases": list(self.aliases),
            "export_aliases": list(self.aliases),
            "raw_search_terms": list(self.raw_search_terms),
            "rejected_search_terms": list(self.rejected_search_terms),
            "alias_selection_mode": self.alias_selection_mode,
            "senses": list(self.senses),
            "status": self.status,
        }


@dataclass(frozen=True)
class ArtdExportEntry:
    a_index: int
    headword: str
    aliases: tuple[str, ...]
    raw_search_terms: tuple[str, ...]
    rejected_search_terms: tuple[str, ...]
    alias_selection_mode: str
    legacy_refs: tuple[int, ...]
    h_preview_senses: tuple[str, ...]
    article_text: str
    article_start_bit: int
    article_end_bit: int
    wordtype_count: int
    block_count: int
    status: str

    def to_json(self) -> dict[str, object]:
        return {
            "a_index": self.a_index,
            "headword": self.headword,
            "aliases": list(self.aliases),
            "export_aliases": list(self.aliases),
            "raw_search_terms": list(self.raw_search_terms),
            "rejected_search_terms": list(self.rejected_search_terms),
            "alias_selection_mode": self.alias_selection_mode,
            "legacy_refs": list(self.legacy_refs),
            "h_preview_senses": list(self.h_preview_senses),
            "article_text": self.article_text,
            "article_start_bit": self.article_start_bit,
            "article_end_bit": self.article_end_bit,
            "wordtype_count": self.wordtype_count,
            "block_count": self.block_count,
            "status": self.status,
        }

    def to_structured_json(
        self,
        *,
        article_tree: dict[str, object],
        semantic_node_count: int | None = None,
        unresolved_node_count: int | None = None,
    ) -> dict[str, object]:
        payload = self.to_json()
        if semantic_node_count is not None:
            payload["semantic_node_count"] = semantic_node_count
        if unresolved_node_count is not None:
            payload["unresolved_node_count"] = unresolved_node_count
        payload["article_tree"] = article_tree
        return payload


class SLD2Error(RuntimeError):
    """Raised when a file is not a supported SLD2 dictionary."""


def dedupe_preserving_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def normalize_readable_word(word: str) -> str:
    text = word.strip()
    if len(text) > 1 and text[0] in {"@", "!"} and text[1].isalnum():
        text = text[1:]
    return text


def normalize_export_term(raw: str) -> str:
    return raw.replace("\x00", "").strip()


def sanitize_preview_text(text: str) -> str:
    sanitized: list[str] = []
    for char in text:
        codepoint = ord(char)
        if codepoint == 0:
            sanitized.append("␀")
        elif codepoint < 32:
            sanitized.append(f"\\x{codepoint:02x}")
        else:
            sanitized.append(char)
    return "".join(sanitized)


def sanitize_preview_token(token: str, *, reserved_token: str | None = None) -> str:
    if reserved_token is not None and token == reserved_token:
        return token
    return sanitize_preview_text(token)


def normalize_a_headword(raw: str) -> str:
    text = normalize_export_term(raw)
    for marker in ("❄❄", "❄"):
        if marker in text:
            return text.split(marker, 1)[0].strip()
    if len(text) % 2 == 0 and text[: len(text) // 2] == text[len(text) // 2 :]:
        return text[: len(text) // 2].strip()
    return text


def clean_h_body(raw_h: str, headword: str) -> str:
    text = FTS_TRAILER_RE.sub("", normalize_export_term(raw_h)).strip()
    if headword and text.startswith(headword):
        text = text[len(headword) :].lstrip(" :-\t")
    return text.strip()


def sanitize_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("._") or "output"


def write_json_document(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def print_written_paths(paths: Iterable[Path]) -> None:
    for path in paths:
        print(f"Wrote {path}")


def escape_dsl_literal(text: str, special_chars: str) -> str:
    escaped: list[str] = []
    for char in text:
        if char in special_chars:
            escaped.append("\\")
        escaped.append(char)
    return "".join(escaped)


def escape_dsl_key(text: str) -> str:
    return escape_dsl_literal(text, "\\(){}[]~<>")


def escape_dsl_article_text(text: str) -> str:
    return escape_dsl_literal(text, "\\[]~<>")
