from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .shared import SLD2Error, dedupe_preserving_order

ALIAS_MODE_FORMAT_FAITHFUL = "format-faithful"
ALIAS_MODE_LEGACY = "legacy"
SUPPORTED_ALIAS_MODES = (ALIAS_MODE_FORMAT_FAITHFUL, ALIAS_MODE_LEGACY)

_EDGE_SENSITIVE_MARKERS = frozenset({"-", "'", "’"})
_IGNORED_COMPARE_CHARS = frozenset({" ", ".", "-", "'", "’"})


@dataclass(frozen=True)
class AliasTermStats:
    ref_count: int
    a_index_count: int


@dataclass(frozen=True)
class AliasSelectionResult:
    export_aliases: tuple[str, ...]
    raw_search_terms: tuple[str, ...]
    rejected_search_terms: tuple[str, ...]


def normalize_alias_mode(alias_mode: str) -> str:
    if alias_mode not in SUPPORTED_ALIAS_MODES:
        raise SLD2Error(
            f"Unsupported alias mode {alias_mode!r}. Expected one of: {', '.join(SUPPORTED_ALIAS_MODES)}."
        )
    return alias_mode


def _edge_marker_signature(text: str) -> tuple[str, str]:
    stripped = text.strip()
    if not stripped:
        return ("", "")
    leading = stripped[0] if stripped[0] in _EDGE_SENSITIVE_MARKERS else ""
    trailing = stripped[-1] if stripped[-1] in _EDGE_SENSITIVE_MARKERS else ""
    return (leading, trailing)


def _compare_key(text: str) -> str | None:
    chars: list[str] = []
    for char in text.casefold():
        if char.isalnum():
            chars.append(char)
        elif char in _IGNORED_COMPARE_CHARS:
            continue
        else:
            return None
    return "".join(chars)


def _is_format_faithful_alias(
    headword: str,
    term: str,
    *,
    term_stats: AliasTermStats | None,
) -> bool:
    if not term or term == headword:
        return False
    if len(term) == 1:
        return False
    if term_stats is None or term_stats.a_index_count != 1:
        return False
    if _edge_marker_signature(term) != _edge_marker_signature(headword):
        return False

    headword_key = _compare_key(headword)
    term_key = _compare_key(term)
    if not headword_key or not term_key:
        return False
    if headword_key != term_key:
        return False
    if len(term_key) < 2:
        return False
    return True


def select_export_aliases(
    headword: str,
    raw_search_terms: Iterable[str],
    term_stats_by_term: Mapping[str, AliasTermStats],
    *,
    alias_mode: str = ALIAS_MODE_FORMAT_FAITHFUL,
) -> AliasSelectionResult:
    alias_mode = normalize_alias_mode(alias_mode)
    deduped_raw_terms = tuple(
        dedupe_preserving_order(term for term in raw_search_terms if term and term != headword)
    )
    if alias_mode == ALIAS_MODE_LEGACY:
        return AliasSelectionResult(
            export_aliases=deduped_raw_terms,
            raw_search_terms=deduped_raw_terms,
            rejected_search_terms=(),
        )

    export_aliases: list[str] = []
    rejected_search_terms: list[str] = []
    for term in deduped_raw_terms:
        if _is_format_faithful_alias(headword, term, term_stats=term_stats_by_term.get(term)):
            export_aliases.append(term)
        else:
            rejected_search_terms.append(term)

    return AliasSelectionResult(
        export_aliases=tuple(export_aliases),
        raw_search_terms=deduped_raw_terms,
        rejected_search_terms=tuple(rejected_search_terms),
    )
