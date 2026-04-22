from __future__ import annotations

import struct
from collections import defaultdict
from functools import lru_cache
from typing import Iterable

from .aliasing import ALIAS_MODE_FORMAT_FAITHFUL, AliasTermStats, select_export_aliases
from .container import combine_tag_payload, parse_inh_fields
from .shared import (
    DIRECT_TRE_PAIR_OFFSET,
    DIRECT_TRE_PAYLOAD_START,
    DIRECT_TRE_TOKEN_COUNT,
    EXPERIMENTAL_DIRECT_PACKED_TABLES,
    AbhExportEntry,
    DirectPackedTable,
    DirectoryRecord,
    PackedSample,
    SLD2Error,
    VariablePackedFamily,
    clean_h_body,
    normalize_a_headword,
    normalize_export_term,
    normalize_readable_word,
)


def parse_direct_token_table(payload: bytes) -> tuple[str, ...]:
    if len(payload) < DIRECT_TRE_PAYLOAD_START:
        raise SLD2Error("TRE payload is too short for the direct token table.")

    table = payload[DIRECT_TRE_PAYLOAD_START:]
    tokens: list[str] = []
    for token_index in range(DIRECT_TRE_TOKEN_COUNT):
        offset, length = struct.unpack_from(
            "<HH",
            payload,
            DIRECT_TRE_PAIR_OFFSET + token_index * 4,
        )
        start = offset * 2
        end = start + length * 2
        if end > len(table):
            raise SLD2Error(
                f"TRE token {token_index} extends past the payload "
                f"(start={start}, end={end}, table={len(table)})."
            )
        token = table[start:end].decode("utf-16le").replace("\x00", "")
        tokens.append(token)
    return tuple(tokens)


def parse_packed_start_offsets(payload: bytes) -> tuple[int, ...]:
    if len(payload) % 4:
        raise SLD2Error("SDT payload size is not a multiple of four bytes.")

    raw_values = struct.unpack(f"<{len(payload) // 4}I", payload)
    offsets: list[int] = []
    previous = -1
    for value in raw_values:
        if value < previous:
            break
        offsets.append(value)
        previous = value

    if not offsets:
        raise SLD2Error("No packed record offsets were found in the SDT payload.")
    return tuple(offsets)


def parse_lsb_fixed_value(payload: bytes, bit_offset: int, width: int) -> int:
    if width <= 0:
        raise SLD2Error("Packed bit width must be positive.")
    if bit_offset < 0 or bit_offset + width > len(payload) * 8:
        raise SLD2Error(
            f"Packed bit field is outside the payload (offset={bit_offset}, width={width})."
        )

    value = 0
    for bit_index in range(width):
        absolute_bit = bit_offset + bit_index
        value |= ((payload[absolute_bit // 8] >> (absolute_bit % 8)) & 1) << bit_index
    return value


def parse_lsb_fixed_values(
    payload: bytes,
    count: int,
    width: int,
    *,
    start_bit: int = 0,
) -> tuple[int, ...]:
    return tuple(
        parse_lsb_fixed_value(payload, start_bit + index * width, width)
        for index in range(count)
    )


def parse_variable_token_table(payload: bytes) -> tuple[tuple[int, ...], int, tuple[str, ...]]:
    if len(payload) < 32:
        raise SLD2Error("TRE payload is too short to contain a variable token table.")

    header = struct.unpack_from("<8I", payload)
    code_width = header[5]
    token_count = header[6]
    if code_width <= 0 or token_count <= 0:
        raise SLD2Error(
            f"Unsupported TRE header values (code_width={code_width}, token_count={token_count})."
        )

    pair_offset = 0x20
    token_data_offset = pair_offset + token_count * 4
    if len(payload) < token_data_offset:
        raise SLD2Error(
            f"TRE payload is shorter than the pair table "
            f"(need {token_data_offset} bytes, got {len(payload)})."
        )

    token_data = payload[token_data_offset:]
    tokens: list[str] = []
    for token_index in range(token_count):
        offset, length = struct.unpack_from("<HH", payload, pair_offset + token_index * 4)
        start = offset * 2
        end = start + length * 2
        if end > len(token_data):
            raise SLD2Error(
                f"TRE token {token_index} extends past the payload "
                f"(start={start}, end={end}, table={len(token_data)})."
            )
        tokens.append(token_data[start:end].decode("utf-16le").replace("\x00", ""))

    return header, code_width, tuple(tokens)


def parse_utf16_sample_table(payload: bytes, *, offset: int = 0) -> tuple[PackedSample, ...]:
    if len(payload) < offset + 4:
        raise SLD2Error("TST payload is too short to contain a sample table.")

    count = struct.unpack_from("<I", payload, offset)[0]
    position = offset + 4
    samples: list[PackedSample] = []

    for _ in range(count):
        if position + 8 > len(payload):
            raise SLD2Error("TST sample table ended unexpectedly inside a record header.")
        sample_index = struct.unpack_from("<I", payload, position)[0]
        position += 4
        node_id = struct.unpack_from("<H", payload, position)[0]
        position += 2
        code = struct.unpack_from("<H", payload, position)[0]
        position += 2

        chars: list[str] = []
        while True:
            if position + 2 > len(payload):
                raise SLD2Error("TST sample table ended unexpectedly inside a UTF-16 word.")
            codepoint = struct.unpack_from("<H", payload, position)[0]
            position += 2
            if codepoint == 0:
                break
            chars.append(chr(codepoint))

        samples.append(
            PackedSample(
                sample_index=sample_index,
                node_id=node_id,
                code=code,
                word=normalize_readable_word("".join(chars)),
            )
        )

    return tuple(samples)


def _decode_direct_packed_range(
    dat_payload: bytes,
    tokens: tuple[str, ...],
    start_bit: int,
    end_bit: int,
) -> str:
    if start_bit % 8 or end_bit % 8:
        raise SLD2Error(
            f"Packed DAT record is not byte-aligned (start={start_bit}, end={end_bit})."
        )
    if end_bit < start_bit or end_bit > len(dat_payload) * 8:
        raise SLD2Error(
            f"Packed DAT record extends past the DAT payload "
            f"(start={start_bit}, end={end_bit}, dat_bits={len(dat_payload) * 8})."
        )

    raw = dat_payload[start_bit // 8 : end_bit // 8]
    try:
        return "".join(tokens[byte] for byte in raw).replace("\x00", "")
    except IndexError as exc:
        raise SLD2Error("Packed DAT record uses a token index outside the TRE table.") from exc


def _decode_variable_packed_range(
    dat_payload: bytes,
    tokens: tuple[str, ...],
    start_bit: int,
    end_bit: int,
    code_width: int,
) -> str:
    if end_bit < start_bit or end_bit > len(dat_payload) * 8:
        raise SLD2Error(
            f"Packed DAT record extends past the DAT payload "
            f"(start={start_bit}, end={end_bit}, dat_bits={len(dat_payload) * 8})."
        )

    parts: list[str] = []
    bit_position = start_bit
    while bit_position + code_width <= end_bit:
        code = parse_lsb_fixed_value(dat_payload, bit_position, code_width)
        if code >= len(tokens):
            raise SLD2Error(
                f"Packed DAT record uses token {code}, but only {len(tokens)} tokens exist."
            )
        parts.append(tokens[code])
        bit_position += code_width

    return "".join(parts).replace("\x00", "")


def load_direct_packed_table(
    blob: bytes,
    records: Iterable[DirectoryRecord],
    *,
    prefix: str,
    label: str,
    sample_tag: str,
) -> DirectPackedTable:
    inh_fields = parse_inh_fields(combine_tag_payload(blob, records, f"{prefix}INH", required=True))
    entry_count = inh_fields[2]
    dat_payload = combine_tag_payload(blob, records, f"{prefix}DAT", required=True)
    start_offsets = parse_packed_start_offsets(combine_tag_payload(blob, records, f"{prefix}SDT", required=True))
    if len(start_offsets) != entry_count:
        raise SLD2Error(
            f"{prefix}SDT contains {len(start_offsets)} record starts, "
            f"but {prefix}INH declares {entry_count} entries."
        )
    if start_offsets[-1] > len(dat_payload) * 8:
        raise SLD2Error(
            f"{prefix}SDT points past the end of {prefix}DAT "
            f"({start_offsets[-1]} > {len(dat_payload) * 8})."
        )

    table = DirectPackedTable(
        prefix=prefix,
        label=label,
        entry_count=entry_count,
        dat_payload=dat_payload,
        start_offsets=start_offsets,
        tokens=parse_direct_token_table(combine_tag_payload(blob, records, f"{prefix}TRE", required=True)),
        checkpoint_samples=parse_utf16_sample_table(combine_tag_payload(blob, records, sample_tag, required=True)),
    )

    if any(sample.sample_index >= table.entry_count for sample in table.checkpoint_samples):
        raise SLD2Error(f"{sample_tag} contains a sample index outside the declared entry count.")
    return table


def load_variable_packed_family(
    blob: bytes,
    records: Iterable[DirectoryRecord],
    *,
    prefix: str,
    label: str,
) -> VariablePackedFamily:
    inh_fields = parse_inh_fields(combine_tag_payload(blob, records, f"{prefix}INH", required=True))
    entry_count = inh_fields[2]
    dat_payload = combine_tag_payload(blob, records, f"{prefix}DAT", required=True)
    start_offsets = parse_packed_start_offsets(combine_tag_payload(blob, records, f"{prefix}SDT", required=True))
    if len(start_offsets) != entry_count:
        raise SLD2Error(
            f"{prefix}SDT contains {len(start_offsets)} record starts, "
            f"but {prefix}INH declares {entry_count} entries."
        )
    if start_offsets[-1] > len(dat_payload) * 8:
        raise SLD2Error(
            f"{prefix}SDT points past the end of {prefix}DAT "
            f"({start_offsets[-1]} > {len(dat_payload) * 8})."
        )

    tre_header, code_width, tokens = parse_variable_token_table(
        combine_tag_payload(blob, records, f"{prefix}TRE", required=True)
    )
    return VariablePackedFamily(
        prefix=prefix,
        label=label,
        entry_count=entry_count,
        dat_payload=dat_payload,
        start_offsets=start_offsets,
        code_width=code_width,
        tokens=tokens,
        tre_header=tre_header,
    )


def decode_direct_packed_word(table: DirectPackedTable, index: int) -> str:
    if index < 0 or index >= table.entry_count:
        raise SLD2Error(f"Packed table index {index} is outside 0..{table.entry_count - 1}.")
    start_bit = table.start_offsets[index]
    end_bit = (
        table.start_offsets[index + 1]
        if index + 1 < table.entry_count
        else len(table.dat_payload) * 8
    )
    return _decode_direct_packed_range(table.dat_payload, table.tokens, start_bit, end_bit)


def iter_direct_packed_words(table: DirectPackedTable) -> Iterable[str]:
    final_bit = len(table.dat_payload) * 8
    for index, start_bit in enumerate(table.start_offsets):
        end_bit = table.start_offsets[index + 1] if index + 1 < table.entry_count else final_bit
        yield _decode_direct_packed_range(table.dat_payload, table.tokens, start_bit, end_bit)


def decode_variable_packed_word(table: VariablePackedFamily, index: int) -> str:
    if index < 0 or index >= table.entry_count:
        raise SLD2Error(f"Packed table index {index} is outside 0..{table.entry_count - 1}.")
    start_bit = table.start_offsets[index]
    end_bit = (
        table.start_offsets[index + 1]
        if index + 1 < table.entry_count
        else len(table.dat_payload) * 8
    )
    return _decode_variable_packed_range(
        table.dat_payload,
        table.tokens,
        start_bit,
        end_bit,
        table.code_width,
    )


def experimental_direct_warning(exact_matches: int, total_samples: int) -> str:
    if total_samples and exact_matches == total_samples:
        return (
            "Experimental direct DAT/TRE decode. All stored checkpoint samples match exactly, "
            "but non-checkpoint rows still need broader validation."
        )
    return (
        "Experimental direct DAT/TRE decode with incomplete checkpoint validation. "
        "Do not treat the full table as final."
    )


def iter_b_posting_rows(
    blob: bytes,
    records: Iterable[DirectoryRecord],
    b_count: int,
) -> Iterable[tuple[int, tuple[int, ...]]]:
    binc_payload = combine_tag_payload(blob, records, "BINC", required=True)
    if len(binc_payload) < b_count:
        raise SLD2Error(
            f"BINC contains only {len(binc_payload)} bytes, but BINH declares {b_count} rows."
        )
    bind_payload = combine_tag_payload(blob, records, "BIND", required=True)

    bit_position = 0
    for row_index, posting_count in enumerate(binc_payload[:b_count]):
        next_bit_position = bit_position + posting_count * 19
        if next_bit_position > len(bind_payload) * 8:
            raise SLD2Error(
                f"BIND posting stream overflowed at B row {row_index} "
                f"(need {next_bit_position} bits, have {len(bind_payload) * 8})."
            )
        refs = tuple(
            parse_lsb_fixed_value(bind_payload, bit_position + posting_index * 19, 19)
            for posting_index in range(posting_count)
        )
        yield row_index, refs
        bit_position = next_bit_position


def build_546c_abh_state(blob: bytes, records: Iterable[DirectoryRecord]) -> dict[str, object]:
    a_family = load_variable_packed_family(blob, records, prefix="A", label="Canonical headwords")
    b_family = load_variable_packed_family(blob, records, prefix="B", label="Headword index")
    h_family = load_variable_packed_family(blob, records, prefix="H", label="Gloss text")

    raw_search_terms_by_ref: defaultdict[int, set[str]] = defaultdict(set)
    refs_by_term: defaultdict[str, set[int]] = defaultdict(set)
    a_indexes_by_term: defaultdict[str, set[int]] = defaultdict(set)
    for b_index, refs in iter_b_posting_rows(blob, records, b_family.entry_count):
        term = normalize_export_term(decode_variable_packed_word(b_family, b_index))
        if not term:
            continue
        for ref in set(refs):
            raw_search_terms_by_ref[ref].add(term)
            refs_by_term[term].add(ref)
            a_indexes_by_term[term].add(ref // 2)

    h_refs = parse_lsb_fixed_values(
        combine_tag_payload(blob, records, "HIND", required=True),
        h_family.entry_count,
        19,
    )
    h_rows_by_ref: defaultdict[int, list[int]] = defaultdict(list)
    for h_index, ref in enumerate(h_refs):
        h_rows_by_ref[ref].append(h_index)

    term_stats_by_term = {
        term: AliasTermStats(ref_count=len(refs_by_term[term]), a_index_count=len(a_indexes_by_term[term]))
        for term in refs_by_term
    }

    b_refs = set(raw_search_terms_by_ref)
    h_ref_set = set(h_rows_by_ref)
    return {
        "a_family": a_family,
        "b_family": b_family,
        "h_family": h_family,
        "raw_search_terms_by_ref": raw_search_terms_by_ref,
        "term_stats_by_term": term_stats_by_term,
        "h_rows_by_ref": h_rows_by_ref,
        "all_refs": tuple(sorted(b_refs | h_ref_set)),
        "b_unique_ref_count": len(b_refs),
        "h_unique_ref_count": len(h_ref_set),
        "overlap_ref_count": len(b_refs & h_ref_set),
        "missing_h_ref_count": len(b_refs - h_ref_set),
    }


def iter_546c_export_entries(
    blob: bytes,
    records: Iterable[DirectoryRecord],
    *,
    alias_mode: str = ALIAS_MODE_FORMAT_FAITHFUL,
) -> tuple[dict[str, object], Iterable[AbhExportEntry]]:
    state = build_546c_abh_state(blob, records)
    a_family = state["a_family"]
    h_family = state["h_family"]
    raw_search_terms_by_ref = state["raw_search_terms_by_ref"]
    term_stats_by_term = state["term_stats_by_term"]
    h_rows_by_ref = state["h_rows_by_ref"]

    @lru_cache(maxsize=None)
    def decode_a(index: int) -> str:
        return normalize_a_headword(decode_variable_packed_word(a_family, index))

    @lru_cache(maxsize=None)
    def decode_h(index: int) -> str:
        return decode_variable_packed_word(h_family, index)

    def generate() -> Iterable[AbhExportEntry]:
        for ref in state["all_refs"]:
            a_index = ref // 2
            headword = decode_a(a_index)
            selection = select_export_aliases(
                headword,
                sorted(raw_search_terms_by_ref.get(ref, set())),
                term_stats_by_term,
                alias_mode=alias_mode,
            )
            aliases = list(selection.export_aliases)
            senses: list[str] = []
            for h_index in h_rows_by_ref.get(ref, []):
                body = clean_h_body(decode_h(h_index), headword)
                if body and body not in senses:
                    senses.append(body)

            raw_search_terms = list(selection.raw_search_terms)
            rejected_search_terms = list(selection.rejected_search_terms)
            resolved_headword = headword or (
                aliases[0] if aliases else (raw_search_terms[0] if raw_search_terms else f"ref-{ref}")
            )
            if resolved_headword in aliases:
                aliases.remove(resolved_headword)
            if resolved_headword in raw_search_terms:
                raw_search_terms.remove(resolved_headword)
            if resolved_headword in rejected_search_terms:
                rejected_search_terms.remove(resolved_headword)

            yield AbhExportEntry(
                ref=ref,
                a_index=a_index,
                headword=resolved_headword,
                aliases=tuple(aliases),
                raw_search_terms=tuple(raw_search_terms),
                rejected_search_terms=tuple(rejected_search_terms),
                alias_selection_mode=alias_mode,
                senses=tuple(senses),
                status="ok" if senses else "missing_H",
            )

    return state, generate()


def collect_experimental_direct_tables(
    blob: bytes,
    records: Iterable[DirectoryRecord],
    dictionary_id: str,
) -> list[dict[str, object]]:
    layouts = EXPERIMENTAL_DIRECT_PACKED_TABLES.get(dictionary_id, ())
    tables: list[dict[str, object]] = []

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
        tables.append(
            {
                "prefix": table.prefix,
                "label": table.label,
                "entry_count": table.entry_count,
                "checkpoint_sample_count": len(table.checkpoint_samples),
                "checkpoint_exact_match_count": exact_matches,
                "checkpoint_words": [sample.word for sample in table.checkpoint_samples[:8]],
                "warning": experimental_direct_warning(exact_matches, len(table.checkpoint_samples)),
            }
        )
    return tables
