from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterable

from .shared import (
    MAGIC,
    SEARCH_LIMIT,
    TAG_RE,
    UTF16_ASCII_RE,
    DirectoryCluster,
    DirectoryRecord,
    SLD2Error,
    dedupe_preserving_order,
)


def _decode_ascii(value: bytes) -> str:
    return value.decode("ascii", errors="replace")


def _parse_record(
    blob: bytes,
    offset: int,
    cluster_index: int,
) -> DirectoryRecord:
    tag = _decode_ascii(blob[offset : offset + 4])
    index, raw_size, pointer = struct.unpack_from("<III", blob, offset + 4)
    size = raw_size & 0x7FFFFFFF
    return DirectoryRecord(
        cluster_index=cluster_index,
        record_offset=offset,
        tag=tag,
        index=index,
        raw_size=raw_size,
        size=size,
        flagged=bool(raw_size & 0x80000000),
        pointer=pointer,
    )


def _is_plausible_record(blob: bytes, offset: int, file_size: int) -> bool:
    if offset + 16 > len(blob):
        return False
    tag = blob[offset : offset + 4]
    if TAG_RE.match(tag) is None:
        return False
    _, raw_size, pointer = struct.unpack_from("<III", blob, offset + 4)
    size = raw_size & 0x7FFFFFFF
    if size <= 0 or size > file_size:
        return False
    if pointer < 0 or pointer + size > file_size:
        return False
    return True


def scan_directory_clusters(blob: bytes, search_limit: int = SEARCH_LIMIT) -> list[DirectoryCluster]:
    limit = min(len(blob), search_limit)
    clusters: list[DirectoryCluster] = []
    offset = 0
    cluster_index = 0

    while offset + 16 <= limit:
        if not _is_plausible_record(blob, offset, len(blob)):
            offset += 16
            continue

        start = offset
        records: list[DirectoryRecord] = []
        while offset + 16 <= limit and _is_plausible_record(blob, offset, len(blob)):
            records.append(_parse_record(blob, offset, cluster_index))
            offset += 16

        if len(records) >= 3:
            clusters.append(
                DirectoryCluster(
                    cluster_index=cluster_index,
                    start=start,
                    end=offset,
                    records=tuple(records),
                )
            )
            cluster_index += 1
        else:
            offset = start + 16

    return clusters


def dedupe_records(clusters: Iterable[DirectoryCluster]) -> list[DirectoryRecord]:
    seen: set[tuple[str, int, int, int]] = set()
    records: list[DirectoryRecord] = []
    for cluster in clusters:
        for record in cluster.records:
            key = (record.tag, record.index, record.pointer, record.size)
            if key in seen:
                continue
            seen.add(key)
            records.append(record)
    return records


def section_payload(blob: bytes, record: DirectoryRecord) -> bytes:
    return blob[record.pointer : record.pointer + record.size]


def _decode_lz4_block(payload: bytes, expected_size: int) -> bytes:
    source_index = 0
    output = bytearray()

    while source_index < len(payload):
        token = payload[source_index]
        source_index += 1

        literal_length = token >> 4
        if literal_length == 15:
            while True:
                if source_index >= len(payload):
                    raise SLD2Error("Truncated LZ4 literal-length stream.")
                length_byte = payload[source_index]
                source_index += 1
                literal_length += length_byte
                if length_byte != 255:
                    break

        literal_end = source_index + literal_length
        if literal_end > len(payload):
            raise SLD2Error("Truncated LZ4 literal payload.")
        output.extend(payload[source_index:literal_end])
        source_index = literal_end

        if source_index >= len(payload):
            break

        if source_index + 2 > len(payload):
            raise SLD2Error("Truncated LZ4 match offset.")
        match_offset = payload[source_index] | (payload[source_index + 1] << 8)
        source_index += 2
        if match_offset == 0 or match_offset > len(output):
            raise SLD2Error("Invalid LZ4 match offset.")

        match_length = (token & 0x0F) + 4
        if (token & 0x0F) == 15:
            while True:
                if source_index >= len(payload):
                    raise SLD2Error("Truncated LZ4 match-length stream.")
                length_byte = payload[source_index]
                source_index += 1
                match_length += length_byte
                if length_byte != 255:
                    break

        match_start = len(output) - match_offset
        for index in range(match_length):
            output.append(output[match_start + index])

    if len(output) != expected_size:
        raise SLD2Error(
            f"LZ4 block decompressed to {len(output)} bytes, expected {expected_size} bytes."
        )
    return bytes(output)


def decoded_section_payload(blob: bytes, record: DirectoryRecord) -> bytes:
    payload = section_payload(blob, record)
    if not record.flagged:
        return payload

    wrapper = parse_compressed_resource_header(payload)
    if wrapper is None:
        raise SLD2Error(f"{record.tag}[{record.index}] is flagged but missing a wrapper header.")

    body = payload[8:]
    compression_type = int(wrapper["compression_type"])
    if compression_type == 1:
        return _decode_lz4_block(body, int(wrapper["uncompressed_size"]))

    raise SLD2Error(
        f"Unsupported container compression type {compression_type} in {record.tag}[{record.index}]."
    )


def extract_utf16_ascii_runs(blob: bytes) -> list[str]:
    values: list[str] = []
    for match in UTF16_ASCII_RE.finditer(blob):
        try:
            values.append(match.group().decode("utf-16le"))
        except UnicodeDecodeError:
            continue
    return dedupe_preserving_order(value.strip() for value in values if value.strip())


def extract_loose_utf16_ascii_runs(blob: bytes, min_chars: int = 4) -> list[str]:
    results: list[str] = []
    current: list[str] = []
    noise_budget = 0
    index = 0

    while index + 1 < len(blob):
        byte = blob[index]
        next_byte = blob[index + 1]
        if 32 <= byte <= 126 and next_byte == 0:
            current.append(chr(byte))
            noise_budget = 0
            index += 2
            continue

        if current:
            noise_budget += 1
            if noise_budget <= 6:
                index += 1
                continue
            candidate = "".join(current).strip()
            if len(candidate) >= min_chars:
                results.append(candidate)
            current = []
            noise_budget = 0

        index += 1

    candidate = "".join(current).strip()
    if len(candidate) >= min_chars:
        results.append(candidate)
    return dedupe_preserving_order(results)


def records_for_tag(records: Iterable[DirectoryRecord], tag: str) -> list[DirectoryRecord]:
    return sorted((record for record in records if record.tag == tag), key=lambda item: (item.index, item.pointer))


def combine_tag_payload(
    blob: bytes,
    records: Iterable[DirectoryRecord],
    tag: str,
    *,
    required: bool = False,
    decode: bool = False,
) -> bytes:
    matches = records_for_tag(records, tag)
    if not matches:
        if required:
            raise SLD2Error(f"Missing required {tag} section.")
        return b""
    payload_reader = decoded_section_payload if decode else section_payload
    return b"".join(payload_reader(blob, record) for record in matches)


def decode_u32_printable(value: int) -> str:
    raw = value.to_bytes(4, "little", signed=False)
    if all(32 <= byte < 127 for byte in raw):
        return _decode_ascii(raw)
    return ""


def parse_container_header(blob: bytes) -> dict[str, object]:
    if len(blob) < 52:
        return {}

    (
        _signature,
        header_size,
        version,
        crc,
        file_size,
        dict_id,
        resource_count,
        resource_record_size,
        database_type,
        is_resource_table_sorted,
        base_property_count,
        is_in_app,
    ) = struct.unpack_from("<12I", blob)
    has_resource_names, has_compressed_resources, _pad0 = struct.unpack_from("<BBH", blob, 48)

    return {
        "magic": blob[:4].decode("ascii", errors="replace"),
        "header_size": header_size,
        "version": version,
        "crc": crc,
        "file_size": file_size,
        "dict_id": dict_id,
        "dict_id_ascii": decode_u32_printable(dict_id),
        "resource_count": resource_count,
        "resource_record_size": resource_record_size,
        "database_type": database_type,
        "is_resource_table_sorted": bool(is_resource_table_sorted),
        "base_property_count": base_property_count,
        "is_in_app": bool(is_in_app),
        "has_resource_names": bool(has_resource_names),
        "has_compressed_resources": bool(has_compressed_resources),
    }


def parse_compressed_resource_header(payload: bytes) -> dict[str, int] | None:
    if len(payload) < 8:
        return None
    compression_type, pad0, uncompressed_size = struct.unpack_from("<HHI", payload)
    return {
        "compression_type": compression_type,
        "pad0": pad0,
        "uncompressed_size": uncompressed_size,
    }


def parse_dictionary_header(
    blob: bytes,
    records: Iterable[DirectoryRecord],
) -> dict[str, object]:
    head_records = records_for_tag(records, "HEAD")
    if not head_records:
        return {}

    payload = section_payload(blob, head_records[0])
    if len(payload) < 152:
        return {}

    field_names = (
        "HeaderSize",
        "Version",
        "LanguageCodeFrom",
        "LanguageCodeTo",
        "HASH",
        "DictID",
        "MarketingTotalWordsCount",
        "NumberOfLists",
        "articlesDataType",
        "articlesQAType",
        "articlesTreeType",
        "articlesStyleType",
        "NumberOfArticles",
        "ArticlesCompressionMethod",
        "WordtypeSize",
        "ArticlesBufferSize",
        "NumberOfStyles",
        "NumberOfStringsLanguages",
        "NumberOfLanguageSymbolsTable",
        "DictionaryFeatures",
        "ImageSourceType",
        "SoundSourceType",
        "TotalPictureCount",
        "TotalSoundCount",
        "NumberOfLanguageDelimitersSymbolsTable",
        "TotalVideoCount",
        "VideoSourceType",
        "SceneSourceType",
        "TotalSceneCount",
        "MeshSourceType",
        "TotalMeshCount",
        "MaterialSourceType",
        "TotalMaterialCount",
    )
    values = dict(zip(field_names, struct.unpack_from("<" + "I" * len(field_names), payload)))
    flags_offset = 4 * len(field_names)
    has_morphology_data, has_packed_styles, _pad0 = struct.unpack_from("<BBH", payload, flags_offset)
    has_switch_thematics, unused_0, unused_1, total_abstract_item_count = struct.unpack_from(
        "<4I",
        payload,
        flags_offset + 4,
    )

    return {
        "record_index": head_records[0].index,
        "size_bytes": len(payload),
        "header_size": values["HeaderSize"],
        "version": values["Version"],
        "language_code_from": values["LanguageCodeFrom"],
        "language_code_from_ascii": decode_u32_printable(values["LanguageCodeFrom"]),
        "language_code_to": values["LanguageCodeTo"],
        "language_code_to_ascii": decode_u32_printable(values["LanguageCodeTo"]),
        "hash": values["HASH"],
        "dict_id": values["DictID"],
        "dict_id_ascii": decode_u32_printable(values["DictID"]),
        "marketing_total_words_count": values["MarketingTotalWordsCount"],
        "number_of_lists": values["NumberOfLists"],
        "articles_data_type": values["articlesDataType"],
        "articles_data_tag": decode_u32_printable(values["articlesDataType"]),
        "articles_qa_type": values["articlesQAType"],
        "articles_qa_tag": decode_u32_printable(values["articlesQAType"]),
        "articles_tree_type": values["articlesTreeType"],
        "articles_tree_tag": decode_u32_printable(values["articlesTreeType"]),
        "articles_style_type": values["articlesStyleType"],
        "articles_style_tag": decode_u32_printable(values["articlesStyleType"]),
        "number_of_articles": values["NumberOfArticles"],
        "articles_compression_method": values["ArticlesCompressionMethod"],
        "wordtype_size": values["WordtypeSize"],
        "articles_buffer_size": values["ArticlesBufferSize"],
        "number_of_styles": values["NumberOfStyles"],
        "number_of_strings_languages": values["NumberOfStringsLanguages"],
        "number_of_language_symbols_table": values["NumberOfLanguageSymbolsTable"],
        "dictionary_features": values["DictionaryFeatures"],
        "has_morphology_data": bool(has_morphology_data),
        "has_packed_styles": bool(has_packed_styles),
        "has_switch_thematics": bool(has_switch_thematics),
        "unused": [unused_0, unused_1],
        "total_abstract_item_count": total_abstract_item_count,
    }


def parse_inh_fields(payload: bytes) -> tuple[int, ...]:
    if len(payload) < 32:
        raise SLD2Error("INH payload is shorter than 32 bytes.")
    return struct.unpack_from("<8I", payload)


def extract_dictionary_id(blob: bytes) -> str:
    if len(blob) < 0x18:
        return ""
    chunk = blob[0x14:0x18]
    if all(32 <= byte < 127 for byte in chunk):
        return _decode_ascii(chunk)
    return ""


def extract_directory_record_count(blob: bytes) -> int:
    if len(blob) < 0x1C:
        return 0
    return struct.unpack_from("<I", blob, 0x18)[0]


def parse_directory_from_header(blob: bytes) -> list[DirectoryCluster]:
    record_count = extract_directory_record_count(blob)
    if record_count <= 0:
        return scan_directory_clusters(blob)

    start = 0x80
    end = start + record_count * 16
    if end > len(blob):
        return scan_directory_clusters(blob)

    records: list[DirectoryRecord] = []
    for offset in range(start, end, 16):
        if not _is_plausible_record(blob, offset, len(blob)):
            return scan_directory_clusters(blob)
        records.append(_parse_record(blob, offset, 0))

    return [
        DirectoryCluster(
            cluster_index=0,
            start=start,
            end=end,
            records=tuple(records),
        )
    ]


def load_dictionary(path: Path) -> tuple[bytes, list[DirectoryCluster], list[DirectoryRecord], str]:
    blob = path.read_bytes()
    if not blob.startswith(MAGIC):
        raise SLD2Error(f"{path} is not an SLD2 dictionary (missing {MAGIC!r} magic).")

    clusters = parse_directory_from_header(blob)
    records = dedupe_records(clusters)
    dictionary_id = extract_dictionary_id(blob)
    return blob, clusters, records, dictionary_id
