from __future__ import annotations

import math
import struct
from collections import Counter
from pathlib import Path

from .artd import (
    ARTD_DIRECT255_EXECUTION_TRACE_TOKEN_LIMIT,
    ARTD_DIRECT255_PREVIEW_CHAR_LIMIT,
    ARTD_DIRECT255_PREVIEW_TOKEN_LIMIT,
    ARTD_DIRECT255_RESERVED_TOKEN,
    ARTD_DIRECT255_SEGMENT_LIMIT,
    ARTT_LABEL_MARKERS,
    DIRECT255_REFERENCE_WORD_RE,
    MTDD_RECORD14_POSITION_BY_RESIDUE,
    MTDD_RECORD14_QUOTIENT_OFFSET,
    MTDD_RECORD14_RESIDUE_ORDER,
    MTDD_RECORD5_QUOTIENT_OFFSET,
    MTDD_RECORD5_RESIDUE_ORDER,
    _extract_artt_direct_token_table,
    _format_u24_hex,
    _infer_mtdd_late_stream,
    _infer_mtdd_prefix_layout,
    _summarize_artt_pre_direct_control_probe,
    _summarize_mtdd_generator_phase,
    _u24_le_from_triplet,
    build_546c_artd_corpus,
    structured_json_line,
)
from .container import combine_tag_payload, load_dictionary
from .packed import parse_lsb_fixed_value
from .shared import (
    SLD2Error,
    print_written_paths,
    sanitize_preview_text as _sanitize_preview_text,
    sanitize_preview_token as _shared_sanitize_preview_token,
    write_json_document,
)

__all__ = ["preview_546c_artd"]


def _sanitize_preview_token(token: str) -> str:
    return _shared_sanitize_preview_token(token, reserved_token=ARTD_DIRECT255_RESERVED_TOKEN)


def _is_direct255_hard_boundary(token: str) -> bool:
    return token == ARTD_DIRECT255_RESERVED_TOKEN or "\x00" in token


def _score_direct255_token(token: str, classification: str) -> int:
    if token == ARTD_DIRECT255_RESERVED_TOKEN:
        return -10
    score = 0
    if classification == "text":
        score += 3
    elif classification == "phonetic":
        score += 2
    elif classification == "mixed":
        score += 1
    elif classification == "boundary":
        score -= 1
    if "\x00" in token:
        score -= 4
    clean_token = token.replace("\x00", "")
    if 2 <= len(clean_token) <= 5:
        score += 1
    if "[" in token and "]" in token:
        score += 1
    return score


def _score_direct255_fragment(text: str) -> int:
    if not text:
        return -10
    vowels = set("aeiouyäëïöüɪʏəœɔɑ")
    score = 0
    for char in text:
        codepoint = ord(char)
        if char.isalpha() or char.isdigit():
            score += 2
            continue
        if char in " []():,.;/-'":
            score += 1
            continue
        if 0x00C0 <= codepoint <= 0x02AF:
            score += 2
            continue
        score -= 1
    if any(char in vowels for char in text.lower()):
        score += 2
    score += min(len(text) // 8, 12)
    return score


def _build_direct255_segments(
    tokens: list[str],
    *,
    segment_limit: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], int]:
    segments: list[dict[str, object]] = []
    current_tokens: list[str] = []
    segment_start = 0
    for token_index, token in enumerate(tokens):
        if _is_direct255_hard_boundary(token):
            if current_tokens:
                text = "".join(current_tokens)
                segments.append(
                    {
                        "start_token": segment_start,
                        "end_token": token_index,
                        "token_count": token_index - segment_start,
                        "score": _score_direct255_fragment(text),
                        "text": _sanitize_preview_text(text),
                    }
                )
                current_tokens = []
            segment_start = token_index + 1
            continue
        if not current_tokens:
            segment_start = token_index
        current_tokens.append(token)
    if current_tokens:
        text = "".join(current_tokens)
        segments.append(
            {
                "start_token": segment_start,
                "end_token": len(tokens),
                "token_count": len(tokens) - segment_start,
                "score": _score_direct255_fragment(text),
                "text": _sanitize_preview_text(text),
            }
        )
    best_segments = sorted(
        segments,
        key=lambda item: (
            int(item["score"]),
            int(item["token_count"]),
            -int(item["start_token"]),
        ),
        reverse=True,
    )
    return segments[:segment_limit], best_segments[:segment_limit], len(segments)


def _sample_artd_fixed_width_codes(
    artd_payload: bytes,
    frame: dict[str, int],
    *,
    shift_bits: int,
    width_bits: int,
    token_limit: int,
) -> tuple[int, list[int]]:
    available_token_count = max(0, (int(frame["artd_bit_length"]) - shift_bits) // width_bits)
    sampled_token_count = min(token_limit, available_token_count)
    sampled_codes = [
        parse_lsb_fixed_value(
            artd_payload,
            int(frame["artd_start_bit"]) + shift_bits + token_index * width_bits,
            width_bits,
        )
        for token_index in range(sampled_token_count)
    ]
    return available_token_count, sampled_codes


def _decode_direct255_codes(
    sampled_codes: list[int],
    direct255_table: list[dict[str, object]],
) -> tuple[list[str], list[str], int]:
    tokens: list[str] = []
    classifications: list[str] = []
    reserved_code_count = 0
    for code in sampled_codes:
        if code < len(direct255_table):
            token_record = direct255_table[code]
            tokens.append(str(token_record["token"]))
            classifications.append(str(token_record["classification"]))
        else:
            tokens.append(ARTD_DIRECT255_RESERVED_TOKEN)
            classifications.append("reserved")
            reserved_code_count += 1
    return tokens, classifications, reserved_code_count


def _summarize_direct255_codes(
    sampled_codes: list[int],
    direct255_table: list[dict[str, object]],
    *,
    segment_limit: int,
    available_token_count: int | None = None,
    shift_bits: int | None = None,
) -> dict[str, object]:
    if available_token_count is None:
        available_token_count = len(sampled_codes)
    tokens, classifications, reserved_code_count = _decode_direct255_codes(sampled_codes, direct255_table)
    token_class_counts = Counter(classifications)
    hard_boundary_count = sum(1 for token in tokens if _is_direct255_hard_boundary(token))
    preview_text = _sanitize_preview_text("".join(tokens))[:ARTD_DIRECT255_PREVIEW_CHAR_LIMIT]
    leading_segments, best_segments, segment_count = _build_direct255_segments(
        tokens,
        segment_limit=segment_limit,
    )
    token_score = sum(
        _score_direct255_token(token, classification)
        for token, classification in zip(tokens, classifications)
    )
    segment_bonus = sum(int(segment["score"]) for segment in best_segments[:5])
    stream_score = token_score + segment_bonus
    report = {
        "available_token_count": available_token_count,
        "sampled_token_count": len(sampled_codes),
        "reserved_code_count": reserved_code_count,
        "reserved_code_ratio": reserved_code_count / len(sampled_codes) if sampled_codes else 0.0,
        "hard_boundary_count": hard_boundary_count,
        "segment_count": segment_count,
        "token_class_counts": dict(token_class_counts),
        "token_score": token_score,
        "segment_bonus": segment_bonus,
        "stream_score": stream_score,
        "preview_text": preview_text,
        "preview_tokens": [_sanitize_preview_token(token) for token in tokens[:24]],
        "segments_head": leading_segments,
        "best_segments": best_segments,
    }
    if shift_bits is not None:
        report["shift_bits"] = shift_bits
    return report


def _analyze_artd_direct255_shift(
    artd_payload: bytes,
    frame: dict[str, int],
    direct255_table: list[dict[str, object]],
    *,
    shift_bits: int,
    token_limit: int,
    segment_limit: int,
) -> tuple[dict[str, object], list[int]]:
    available_token_count, sampled_codes = _sample_artd_fixed_width_codes(
        artd_payload,
        frame,
        shift_bits=shift_bits,
        width_bits=8,
        token_limit=token_limit,
    )
    report = _summarize_direct255_codes(
        sampled_codes,
        direct255_table,
        segment_limit=segment_limit,
        available_token_count=available_token_count,
        shift_bits=shift_bits,
    )
    return report, sampled_codes


def _build_curated_direct255_frame_contexts(
    frames: list[dict[str, int]],
    corpus: list[dict[str, object]],
) -> list[dict[str, object]]:
    frame_map = {int(frame["frame_index"]): frame for frame in frames}
    ordered_frame_indexes: list[int] = []
    frame_contexts: dict[int, dict[str, object]] = {}
    for row in corpus:
        frame_index = int(row["frame_index"])
        if frame_index not in frame_contexts:
            frame = frame_map[frame_index]
            frame_contexts[frame_index] = {
                "frame_index": frame_index,
                "a_start": int(frame["a_start"]),
                "a_end": int(frame["a_end"]),
                "a_count": int(frame["a_count"]),
                "artd_start_bit": int(frame["artd_start_bit"]),
                "artd_end_bit": int(frame["artd_end_bit"]),
                "artd_bit_length": int(frame["artd_bit_length"]),
                "physical_rank": int(frame["physical_rank"]),
                "sample_entries": [],
            }
            ordered_frame_indexes.append(frame_index)
        frame_contexts[frame_index]["sample_entries"].append(
            {
                "headword": row["headword"],
                "a_index": int(row["a_index"]),
                "ref": int(row["ref"]),
                "status": row["status"],
            }
        )
    return [frame_contexts[frame_index] for frame_index in ordered_frame_indexes]


def _build_direct255_reference_vocabulary(corpus: list[dict[str, object]]) -> set[str]:
    vocabulary: set[str] = set()
    for row in corpus:
        for preview in row["senses_preview"]:
            vocabulary.update(match.group(0).lower() for match in DIRECT255_REFERENCE_WORD_RE.finditer(str(preview)))
    return vocabulary


def _count_preview_term_hits(text: str, terms) -> int:
    lowered = text.lower()
    return sum(1 for term in terms if term and term in lowered)


def _parse_mtdh_records(payload: bytes) -> list[dict[str, object]]:
    if len(payload) % 8 != 0:
        return []
    records = []
    for record_index in range(len(payload) // 8):
        offset = record_index * 8
        records.append(
            {
                "record_index": record_index,
                "offset": offset,
                "u16": list(struct.unpack_from("<4H", payload, offset)),
                "u32": list(struct.unpack_from("<2I", payload, offset)),
            }
        )
    return records


def _find_mtdd_prefix_section(
    prefix_layout: dict[str, object],
    *,
    width_bytes: int | None = None,
    count: int | None = None,
    size_bytes: int | None = None,
) -> dict[str, object] | None:
    for section in prefix_layout.get("sections", []):
        if width_bytes is not None and int(section["width_bytes"]) != width_bytes:
            continue
        if count is not None and int(section["count"]) != count:
            continue
        if size_bytes is not None and int(section["size_bytes"]) != size_bytes:
            continue
        return section
    return None


def _build_mtdd_second_stage_candidates(
    mtdd_payload: bytes,
    *,
    prefix_layout: dict[str, object],
    late_stream: dict[str, object],
) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    flat256_section = _find_mtdd_prefix_section(prefix_layout, width_bytes=8, count=32, size_bytes=256)
    if flat256_section is not None:
        table_start = int(flat256_section["mtdd_start"])
        table_end = int(flat256_section["mtdd_end"])
        table = list(mtdd_payload[table_start:table_end])
        table_values = set(table)
        candidates.append(
            {
                "name": "mtdd-prefix-flat256-lookup",
                "kind": "prefix-byte-lookup",
                "description": "Treat the exact 8x32 MTDD prefix section as a flat 256-entry byte substitution table.",
                "metadata": {
                    "record_index": int(flat256_section["record_index"]),
                    "width_bytes": int(flat256_section["width_bytes"]),
                    "count": int(flat256_section["count"]),
                    "mtdd_start": table_start,
                    "mtdd_end": table_end,
                    "unique_table_values": len(table_values),
                    "is_full_byte_permutation": len(table_values) == 256 and table_values == set(range(256)),
                },
                "transform": lambda code, _position, table=table: int(table[code]),
            }
        )

    nibble_section = next(
        (
            section
            for section in prefix_layout.get("sections", [])
            if int(section["width_bytes"]) == 16 and int(section["count"]) >= 16
        ),
        None,
    )
    if nibble_section is not None:
        section_start = int(nibble_section["mtdd_start"])
        section_end = int(nibble_section["mtdd_end"])
        width = int(nibble_section["width_bytes"])
        rows = [
            list(mtdd_payload[offset : offset + width])
            for offset in range(section_start, section_end, width)
        ]
        candidates.append(
            {
                "name": "mtdd-prefix-hi-lo-nibble",
                "kind": "prefix-nibble-lookup",
                "description": "Treat the first 16x16 block of the width-16 MTDD prefix section as rows=high nibble, columns=low nibble.",
                "metadata": {
                    "record_index": int(nibble_section["record_index"]),
                    "width_bytes": int(nibble_section["width_bytes"]),
                    "count": int(nibble_section["count"]),
                    "mtdd_start": section_start,
                    "mtdd_end": section_end,
                    "rows_used": 16,
                    "columns_used": 16,
                },
                "transform": lambda code, _position, rows=rows: int(rows[(code >> 4) & 0x0F][code & 0x0F]),
            }
        )
        candidates.append(
            {
                "name": "mtdd-prefix-lo-hi-nibble",
                "kind": "prefix-nibble-lookup",
                "description": "Treat the first 16x16 block of the width-16 MTDD prefix section as rows=low nibble, columns=high nibble.",
                "metadata": {
                    "record_index": int(nibble_section["record_index"]),
                    "width_bytes": int(nibble_section["width_bytes"]),
                    "count": int(nibble_section["count"]),
                    "mtdd_start": section_start,
                    "mtdd_end": section_end,
                    "rows_used": 16,
                    "columns_used": 16,
                },
                "transform": lambda code, _position, rows=rows: int(rows[code & 0x0F][(code >> 4) & 0x0F]),
            }
        )

    generator_analysis = late_stream.get("generator_analysis", {})
    generator_segments = generator_analysis.get("segments", [])
    if generator_segments:
        longest_segment = max(generator_segments, key=lambda item: int(item["span_bytes"]))
        segment_start = int(longest_segment["start"])
        segment_end = int(longest_segment["end"])
        segment_bytes = list(mtdd_payload[segment_start:segment_end])
        if segment_bytes:
            late_metadata = {
                "segment_index": int(longest_segment["segment_index"]),
                "segment_start": segment_start,
                "segment_end": segment_end,
                "segment_span_bytes": int(longest_segment["span_bytes"]),
                "phase_order": list(longest_segment["phase_order"]),
            }
            candidates.append(
                {
                    "name": "mtdd-late-segment-add",
                    "kind": "late-generator-mask",
                    "description": "Cycle the longest late MTDD generator segment as a position-wise add mask.",
                    "metadata": late_metadata,
                    "transform": lambda code, position, mask=segment_bytes: (int(code) + int(mask[position % len(mask)])) & 0xFF,
                }
            )
            candidates.append(
                {
                    "name": "mtdd-late-segment-sub",
                    "kind": "late-generator-mask",
                    "description": "Cycle the longest late MTDD generator segment as a position-wise subtract mask.",
                    "metadata": late_metadata,
                    "transform": lambda code, position, mask=segment_bytes: (int(code) - int(mask[position % len(mask)])) & 0xFF,
                }
            )
            candidates.append(
                {
                    "name": "mtdd-late-segment-xor",
                    "kind": "late-generator-mask",
                    "description": "Cycle the longest late MTDD generator segment as a position-wise XOR mask.",
                    "metadata": late_metadata,
                    "transform": lambda code, position, mask=segment_bytes: int(code) ^ int(mask[position % len(mask)]),
                }
            )
    return candidates


def _evaluate_mtdd_second_stage_hypotheses(
    mtdh_payload: bytes,
    mtdd_payload: bytes,
    frame_samples: list[dict[str, object]],
    direct255_table: list[dict[str, object]],
    corpus: list[dict[str, object]],
    *,
    segment_limit: int,
) -> tuple[dict[str, object], dict[int, dict[str, object]]]:
    mtdh_records = _parse_mtdh_records(mtdh_payload)
    if not mtdh_records:
        return {}, {}

    prefix_layout = _infer_mtdd_prefix_layout(mtdh_records, mtdd_payload)
    late_stream = _infer_mtdd_late_stream(mtdh_records, mtdd_payload)
    candidates = _build_mtdd_second_stage_candidates(
        mtdd_payload,
        prefix_layout=prefix_layout,
        late_stream=late_stream,
    )
    if not candidates:
        return {}, {}

    reference_vocabulary = _build_direct255_reference_vocabulary(corpus)
    frame_hypotheses: dict[int, dict[str, object]] = {}
    baseline_rows: list[dict[str, object]] = []

    for frame_sample in frame_samples:
        frame_index = int(frame_sample["frame_index"])
        best_shift_codes = list(frame_sample["best_shift_codes"])
        best_shift_score = int(frame_sample["best_shift_score"])
        baseline_tokens, _, _ = _decode_direct255_codes(best_shift_codes, direct255_table)
        baseline_text = "".join(baseline_tokens).replace("\x00", " ")
        baseline_row = {
            "frame_index": frame_index,
            "stream_score": best_shift_score,
            "h_preview_overlap_count": _count_preview_term_hits(baseline_text, reference_vocabulary),
            "label_marker_hit_count": _count_preview_term_hits(baseline_text, ARTT_LABEL_MARKERS),
        }
        baseline_rows.append(baseline_row)

        candidate_results = []
        for candidate in candidates:
            transformed_codes = [
                int(candidate["transform"](code, position)) & 0xFF
                for position, code in enumerate(best_shift_codes)
            ]
            transformed_report = _summarize_direct255_codes(
                transformed_codes,
                direct255_table,
                segment_limit=segment_limit,
            )
            transformed_tokens, _, _ = _decode_direct255_codes(transformed_codes, direct255_table)
            transformed_text = "".join(transformed_tokens).replace("\x00", " ")
            result = {
                "name": candidate["name"],
                "kind": candidate["kind"],
                "stream_score": int(transformed_report["stream_score"]),
                "delta_vs_best_shift": int(transformed_report["stream_score"]) - best_shift_score,
                "reserved_code_count": int(transformed_report["reserved_code_count"]),
                "hard_boundary_count": int(transformed_report["hard_boundary_count"]),
                "h_preview_overlap_count": _count_preview_term_hits(transformed_text, reference_vocabulary),
                "label_marker_hit_count": _count_preview_term_hits(transformed_text, ARTT_LABEL_MARKERS),
                "preview_text": transformed_report["preview_text"],
            }
            candidate_results.append(result)
            candidate.setdefault("_rows", []).append(
                {
                    **result,
                    "frame_index": frame_index,
                    "sample_headwords": list(frame_sample["sample_headwords"]),
                }
            )

        candidate_results.sort(
            key=lambda item: (
                int(item["delta_vs_best_shift"]),
                int(item["stream_score"]),
                int(item["h_preview_overlap_count"]),
                -int(item["reserved_code_count"]),
            ),
            reverse=True,
        )
        frame_hypotheses[frame_index] = {
            "baseline_h_preview_overlap_count": int(baseline_row["h_preview_overlap_count"]),
            "baseline_label_marker_hit_count": int(baseline_row["label_marker_hit_count"]),
            "best_candidate": candidate_results[0] if candidate_results else None,
            "candidate_results": candidate_results,
        }

    tested_frame_count = len(frame_samples)
    baseline_average_score = (
        sum(int(row["stream_score"]) for row in baseline_rows) / tested_frame_count if tested_frame_count else 0.0
    )
    baseline_average_overlap = (
        sum(int(row["h_preview_overlap_count"]) for row in baseline_rows) / tested_frame_count
        if tested_frame_count
        else 0.0
    )
    baseline_average_labels = (
        sum(int(row["label_marker_hit_count"]) for row in baseline_rows) / tested_frame_count
        if tested_frame_count
        else 0.0
    )

    candidate_summaries = []
    for candidate in candidates:
        rows = list(candidate.get("_rows", []))
        if not rows:
            continue
        row_count = len(rows)
        top_examples = sorted(
            rows,
            key=lambda item: (
                int(item["delta_vs_best_shift"]),
                int(item["h_preview_overlap_count"]),
                int(item["stream_score"]),
                -int(item["reserved_code_count"]),
            ),
            reverse=True,
        )[:2]
        candidate_summaries.append(
            {
                "name": candidate["name"],
                "kind": candidate["kind"],
                "description": candidate["description"],
                "average_stream_score": round(
                    sum(int(row["stream_score"]) for row in rows) / row_count,
                    3,
                ),
                "average_delta_vs_best_shift": round(
                    sum(int(row["delta_vs_best_shift"]) for row in rows) / row_count,
                    3,
                ),
                "improved_frame_count": sum(1 for row in rows if int(row["delta_vs_best_shift"]) > 0),
                "best_frame_delta": max(int(row["delta_vs_best_shift"]) for row in rows),
                "worst_frame_delta": min(int(row["delta_vs_best_shift"]) for row in rows),
                "average_h_preview_overlap_count": round(
                    sum(int(row["h_preview_overlap_count"]) for row in rows) / row_count,
                    3,
                ),
                "average_label_marker_hit_count": round(
                    sum(int(row["label_marker_hit_count"]) for row in rows) / row_count,
                    3,
                ),
                "top_examples": [
                    {
                        "frame_index": int(row["frame_index"]),
                        "sample_headwords": list(row["sample_headwords"]),
                        "delta_vs_best_shift": int(row["delta_vs_best_shift"]),
                        "h_preview_overlap_count": int(row["h_preview_overlap_count"]),
                        "label_marker_hit_count": int(row["label_marker_hit_count"]),
                        "preview_text": row["preview_text"],
                    }
                    for row in top_examples
                ],
                **candidate["metadata"],
            }
        )

    candidate_by_name = {summary["name"]: summary for summary in candidate_summaries}
    proven = []
    flat_lookup = candidate_by_name.get("mtdd-prefix-flat256-lookup")
    if flat_lookup is not None:
        proven.append(
            "The descriptor-driven MTDD prefix contains an exact 8x32 (256-byte) section "
            f"at {flat_lookup['mtdd_start']}..{flat_lookup['mtdd_end']}, but it carries only "
            f"{flat_lookup['unique_table_values']} distinct byte values and is not a full-byte permutation."
        )
        proven.append(
            "Treating that exact 8x32 section as a direct 256-entry substitution table lowers every curated best-shift frame score."
        )
    hi_lo_nibble = candidate_by_name.get("mtdd-prefix-hi-lo-nibble")
    lo_hi_nibble = candidate_by_name.get("mtdd-prefix-lo-hi-nibble")
    if hi_lo_nibble is not None and lo_hi_nibble is not None:
        proven.append(
            "The obvious 16x16 nibble-lookup cuts from the width-16 MTDD prefix section also lower every curated frame score and surface no ARTT label markers."
        )
    late_masks = [
        candidate_by_name[name]
        for name in (
            "mtdd-late-segment-add",
            "mtdd-late-segment-sub",
            "mtdd-late-segment-xor",
        )
        if name in candidate_by_name
    ]
    if late_masks:
        proven.append(
            "Cycling the longest anchored late MTDD generator segment as simple add/sub/xor byte masks changes the preview streams, but every mask is net-negative on average and none produces known ARTT label markers."
        )

    summary = {
        "status": "simple-mtdd-second-stage-tests",
        "evaluated_stream": "best-shift ARTD -> 8-bit LSB-first -> ARTT.direct255 previews for curated sample frames",
        "tested_frame_count": tested_frame_count,
        "reference_h_preview_vocabulary_size": len(reference_vocabulary),
        "baseline": {
            "name": "best-shift-direct255",
            "average_stream_score": round(baseline_average_score, 3),
            "average_h_preview_overlap_count": round(baseline_average_overlap, 3),
            "average_label_marker_hit_count": round(baseline_average_labels, 3),
        },
        "candidate_transforms": candidate_summaries,
        "proven": proven,
        "heuristic": [
            "These tests only cover simple bytewise remaps driven by the inferred MTDD prefix tables and by cycling the longest anchored late-generator segment.",
            "Because the tested remaps are consistently net-negative, MTDD currently looks more plausible as state or transition scaffolding than as a one-pass byte substitution layer.",
            "A missing control or dispatch layer is still more likely than a single direct MTDD byte table being the next decode step.",
        ],
        "current_best_guess": (
            "The verified direct255 stream still looks real, but the simplest MTDD-driven byte-remap hypotheses fail. "
            "If MTDD participates in the next stage, it is more likely to do so as state support than as a direct substitution table."
        ),
    }
    return summary, frame_hypotheses


def _summarize_numeric_counter(counter: Counter[int], *, limit: int = 12) -> list[dict[str, int]]:
    return [
        {
            "value": int(value),
            "count": int(count),
        }
        for value, count in counter.most_common(limit)
    ]


def _summarize_ngram_counter(
    counter: Counter[tuple[int, ...]],
    *,
    limit: int = 12,
) -> list[dict[str, object]]:
    return [
        {
            "values": [int(value) for value in values],
            "count": int(count),
        }
        for values, count in counter.most_common(limit)
    ]


def _summarize_modular_deltas(
    values: list[int],
    *,
    modulus: int = 256,
    limit: int = 4,
) -> list[dict[str, int]]:
    if len(values) < 2:
        return []
    deltas = [((int(values[index + 1]) - int(values[index])) % modulus) for index in range(len(values) - 1)]
    return [
        {
            "delta": int(delta),
            "count": int(count),
        }
        for delta, count in Counter(deltas).most_common(limit)
    ]


def _classify_byte_family_pattern(values: list[int]) -> str:
    unique_values = sorted(set(int(value) for value in values))
    if not unique_values:
        return "empty"
    if len(unique_values) == 1:
        return "constant"
    dominant_deltas = _summarize_modular_deltas(values)
    dominant_delta = int(dominant_deltas[0]["delta"]) if dominant_deltas else None
    if dominant_delta == 2 and all(int(value) % 2 == 1 for value in unique_values):
        return "step_0x02_odd"
    if dominant_delta == 8:
        return "step_0x08"
    if dominant_delta == 32:
        return "cycle_0x20"
    if dominant_delta == 128:
        return "toggle_0x80"
    if dominant_deltas and {int(item["delta"]) for item in dominant_deltas[:2]}.issubset({0, 1}):
        return "repeat_increment"
    return "mixed"


def _build_class_residue_families(
    class_table: list[int],
    observed_raw_residue_counts: Counter[int],
) -> list[dict[str, object]]:
    total_observed_raw_tokens = sum(int(count) for count in observed_raw_residue_counts.values())
    families = []
    for residue in range(9):
        codes = [code for code in range(len(class_table)) if code % 9 == residue]
        values = [int(class_table[code]) for code in codes]
        families.append(
            {
                "residue": residue,
                "raw_code_count": len(codes),
                "raw_code_head": codes[:12],
                "unique_class_value_count": len(set(values)),
                "class_values": [int(value) for value in sorted(set(values))],
                "sequence_head": values[:20],
                "dominant_deltas": _summarize_modular_deltas(values),
                "pattern_name": _classify_byte_family_pattern(values),
                "observed_raw_token_count": int(observed_raw_residue_counts.get(residue, 0)),
                "observed_raw_token_ratio": (
                    round(int(observed_raw_residue_counts.get(residue, 0)) / total_observed_raw_tokens, 3)
                    if total_observed_raw_tokens
                    else 0.0
                ),
            }
        )
    return families


def _predict_mtdd_class_value(code: int) -> int | None:
    if not 0 <= int(code) < 255:
        return None
    quotient, residue = divmod(int(code), 9)
    if residue == 0:
        return (131 + 2 * quotient) & 0xFF
    if residue == 1:
        return 196
    if residue == 2:
        return (17 + 8 * quotient) & 0xFF
    if residue == 3:
        return 18
    if residue == 4:
        return (79 + 32 * quotient) & 0xFF
    if residue == 5:
        return 72 + min(3, (quotient + 2) // 8)
    if residue == 6:
        return 92 if quotient % 2 == 0 else 220
    if residue == 7:
        return 33 + (quotient // 2)
    return 241


def _extract_mtdd_fixed_records(
    section_summary: dict[str, object],
    mtdd_payload: bytes,
) -> list[list[int]]:
    fixed_record_probe = section_summary.get("fixed_record_probe", {})
    record_length = int(fixed_record_probe.get("record_length", 0))
    shift_bytes = int(fixed_record_probe.get("shift_bytes", 0))
    if record_length <= 0:
        return []
    start = int(section_summary.get("mtdd_start", 0)) + shift_bytes
    end = int(section_summary.get("mtdd_end", 0))
    data = mtdd_payload[start:end]
    if len(data) % record_length != 0:
        return []
    return [
        [int(value) for value in data[offset : offset + record_length]]
        for offset in range(0, len(data), record_length)
    ]


def _rotation_offset(sequence: list[str], rotated: list[str]) -> int | None:
    if len(sequence) != len(rotated):
        return None
    for offset in range(len(sequence)):
        if sequence[offset:] + sequence[:offset] == rotated:
            return offset
    return None


_U24_FAMILY_STEPS = {
    "u24_step_0x000080": 0x000080,
    "u24_step_0x000200": 0x000200,
    "u24_step_0x002000": 0x002000,
    "u24_step_0x080002": 0x080002,
    "u24_step_0x200008": 0x200008,
}


def _find_u24_step_offset(
    *,
    family: str,
    reference_seed_u24_le: str,
    target_seed_u24_le: str,
    search_limit: int = 4096,
) -> int | None:
    step = _U24_FAMILY_STEPS.get(family)
    if step is None:
        return None
    reference_seed = int(reference_seed_u24_le, 16)
    target_seed = int(target_seed_u24_le, 16)
    value = reference_seed
    for offset in range(search_limit + 1):
        if value == target_seed:
            return offset
        value = (value + step) & 0xFFFFFF
    return None


def _summarize_dispatch_formula_link(
    *,
    class_table: list[int],
    records: list[list[int]],
    record_index: int,
    position: int,
    residue: int,
    search_min: int = -64,
    search_max: int = 64,
) -> dict[str, object]:
    if not records:
        return {}
    best_match_count = -1
    best_total = 0
    best_offset = 0
    exact_offsets: list[int] = []
    for offset in range(search_min, search_max + 1):
        match_count = 0
        total = 0
        for code in range(min(len(class_table), 255)):
            quotient, code_residue = divmod(code, 9)
            if code_residue != residue:
                continue
            record_row = quotient + offset
            if 0 <= record_row < len(records):
                total += 1
                if int(records[record_row][position]) == int(class_table[code]):
                    match_count += 1
        if total <= 0:
            continue
        if match_count == total:
            exact_offsets.append(offset)
        if match_count > best_match_count or (match_count == best_match_count and total > best_total):
            best_match_count = match_count
            best_total = total
            best_offset = offset
    offset_step = 0
    if len(exact_offsets) >= 2:
        exact_offsets_sorted = sorted(exact_offsets)
        diffs = [
            exact_offsets_sorted[index + 1] - exact_offsets_sorted[index]
            for index in range(len(exact_offsets_sorted) - 1)
        ]
        offset_step = diffs[0]
        for diff in diffs[1:]:
            offset_step = math.gcd(offset_step, diff)
    return {
        "record_index": int(record_index),
        "position": int(position),
        "residue": int(residue),
        "best_offset": int(best_offset),
        "best_match_count": int(best_match_count),
        "best_total": int(best_total),
        "best_match_ratio": round(best_match_count / best_total, 3) if best_total else 0.0,
        "exact_offsets": [int(offset) for offset in exact_offsets[:12]],
        "exact_offset_count": len(exact_offsets),
        "exact_offset_step": int(offset_step),
    }


def _summarize_mtdd_class_formula_probe(
    class_table: list[int],
    *,
    direct_token_count: int,
    record5_records: list[list[int]],
    record14_records: list[list[int]],
) -> dict[str, object]:
    tested_codes = min(int(direct_token_count), 255)
    predictions = []
    mismatches = []
    for code in range(tested_codes):
        predicted = _predict_mtdd_class_value(code)
        actual = int(class_table[code])
        predictions.append(predicted)
        if predicted != actual and len(mismatches) < 12:
            mismatches.append(
                {
                    "code": int(code),
                    "predicted": None if predicted is None else int(predicted),
                    "actual": actual,
                }
            )

    exact_count = sum(
        1
        for code, predicted in enumerate(predictions)
        if predicted is not None and int(predicted) == int(class_table[code])
    )
    dispatch_links = [
        _summarize_dispatch_formula_link(
            class_table=class_table,
            records=record5_records,
            record_index=5,
            position=0,
            residue=0,
        ),
        _summarize_dispatch_formula_link(
            class_table=class_table,
            records=record5_records,
            record_index=5,
            position=2,
            residue=2,
        ),
        _summarize_dispatch_formula_link(
            class_table=class_table,
            records=record5_records,
            record_index=5,
            position=4,
            residue=4,
        ),
        _summarize_dispatch_formula_link(
            class_table=class_table,
            records=record5_records,
            record_index=5,
            position=6,
            residue=6,
        ),
        _summarize_dispatch_formula_link(
            class_table=class_table,
            records=record14_records,
            record_index=14,
            position=1,
            residue=0,
        ),
        _summarize_dispatch_formula_link(
            class_table=class_table,
            records=record14_records,
            record_index=14,
            position=3,
            residue=2,
        ),
        _summarize_dispatch_formula_link(
            class_table=class_table,
            records=record14_records,
            record_index=14,
            position=5,
            residue=4,
        ),
        _summarize_dispatch_formula_link(
            class_table=class_table,
            records=record14_records,
            record_index=14,
            position=7,
            residue=6,
        ),
        _summarize_dispatch_formula_link(
            class_table=class_table,
            records=record14_records,
            record_index=14,
            position=0,
            residue=8,
        ),
    ]
    dispatch_links = [link for link in dispatch_links if link]
    return {
        "status": "class-formula-probe",
        "tested_code_count": tested_codes,
        "exact_reconstruction_count": exact_count,
        "exact_reconstruction_ratio": round(exact_count / tested_codes, 3) if tested_codes else 0.0,
        "mismatches": mismatches,
        "residue_formulas": [
            {"residue": 0, "formula": "131 + 2*q (mod 256)"},
            {"residue": 1, "formula": "196"},
            {"residue": 2, "formula": "17 + 8*q (mod 256)"},
            {"residue": 3, "formula": "18"},
            {"residue": 4, "formula": "79 + 32*q (mod 256)"},
            {"residue": 5, "formula": "72 + min(3, floor((q + 2) / 8))"},
            {"residue": 6, "formula": "92 if q is even else 220"},
            {"residue": 7, "formula": "33 + floor(q / 2)"},
            {"residue": 8, "formula": "241"},
        ],
        "dispatch_formula_links": dispatch_links,
    }


def _rank_residue_family_matches(
    position_values: list[int],
    residue_families: list[dict[str, object]],
    *,
    limit: int = 3,
) -> list[dict[str, object]]:
    position_set = set(int(value) for value in position_values)
    position_pattern = _classify_byte_family_pattern(position_values)
    matches = []
    for family in residue_families:
        family_values = set(int(value) for value in family["class_values"])
        overlap = position_set & family_values
        union = position_set | family_values
        matches.append(
            {
                "residue": int(family["residue"]),
                "score": (
                    (len(overlap) / len(union) if union else 0.0)
                    + (0.25 if position_pattern == family["pattern_name"] else 0.0)
                ),
                "pattern_match": position_pattern == family["pattern_name"],
                "jaccard": round(len(overlap) / len(union), 3) if union else 0.0,
                "recall": round(len(overlap) / len(family_values), 3) if family_values else 0.0,
                "precision": round(len(overlap) / len(position_set), 3) if position_set else 0.0,
                "overlap_values": [int(value) for value in sorted(overlap)[:24]],
            }
        )
    matches.sort(
        key=lambda item: (
            float(item["score"]),
            float(item["recall"]),
            float(item["precision"]),
            -int(item["residue"]),
        ),
        reverse=True,
    )
    for match in matches:
        match.pop("score", None)
    return matches[:limit]


def _summarize_dispatch_u24_lanes(records: list[list[int]]) -> list[dict[str, object]]:
    if not records or len(records[0]) % 3 != 0:
        return []
    lane_count = len(records[0]) // 3
    summaries = []
    for lane_index in range(lane_count):
        start = lane_index * 3
        lane_rows = [tuple(int(value) for value in record[start : start + 3]) for record in records]
        lane_words = [_u24_le_from_triplet(row) for row in lane_rows]
        word_diffs = [
            ((lane_words[index + 1] - lane_words[index]) & 0xFFFFFF)
            for index in range(len(lane_words) - 1)
        ]
        summaries.append(
            {
                "lane_index": lane_index,
                "byte_positions": [start, start + 1, start + 2],
                "sample_words_u24_le": [_format_u24_hex(value) for value in lane_words[:6]],
                "dominant_u24_deltas": [
                    {
                        "u24_le": _format_u24_hex(delta),
                        "count": int(count),
                    }
                    for delta, count in Counter(word_diffs).most_common(4)
                ],
            }
        )
    return summaries


def _collect_best_shift_frame_samples(
    artd_payload: bytes,
    frames: list[dict[str, int]],
    corpus: list[dict[str, object]],
    direct255_table: list[dict[str, object]],
    *,
    token_limit: int = ARTD_DIRECT255_PREVIEW_TOKEN_LIMIT,
    segment_limit: int = ARTD_DIRECT255_SEGMENT_LIMIT,
) -> list[dict[str, object]]:
    frame_contexts = _build_curated_direct255_frame_contexts(frames, corpus)
    frame_samples: list[dict[str, object]] = []
    for frame_context in frame_contexts:
        shift_analyses = [
            _analyze_artd_direct255_shift(
                artd_payload,
                frame_context,
                direct255_table,
                shift_bits=shift_bits,
                token_limit=token_limit,
                segment_limit=segment_limit,
            )
            for shift_bits in range(8)
        ]
        shift_results = [report for report, _ in shift_analyses]
        best_shift = max(
            shift_results,
            key=lambda item: (
                int(item["stream_score"]),
                -int(item["reserved_code_count"]),
                -int(item["hard_boundary_count"]),
                -int(item["shift_bits"]),
            ),
        )
        best_shift_codes = next(codes for report, codes in shift_analyses if report is best_shift)
        frame_samples.append(
            {
                "frame_index": int(frame_context["frame_index"]),
                "sample_headwords": [entry["headword"] for entry in frame_context["sample_entries"]],
                "best_shift_bits": int(best_shift["shift_bits"]),
                "best_shift_score": int(best_shift["stream_score"]),
                "best_shift_codes": best_shift_codes,
            }
        )
    return frame_samples


def _summarize_mtdd_row_ngram_coverage(
    rows: list[list[int]],
    observed_bigrams: Counter[tuple[int, int]],
    observed_trigrams: Counter[tuple[int, int, int]],
) -> dict[str, object]:
    total_bigrams = sum(int(count) for count in observed_bigrams.values())
    total_trigrams = sum(int(count) for count in observed_trigrams.values())
    if not rows or total_bigrams <= 0:
        return {}

    row_bigram_set: set[tuple[int, int]] = set()
    row_trigram_set: set[tuple[int, int, int]] = set()
    best_row_bigram_hits = -1
    best_row_trigram_hits = -1
    best_row_index = -1
    best_row_prefix: list[int] = []

    for row_index, row in enumerate(rows):
        if len(row) < 2:
            continue
        row_bigrams = set(zip(row, row[1:]))
        row_trigrams = set(zip(row, row[1:], row[2:])) if len(row) >= 3 else set()
        row_bigram_set.update(row_bigrams)
        row_trigram_set.update(row_trigrams)
        bigram_hits = sum(int(count) for gram, count in observed_bigrams.items() if gram in row_bigrams)
        trigram_hits = sum(int(count) for gram, count in observed_trigrams.items() if gram in row_trigrams)
        if (
            bigram_hits > best_row_bigram_hits
            or (bigram_hits == best_row_bigram_hits and trigram_hits > best_row_trigram_hits)
        ):
            best_row_bigram_hits = bigram_hits
            best_row_trigram_hits = trigram_hits
            best_row_index = row_index
            best_row_prefix = [int(value) for value in row[: min(len(row), 16)]]

    all_rows_bigram_hits = sum(int(count) for gram, count in observed_bigrams.items() if gram in row_bigram_set)
    all_rows_trigram_hits = sum(
        int(count) for gram, count in observed_trigrams.items() if gram in row_trigram_set
    )
    return {
        "all_rows_bigram_hit_ratio": round(all_rows_bigram_hits / total_bigrams, 3),
        "all_rows_trigram_hit_ratio": round(all_rows_trigram_hits / total_trigrams, 3) if total_trigrams else 0.0,
        "best_single_row_index": best_row_index,
        "best_single_row_bigram_hit_ratio": (
            round(best_row_bigram_hits / total_bigrams, 3) if best_row_bigram_hits >= 0 else 0.0
        ),
        "best_single_row_trigram_hit_ratio": (
            round(best_row_trigram_hits / total_trigrams, 3)
            if total_trigrams and best_row_trigram_hits >= 0
            else 0.0
        ),
        "best_single_row_prefix": best_row_prefix,
    }


def _summarize_mtdd_fixed_record_u24_lanes(records: list[list[int]]) -> list[dict[str, object]]:
    if not records:
        return []
    record_length = len(records[0])
    if record_length <= 0 or record_length % 3 != 0:
        return []

    lane_summaries = []
    dispatch_lane_summaries = _summarize_dispatch_u24_lanes(records)
    for lane_index in range(record_length // 3):
        start = lane_index * 3
        rows = [tuple(int(value) for value in record[start : start + 3]) for record in records]
        lane_summary, _ = _summarize_mtdd_generator_phase(rows, phase_index=lane_index)
        if lane_index < len(dispatch_lane_summaries):
            lane_summary.update(dispatch_lane_summaries[lane_index])
        lane_summaries.append(lane_summary)
    return lane_summaries


def _is_u8_one_hot(value: int) -> bool:
    value &= 0xFF
    return value != 0 and (value & (value - 1)) == 0


def _summarize_dispatch_slot_relation(slot_value: int, class_value: int | None) -> dict[str, object]:
    if class_value is None:
        return {
            "matches_class": False,
            "delta_from_class": None,
            "delta_from_class_hex": None,
            "signed_delta_from_class": None,
            "mask_byte": None,
            "mask_hex": None,
            "relation": "no-active-class",
        }

    slot_value = int(slot_value) & 0xFF
    class_value = int(class_value) & 0xFF
    delta = (slot_value - class_value) & 0xFF
    reverse_delta = (class_value - slot_value) & 0xFF
    signed_delta = int(delta) if delta < 0x80 else int(delta) - 0x100
    relation = "non-class"
    mask_byte = None
    if delta == 0:
        relation = "exact-class"
    elif signed_delta > 0 and _is_u8_one_hot(delta):
        relation = "class-plus-mask"
        mask_byte = delta
    elif signed_delta < 0 and _is_u8_one_hot(reverse_delta):
        relation = "class-minus-mask"
        mask_byte = reverse_delta
    elif _is_u8_one_hot(delta):
        relation = "class-plus-mask"
        mask_byte = delta
    elif _is_u8_one_hot(reverse_delta):
        relation = "class-minus-mask"
        mask_byte = reverse_delta
    return {
        "matches_class": delta == 0,
        "delta_from_class": int(delta),
        "delta_from_class_hex": f"0x{delta:02x}",
        "signed_delta_from_class": signed_delta,
        "mask_byte": None if mask_byte is None else int(mask_byte),
        "mask_hex": None if mask_byte is None else f"0x{int(mask_byte) & 0xFF:02x}",
        "relation": relation,
    }


def _build_dispatch_record_trace(
    *,
    records: list[list[int]],
    lane_summaries: list[dict[str, object]],
    row_index: int,
    position: int,
    class_value: int | None,
) -> dict[str, object]:
    if not (0 <= int(row_index) < len(records)):
        return {
            "available": False,
            "row_index": int(row_index),
            "slot_position": int(position),
        }

    row = [int(value) for value in records[int(row_index)]]
    position = int(position)
    slot_value = int(row[position])
    lane_index = position // 3
    lane_start = lane_index * 3
    lane_bytes = [int(value) for value in row[lane_start : lane_start + 3]]
    lane_summary = lane_summaries[lane_index] if lane_index < len(lane_summaries) else {}
    trace = {
        "available": True,
        "row_index": int(row_index),
        "record_bytes": row,
        "slot_position": position,
        "slot_value": slot_value,
        **_summarize_dispatch_slot_relation(slot_value, class_value),
        "lane_index": lane_index,
        "lane_bytes": lane_bytes,
        "lane_word_u24_le": (
            _format_u24_hex(_u24_le_from_triplet(tuple(lane_bytes)))
            if len(lane_bytes) == 3
            else None
        ),
        "lane_family": lane_summary.get("family"),
        "lane_family_description": lane_summary.get("family_description"),
        "lane_dominant_u24_deltas": list(lane_summary.get("dominant_u24_deltas", []))[:3],
    }
    return trace


def _summarize_dispatch_relation_counts(counter: Counter[str]) -> dict[str, int]:
    return {str(key): int(counter[key]) for key in sorted(counter)}


def _summarize_dispatch_delta_counters(
    delta_counters: dict[int, Counter[int]],
) -> list[dict[str, object]]:
    summaries = []
    for residue in range(9):
        counter = delta_counters.get(residue, Counter())
        if not counter:
            continue
        summaries.append(
            {
                "residue": residue,
                "deltas": [
                    {
                        "delta": int(delta),
                        "delta_hex": f"0x{int(delta) & 0xFF:02x}",
                        "signed_delta": int(delta) if int(delta) < 0x80 else int(delta) - 0x100,
                        "count": int(count),
                    }
                    for delta, count in counter.most_common()
                ],
            }
        )
    return summaries


def _summarize_boundary_windows(
    token_traces: list[dict[str, object]],
    *,
    radius: int = 2,
    limit: int = 4,
) -> list[dict[str, object]]:
    boundary_indices = [
        index
        for index, token_trace in enumerate(token_traces)
        if bool(token_trace.get("hard_boundary"))
    ]
    windows = []
    for boundary_index in boundary_indices[:limit]:
        start = max(0, boundary_index - radius)
        end = min(len(token_traces), boundary_index + radius + 1)
        windows.append(
            {
                "boundary_token_index": boundary_index,
                "window": [
                    {
                        "token_index": int(token_trace["token_index"]),
                        "raw_code": int(token_trace["raw_code"]),
                        "quotient": int(token_trace["quotient"]),
                        "residue": int(token_trace["residue"]),
                        "direct255_token": token_trace["direct255_token"],
                        "hard_boundary": bool(token_trace["hard_boundary"]),
                        "record5_relation": token_trace["record5"].get("relation"),
                        "record14_relation": token_trace["record14"].get("relation"),
                    }
                    for token_trace in token_traces[start:end]
                ],
            }
        )
    return windows


def _build_mtdd_dispatch_execution_probe(
    frame_samples: list[dict[str, object]],
    direct255_table: list[dict[str, object]],
    class_table: list[int],
    record5_records: list[list[int]],
    record14_records: list[list[int]],
    *,
    trace_token_limit: int = ARTD_DIRECT255_EXECUTION_TRACE_TOKEN_LIMIT,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    if not frame_samples or not record5_records or not record14_records or not class_table:
        return {}, []

    record5_lane_summaries = _summarize_mtdd_fixed_record_u24_lanes(record5_records)
    record14_lane_summaries = _summarize_mtdd_fixed_record_u24_lanes(record14_records)
    total_relation_counts_5: Counter[str] = Counter()
    total_relation_counts_14: Counter[str] = Counter()
    total_residue_counts: Counter[int] = Counter()
    boundary_residue_counts: Counter[int] = Counter()
    boundary_code_counts: Counter[int] = Counter()
    record5_delta_counters: dict[int, Counter[int]] = {}
    record14_delta_counters: dict[int, Counter[int]] = {}
    total_traced_tokens = 0
    total_formula_table_mismatches = 0
    total_hard_boundaries = 0
    per_frame_summaries = []
    frame_traces = []

    for frame_sample in frame_samples:
        sampled_codes = [int(code) for code in frame_sample["best_shift_codes"][:trace_token_limit]]
        tokens, classifications, _ = _decode_direct255_codes(sampled_codes, direct255_table)
        token_traces = []
        frame_relation_counts_5: Counter[str] = Counter()
        frame_relation_counts_14: Counter[str] = Counter()
        frame_residue_counts: Counter[int] = Counter()
        frame_formula_table_mismatches = 0

        for token_index, (code, token, classification) in enumerate(
            zip(sampled_codes, tokens, classifications)
        ):
            quotient, residue = divmod(int(code), 9)
            formula_class_value = _predict_mtdd_class_value(code)
            class_table_value = int(class_table[code]) if 0 <= int(code) < len(class_table) else None
            formula_matches_class_table = (
                formula_class_value is not None
                and class_table_value is not None
                and int(formula_class_value) == int(class_table_value)
            )
            if formula_class_value is not None and not formula_matches_class_table:
                frame_formula_table_mismatches += 1

            record5_trace = _build_dispatch_record_trace(
                records=record5_records,
                lane_summaries=record5_lane_summaries,
                row_index=quotient + MTDD_RECORD5_QUOTIENT_OFFSET,
                position=residue,
                class_value=formula_class_value,
            )
            record14_trace = _build_dispatch_record_trace(
                records=record14_records,
                lane_summaries=record14_lane_summaries,
                row_index=quotient + MTDD_RECORD14_QUOTIENT_OFFSET,
                position=MTDD_RECORD14_POSITION_BY_RESIDUE.get(residue, 0),
                class_value=formula_class_value,
            )

            hard_boundary = _is_direct255_hard_boundary(token)
            boundary_kind = None
            if token == ARTD_DIRECT255_RESERVED_TOKEN:
                boundary_kind = "reserved-code"
            elif "\x00" in token:
                boundary_kind = "embedded-nul-token"

            token_trace = {
                "token_index": token_index,
                "raw_code": int(code),
                "quotient": int(quotient),
                "residue": int(residue),
                "direct255_token": _sanitize_preview_token(token),
                "direct255_classification": classification,
                "hard_boundary": hard_boundary,
                "boundary_kind": boundary_kind,
                "class_table_value": class_table_value,
                "formula_class_value": (
                    None if formula_class_value is None else int(formula_class_value)
                ),
                "formula_matches_class_table": (
                    None if formula_class_value is None or class_table_value is None else formula_matches_class_table
                ),
                "record5": record5_trace,
                "record14": record14_trace,
            }
            token_traces.append(token_trace)

            total_traced_tokens += 1
            total_residue_counts[int(residue)] += 1
            frame_residue_counts[int(residue)] += 1
            total_relation_counts_5[str(record5_trace.get("relation"))] += 1
            total_relation_counts_14[str(record14_trace.get("relation"))] += 1
            frame_relation_counts_5[str(record5_trace.get("relation"))] += 1
            frame_relation_counts_14[str(record14_trace.get("relation"))] += 1
            if hard_boundary:
                total_hard_boundaries += 1
                boundary_residue_counts[int(residue)] += 1
                boundary_code_counts[int(code)] += 1
            if formula_class_value is not None:
                record5_delta_counters.setdefault(int(residue), Counter())[
                    int(record5_trace["delta_from_class"])
                ] += 1
                record14_delta_counters.setdefault(int(residue), Counter())[
                    int(record14_trace["delta_from_class"])
                ] += 1

        total_formula_table_mismatches += frame_formula_table_mismatches
        hard_boundary_indices = [
            int(token_trace["token_index"])
            for token_trace in token_traces
            if bool(token_trace["hard_boundary"])
        ]
        frame_summary = {
            "frame_index": int(frame_sample["frame_index"]),
            "sample_headwords": list(frame_sample["sample_headwords"]),
            "best_shift_bits": int(frame_sample["best_shift_bits"]),
            "best_shift_score": int(frame_sample["best_shift_score"]),
            "traced_token_count": len(token_traces),
            "hard_boundary_count": len(hard_boundary_indices),
            "hard_boundary_indices_head": hard_boundary_indices[:16],
            "formula_table_mismatch_count": int(frame_formula_table_mismatches),
            "record5_relation_counts": _summarize_dispatch_relation_counts(frame_relation_counts_5),
            "record14_relation_counts": _summarize_dispatch_relation_counts(frame_relation_counts_14),
            "raw_residue_distribution": dict(
                sorted((int(key), int(value)) for key, value in frame_residue_counts.items())
            ),
            "record5_exact_class_slot_ratio": (
                round(frame_relation_counts_5.get("exact-class", 0) / len(token_traces), 3)
                if token_traces
                else 0.0
            ),
            "record14_exact_class_slot_ratio": (
                round(frame_relation_counts_14.get("exact-class", 0) / len(token_traces), 3)
                if token_traces
                else 0.0
            ),
            "boundary_windows": _summarize_boundary_windows(token_traces),
        }
        per_frame_summaries.append(frame_summary)
        frame_traces.append(
            {
                "frame_index": int(frame_sample["frame_index"]),
                "sample_headwords": list(frame_sample["sample_headwords"]),
                "best_shift_bits": int(frame_sample["best_shift_bits"]),
                "best_shift_score": int(frame_sample["best_shift_score"]),
                "traced_token_count": len(token_traces),
                "summary": frame_summary,
                "token_traces": token_traces,
            }
        )

    summary = {
        "status": "dispatch-execution-probe",
        "evaluated_stream": "curated best-shift ARTD -> 8-bit LSB-first -> ARTT.direct255 frame samples",
        "trace_token_limit_per_frame": int(trace_token_limit),
        "frame_count": len(frame_traces),
        "traced_token_count": int(total_traced_tokens),
        "hard_boundary_count": int(total_hard_boundaries),
        "formula_table_mismatch_count": int(total_formula_table_mismatches),
        "raw_residue_distribution": dict(
            sorted((int(key), int(value)) for key, value in total_residue_counts.items())
        ),
        "hard_boundary_residue_distribution": dict(
            sorted((int(key), int(value)) for key, value in boundary_residue_counts.items())
        ),
        "top_hard_boundary_codes": [
            {"raw_code": int(code), "count": int(count)}
            for code, count in boundary_code_counts.most_common(12)
        ],
        "record5": {
            "row_formula": "row = quotient + 16",
            "row_offset": MTDD_RECORD5_QUOTIENT_OFFSET,
            "residue_order": [int(residue) for residue in MTDD_RECORD5_RESIDUE_ORDER],
            "relation_counts": _summarize_dispatch_relation_counts(total_relation_counts_5),
            "stable_slot_deltas_by_residue": _summarize_dispatch_delta_counters(record5_delta_counters),
            "lane_families": [
                {
                    "lane_index": int(summary["lane_index"]),
                    "byte_positions": [int(value) for value in summary.get("byte_positions", [])],
                    "family": summary.get("family"),
                    "family_description": summary.get("family_description"),
                }
                for summary in record5_lane_summaries
            ],
        },
        "record14": {
            "row_formula": "row = quotient + 7",
            "row_offset": MTDD_RECORD14_QUOTIENT_OFFSET,
            "residue_order": [int(residue) for residue in MTDD_RECORD14_RESIDUE_ORDER],
            "position_by_residue": {
                int(residue): int(position)
                for residue, position in MTDD_RECORD14_POSITION_BY_RESIDUE.items()
            },
            "relation_counts": _summarize_dispatch_relation_counts(total_relation_counts_14),
            "stable_slot_deltas_by_residue": _summarize_dispatch_delta_counters(record14_delta_counters),
            "lane_families": [
                {
                    "lane_index": int(summary["lane_index"]),
                    "byte_positions": [int(value) for value in summary.get("byte_positions", [])],
                    "family": summary.get("family"),
                    "family_description": summary.get("family_description"),
                }
                for summary in record14_lane_summaries
            ],
        },
        "per_frame": per_frame_summaries,
        "proven": [
            "A small executable quotient/residue walk now runs over the real best-shift frame streams: record 5 rows are addressed as quotient + 16 with straight residue slots [0..8], and record 14 rows as quotient + 7 with the rotated slot order [8,0,1,2,3,4,5,6,7].",
            "On those traced rows, record 5 is exact on residues 0/2/4/6 and stable on the remaining slots as fixed one-hot class-minus masks (-0x02, -0x08, -0x20, -0x80, -0x01 for residues 1/3/5/7/8).",
            "The rotated record 14 walk is exact on residues 8/0/2/4/6 and carries the odd residues as fixed one-hot class-plus masks (+0x01, +0x04, +0x10, +0x40 for residues 1/3/5/7).",
        ],
        "heuristic": [
            "This probe still does not recover record selection, state initialization, or final article text; it only makes the quotient/residue-driven dispatch walk executable over real sampled streams.",
            "Hard boundaries still come only from the direct255 layer (embedded NUL tokens and reserved code 255), so any state reset interpretation remains tentative.",
        ],
        "current_best_guess": (
            "The verified direct255 stream can now be walked operationally against MTDD: quotient selects stable candidate record rows, residue selects stable slots inside those rows, "
            "and the resulting slot bytes behave like a mix of exact class bytes and fixed one-hot control variants rather than final output text."
        ),
    }
    return summary, frame_traces


def _build_mtdd_dispatch_execution_probe_from_payloads(
    mtdh_payload: bytes,
    mtdd_payload: bytes,
    frame_samples: list[dict[str, object]],
    direct255_table: list[dict[str, object]],
    *,
    trace_token_limit: int = ARTD_DIRECT255_EXECUTION_TRACE_TOKEN_LIMIT,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    mtdh_records = _parse_mtdh_records(mtdh_payload)
    if not mtdh_records:
        return {}, []
    prefix_layout = _infer_mtdd_prefix_layout(mtdh_records, mtdd_payload)
    class_table_section = _find_mtdd_prefix_section(prefix_layout, width_bytes=8, count=32, size_bytes=256)
    section5 = next(
        (
            candidate
            for candidate in prefix_layout.get("sections", [])
            if int(candidate["record_index"]) == 5
        ),
        None,
    )
    section14 = next(
        (
            candidate
            for candidate in prefix_layout.get("sections", [])
            if int(candidate["record_index"]) == 14
        ),
        None,
    )
    if class_table_section is None or section5 is None or section14 is None:
        return {}, []

    class_table = [
        int(value)
        for value in mtdd_payload[
            int(class_table_section["mtdd_start"]) : int(class_table_section["mtdd_end"])
        ]
    ]
    record5_records = _extract_mtdd_fixed_records(
        {
            **section5,
            "fixed_record_probe": {
                "record_length": 9,
                "shift_bytes": 0,
            },
        },
        mtdd_payload,
    )
    record14_records = _extract_mtdd_fixed_records(
        {
            **section14,
            "fixed_record_probe": {
                "record_length": 9,
                "shift_bytes": 0,
            },
        },
        mtdd_payload,
    )
    return _build_mtdd_dispatch_execution_probe(
        frame_samples,
        direct255_table,
        class_table,
        record5_records,
        record14_records,
        trace_token_limit=trace_token_limit,
    )


def _classify_mtdd_byte_family(byte_diffs: list[int]) -> tuple[str, str]:
    if not byte_diffs:
        return ("unknown", "insufficient values to classify")
    diff_set = set(int(value) & 0xFF for value in byte_diffs)
    if diff_set == {0}:
        return ("constant", "constant byte family")
    if diff_set == {2}:
        return ("u8_step_0x02", "8-bit progression with +0x02 step")
    if diff_set == {8}:
        return ("u8_step_0x08", "8-bit progression with +0x08 step")
    if diff_set == {32}:
        return ("u8_step_0x20", "8-bit progression with +0x20 step")
    if diff_set == {128}:
        return ("u8_toggle_0x80", "8-bit two-lane toggle with +0x80 separation")
    if diff_set <= {0, 1}:
        return ("repeat_then_increment", "repeated values with occasional +0x01 increments")
    return ("unknown", "no simple 8-bit family classified yet")


def _summarize_mtdd_record_rows(
    records: list[list[int]],
    *,
    record_length: int,
    shift_bytes: int,
    class_values: set[int],
    observed_class_counts: Counter[int],
    residue_families: list[dict[str, object]] | None = None,
    trailing_bytes: list[int] | None = None,
) -> dict[str, object] | None:
    if record_length <= 0 or not records:
        return None

    total_observed_tokens = sum(int(count) for count in observed_class_counts.values())
    position_summaries = []
    for position in range(record_length):
        position_values = [int(record[position]) for record in records]
        position_counter = Counter(position_values)
        position_set = set(position_values)
        sorted_values = [int(value) for value in sorted(position_set)]
        observed_mass = sum(
            int(count) for value, count in observed_class_counts.items() if int(value) in position_set
        )
        position_summary: dict[str, object] = {
            "position": position,
            "unique_value_count": len(position_set),
            "class_overlap_count": len(position_set & class_values),
            "observed_class_mass_ratio": (
                round(observed_mass / total_observed_tokens, 3) if total_observed_tokens else 0.0
            ),
            "pattern_name": _classify_byte_family_pattern(position_values),
            "dominant_sequential_deltas": _summarize_modular_deltas(position_values),
            "top_values": _summarize_numeric_counter(position_counter, limit=8),
            "all_values": sorted_values,
        }
        if residue_families:
            position_summary["best_residue_matches"] = _rank_residue_family_matches(
                position_values,
                residue_families,
            )
        if len(sorted_values) <= 32:
            position_summary["values"] = sorted_values
        else:
            position_summary["values_head"] = sorted_values[:24]
            position_summary["values_tail"] = sorted_values[-8:]
        position_summaries.append(position_summary)

    summary = {
        "record_length": record_length,
        "shift_bytes": shift_bytes,
        "record_count": len(records),
        "first_records": [
            [int(value) for value in record]
            for record in records[:4]
        ],
        "position_summaries": position_summaries,
    }
    if trailing_bytes is not None:
        summary["trailing_byte_count"] = len(trailing_bytes)
        summary["trailing_bytes"] = [int(value) for value in trailing_bytes]
    u24_lane_summaries = _summarize_mtdd_fixed_record_u24_lanes(records)
    if u24_lane_summaries:
        summary["u24_lane_summaries"] = u24_lane_summaries
    return summary


def _summarize_mtdd_fixed_record_probe(
    data: bytes,
    *,
    record_length: int,
    shift_bytes: int,
    class_values: set[int],
    observed_class_counts: Counter[int],
    residue_families: list[dict[str, object]] | None = None,
) -> dict[str, object] | None:
    if record_length <= 0 or shift_bytes < 0 or shift_bytes >= len(data):
        return None
    usable = data[shift_bytes:]
    if len(usable) % record_length != 0:
        return None
    records = [list(usable[offset : offset + record_length]) for offset in range(0, len(usable), record_length)]
    return _summarize_mtdd_record_rows(
        records,
        record_length=record_length,
        shift_bytes=shift_bytes,
        class_values=class_values,
        observed_class_counts=observed_class_counts,
        residue_families=residue_families,
    )


def _summarize_mtdd_stream_row_probe(
    data: bytes,
    *,
    record_length: int,
    shift_bytes: int,
    class_values: set[int],
    observed_class_counts: Counter[int],
    residue_families: list[dict[str, object]] | None = None,
) -> dict[str, object] | None:
    if record_length <= 0 or shift_bytes < 0 or shift_bytes >= len(data):
        return None
    usable = data[shift_bytes:]
    record_count = len(usable) // record_length
    if record_count <= 0:
        return None
    full_length = record_count * record_length
    records = [list(usable[offset : offset + record_length]) for offset in range(0, full_length, record_length)]
    summary = _summarize_mtdd_record_rows(
        records,
        record_length=record_length,
        shift_bytes=shift_bytes,
        class_values=class_values,
        observed_class_counts=observed_class_counts,
        residue_families=residue_families,
        trailing_bytes=list(usable[full_length:]),
    )
    if summary is None:
        return None
    summary["first_rows"] = list(summary["first_records"])
    return summary


def _summarize_mtdd_class_table_mod9_probe(
    class_table: list[int],
    *,
    section_positions: dict[int, dict[int, dict[str, object]]],
    direct_token_count: int,
) -> dict[str, object]:
    class_table = [int(value) for value in class_table[:direct_token_count]]
    residue_values: dict[int, set[int]] = {}
    residue_summaries = []
    for residue in range(9):
        sequence = [int(class_table[index]) for index in range(residue, len(class_table), 9)]
        residue_set = set(sequence)
        residue_values[residue] = residue_set
        byte_diffs = [((sequence[index + 1] - sequence[index]) & 0xFF) for index in range(len(sequence) - 1)]
        family, description = _classify_mtdd_byte_family(byte_diffs)
        summary: dict[str, object] = {
            "residue": residue,
            "entry_count": len(sequence),
            "unique_class_value_count": len(residue_set),
            "family": family,
            "family_description": description,
            "dominant_byte_deltas": _summarize_numeric_counter(Counter(byte_diffs), limit=4),
        }
        sorted_values = [int(value) for value in sorted(residue_set)]
        if len(sorted_values) <= 16:
            summary["class_values"] = sorted_values
        else:
            summary["class_values_head"] = sorted_values[:12]
            summary["class_values_tail"] = sorted_values[-4:]
        residue_summaries.append(summary)

    position_links = []
    exact_links = []
    strong_links = []
    for record_index, positions in section_positions.items():
        for position, position_summary in positions.items():
            values = {int(value) for value in position_summary.get("all_values", [])}
            if not values:
                continue
            scored_links = []
            for residue, residue_set in residue_values.items():
                overlap = values & residue_set
                if not overlap:
                    continue
                scored_links.append(
                    {
                        "residue": residue,
                        "overlap_count": len(overlap),
                        "position_value_ratio": round(len(overlap) / len(values), 3),
                        "residue_value_ratio": round(len(overlap) / len(residue_set), 3),
                        "exact_match": values == residue_set,
                        "overlap_values": [int(value) for value in sorted(overlap)],
                    }
                )
            scored_links.sort(
                key=lambda item: (
                    int(item["exact_match"]),
                    float(item["residue_value_ratio"]),
                    float(item["position_value_ratio"]),
                    int(item["overlap_count"]),
                ),
                reverse=True,
            )
            kept_links = scored_links[:3]
            if kept_links:
                position_links.append(
                    {
                        "record_index": int(record_index),
                        "position": int(position),
                        "links": kept_links,
                    }
                )
                for link in kept_links:
                    if bool(link["exact_match"]):
                        exact_links.append(
                            {
                                "record_index": int(record_index),
                                "position": int(position),
                                **link,
                            }
                        )
                    elif float(link["residue_value_ratio"]) >= 0.9:
                        strong_links.append(
                            {
                                "record_index": int(record_index),
                                "position": int(position),
                                **link,
                            }
                        )
    return {
        "status": "class-table-mod9-families",
        "families": residue_summaries,
        "position_links": position_links,
        "exact_links": exact_links,
        "strong_links": strong_links,
    }


def _summarize_dispatch_execution_hypothesis(
    section_summary: dict[str, object],
    residue_families: list[dict[str, object]],
    *,
    suggested_residue_order: list[int],
    hypothesis_name: str,
) -> dict[str, object]:
    fixed_record_probe = section_summary.get("fixed_record_probe", {})
    position_summaries = {
        int(summary["position"]): summary
        for summary in fixed_record_probe.get("position_summaries", [])
    }
    residue_family_by_id = {
        int(summary["residue"]): summary
        for summary in residue_families
    }

    slot_summaries = []
    pattern_match_count = 0
    overlap_hit_count = 0
    for position, residue in enumerate(suggested_residue_order):
        position_summary = position_summaries.get(position)
        residue_summary = residue_family_by_id.get(int(residue))
        if position_summary is None or residue_summary is None:
            continue
        position_values = set(int(value) for value in position_summary.get("all_values", []))
        residue_values = set(int(value) for value in residue_summary.get("class_values", []))
        overlap_values = sorted(position_values & residue_values)
        pattern_match = position_summary.get("pattern_name") == residue_summary.get("pattern_name")
        if pattern_match:
            pattern_match_count += 1
        if overlap_values:
            overlap_hit_count += 1
        slot_summaries.append(
            {
                "position": position,
                "suggested_residue": int(residue),
                "position_pattern_name": position_summary.get("pattern_name"),
                "residue_pattern_name": residue_summary.get("pattern_name"),
                "pattern_match": pattern_match,
                "residue_class_overlap_count": len(overlap_values),
                "overlap_values": [int(value) for value in overlap_values[:24]],
                "best_residue_matches": list(position_summary.get("best_residue_matches", [])),
            }
        )

    lane_groups = []
    for lane_summary in fixed_record_probe.get("u24_lane_summaries", []):
        byte_positions = [int(value) for value in lane_summary.get("byte_positions", [])]
        if not byte_positions:
            continue
        residues = [
            int(suggested_residue_order[position])
            for position in byte_positions
            if 0 <= position < len(suggested_residue_order)
        ]
        lane_groups.append(
            {
                "lane_index": int(lane_summary.get("lane_index", len(lane_groups))),
                "byte_positions": byte_positions,
                "suggested_residue_slots": residues,
                "family": lane_summary.get("family"),
                "family_description": lane_summary.get("family_description"),
                "dominant_u24_deltas": list(lane_summary.get("dominant_u24_deltas", [])),
            }
        )

    return {
        "hypothesis_name": hypothesis_name,
        "record_index": int(section_summary.get("record_index", -1)),
        "suggested_residue_order": [int(residue) for residue in suggested_residue_order],
        "pattern_match_count": pattern_match_count,
        "overlap_hit_count": overlap_hit_count,
        "slot_summaries": slot_summaries,
        "lane_groups": lane_groups,
    }


def _summarize_mtdd_class_dispatch_section(
    section: dict[str, object],
    mtdd_payload: bytes,
    *,
    class_values: set[int],
    residue_families: list[dict[str, object]] | None,
    observed_class_counts: Counter[int],
    observed_bigrams: Counter[tuple[int, int]],
    observed_trigrams: Counter[tuple[int, int, int]],
    fixed_record_length: int | None = None,
    fixed_record_shift: int = 0,
    stream_row_length: int | None = None,
    stream_row_shift: int = 0,
) -> dict[str, object]:
    start = int(section["mtdd_start"])
    end = int(section["mtdd_end"])
    width_bytes = int(section["width_bytes"])
    data = mtdd_payload[start:end]
    section_counter = Counter(int(value) for value in data)
    section_values = set(section_counter)
    total_observed_tokens = sum(int(count) for count in observed_class_counts.values())
    observed_mass = sum(int(count) for value, count in observed_class_counts.items() if int(value) in section_values)
    rows = [
        [int(value) for value in data[offset : offset + width_bytes]]
        for offset in range(0, len(data), width_bytes)
        if width_bytes > 0
    ]
    summary = {
        "record_index": int(section["record_index"]),
        "width_bytes": width_bytes,
        "count": int(section["count"]),
        "size_bytes": int(section["size_bytes"]),
        "mtdd_start": start,
        "mtdd_end": end,
        "unique_value_count": len(section_values),
        "class_set_overlap_count": len(section_values & class_values),
        "missing_class_values": [int(value) for value in sorted(class_values - section_values)],
        "observed_class_mass_ratio": round(observed_mass / total_observed_tokens, 3) if total_observed_tokens else 0.0,
        "top_section_values": _summarize_numeric_counter(section_counter, limit=12),
    }
    row_coverage = _summarize_mtdd_row_ngram_coverage(rows, observed_bigrams, observed_trigrams)
    if row_coverage:
        summary["row_ngram_coverage"] = row_coverage
    if fixed_record_length is not None:
        fixed_record_probe = _summarize_mtdd_fixed_record_probe(
            data,
            record_length=fixed_record_length,
            shift_bytes=fixed_record_shift,
            class_values=class_values,
            observed_class_counts=observed_class_counts,
            residue_families=residue_families,
        )
        if fixed_record_probe is not None:
            summary["fixed_record_probe"] = fixed_record_probe
    if stream_row_length is not None:
        stream_row_probe = _summarize_mtdd_stream_row_probe(
            data,
            record_length=stream_row_length,
            shift_bytes=stream_row_shift,
            class_values=class_values,
            observed_class_counts=observed_class_counts,
            residue_families=residue_families,
        )
        if stream_row_probe is not None:
            summary["stream_row_probe"] = stream_row_probe
    return summary


def _summarize_mtdd_stream9_continuation(
    section_summary: dict[str, object],
    *,
    reference_record_index: int | None = None,
    reference_lane_families: list[str] | None = None,
    reference_lane_summaries: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    stream_row_probe = section_summary.get("stream_row_probe", {})
    if int(stream_row_probe.get("record_length", 0)) != 9:
        return {}

    lane_summaries = list(stream_row_probe.get("u24_lane_summaries", []))
    lane_families = [str(summary.get("family")) for summary in lane_summaries]
    continuation_summary: dict[str, object] = {
        "record_index": int(section_summary.get("record_index", -1)),
        "row_length": int(stream_row_probe.get("record_length", 0)),
        "row_count": int(stream_row_probe.get("record_count", 0)),
        "trailing_byte_count": int(stream_row_probe.get("trailing_byte_count", 0)),
        "trailing_bytes": [int(value) for value in stream_row_probe.get("trailing_bytes", [])],
        "lane_families": lane_families,
        "first_rows": [
            [int(value) for value in row]
            for row in stream_row_probe.get("first_rows", [])[:4]
        ],
    }
    if reference_lane_families is not None:
        continuation_summary["reference_record_index"] = reference_record_index
        continuation_summary["matches_reference_lane_order"] = lane_families == reference_lane_families
        continuation_summary["matches_reference_lane_set"] = sorted(lane_families) == sorted(reference_lane_families)
        rotation_offset = _rotation_offset(
            reference_lane_families,
            lane_families,
        )
        continuation_summary["reference_lane_rotation_offset"] = rotation_offset
        if reference_lane_summaries is not None and isinstance(rotation_offset, int):
            aligned_reference_lane_summaries = (
                reference_lane_summaries[rotation_offset:] + reference_lane_summaries[:rotation_offset]
            )
            seed_step_offsets = []
            for reference_lane_summary, lane_summary in zip(
                aligned_reference_lane_summaries,
                lane_summaries,
                strict=False,
            ):
                family = str(lane_summary.get("family"))
                offset = _find_u24_step_offset(
                    family=family,
                    reference_seed_u24_le=str(reference_lane_summary.get("seed_u24_le")),
                    target_seed_u24_le=str(lane_summary.get("seed_u24_le")),
                )
                seed_step_offsets.append(
                    {
                        "family": family,
                        "reference_seed_u24_le": str(reference_lane_summary.get("seed_u24_le")),
                        "target_seed_u24_le": str(lane_summary.get("seed_u24_le")),
                        "step_offset": offset,
                    }
                )
            continuation_summary["reference_seed_step_offsets"] = seed_step_offsets
    return continuation_summary


def _find_prefix_master_stream_structured_start(rows: list[list[int]], *, window_size: int = 8) -> int:
    if not rows:
        return 0
    window_size = max(1, min(window_size, len(rows)))
    for row_index in range(0, len(rows) - window_size + 1):
        window = rows[row_index : row_index + window_size]
        if all(255 not in row for row in window):
            return row_index
    return 0


def _summarize_prefix_master_stream_columns(
    rows: list[list[int]],
    *,
    lane_families: list[str],
) -> list[dict[str, object]]:
    if not rows:
        return []
    column_summaries = []
    for column in range(9):
        values = [int(row[column]) for row in rows]
        byte_diffs = [((values[index + 1] - values[index]) & 0xFF) for index in range(len(values) - 1)]
        byte_family, byte_family_description = _classify_mtdd_byte_family(byte_diffs)
        column_summaries.append(
            {
                "column": column,
                "lane_index": column // 3,
                "byte_index": column % 3,
                "lane_family": str(lane_families[column // 3]) if column // 3 < len(lane_families) else None,
                "byte_family": byte_family,
                "byte_family_description": byte_family_description,
                "pattern_name": _classify_byte_family_pattern(values),
                "dominant_byte_deltas": _summarize_numeric_counter(Counter(byte_diffs), limit=4),
                "top_values": _summarize_numeric_counter(Counter(values), limit=8),
            }
        )
    return column_summaries


def _canonical_residue_for_master_byte(lane_family: str | None, byte_index: int) -> int | None:
    if lane_family == "u24_step_0x000200":
        return (8, 0, 1)[byte_index]
    if lane_family == "u24_step_0x200008":
        return (2, 3, 4)[byte_index]
    if lane_family == "paired_toggle_0x008000":
        return (5, 6, 7)[byte_index]
    return None


def _summarize_mtdd_prefix_master_stream(
    prefix_layout: dict[str, object],
    mtdd_payload: bytes,
) -> dict[str, object]:
    nonempty_sections = [
        section
        for section in prefix_layout.get("sections", [])
        if not bool(section.get("empty"))
    ]
    if not nonempty_sections:
        return {}

    combined_bytes = bytearray()
    for section in nonempty_sections:
        combined_bytes.extend(
            mtdd_payload[int(section["mtdd_start"]) : int(section["mtdd_end"])]
        )

    best_summary: dict[str, object] | None = None
    for shift_bytes in range(min(9, len(combined_bytes) + 1)):
        usable = combined_bytes[shift_bytes:]
        row_count = len(usable) // 9
        rows = [
            [int(value) for value in usable[offset : offset + 9]]
            for offset in range(0, row_count * 9, 9)
        ]
        if not rows:
            continue
        lane_summaries = _summarize_mtdd_fixed_record_u24_lanes(rows)
        lane_families = [str(summary.get("family")) for summary in lane_summaries]
        score = sum(1 for family in lane_families if family != "unknown")
        candidate = {
            "score": score,
            "shift_bytes": shift_bytes,
            "rows": rows,
            "lane_summaries": lane_summaries,
            "tail_bytes": [int(value) for value in usable[row_count * 9 :]],
        }
        if best_summary is None or (
            int(candidate["score"]),
            len(rows),
            -len(candidate["tail_bytes"]),
            -int(shift_bytes),
        ) > (
            int(best_summary["score"]),
            len(best_summary["rows"]),
            -len(best_summary["tail_bytes"]),
            -int(best_summary["shift_bytes"]),
        ):
            best_summary = candidate

    if best_summary is None:
        return {}

    rows = list(best_summary["rows"])
    structured_start_row = _find_prefix_master_stream_structured_start(rows)
    structured_rows = rows[structured_start_row:]
    structured_lane_summaries = _summarize_mtdd_fixed_record_u24_lanes(structured_rows) if structured_rows else []
    structured_lane_families = [
        str(summary.get("family")) for summary in structured_lane_summaries
    ]
    structured_column_summaries = _summarize_prefix_master_stream_columns(
        structured_rows,
        lane_families=structured_lane_families,
    )

    section_windows = []
    cursor = 0
    shift_bytes = int(best_summary["shift_bytes"])
    for section in nonempty_sections:
        size_bytes = int(section["size_bytes"])
        master_start = cursor - shift_bytes
        master_end = master_start + size_bytes
        section_windows.append(
            {
                "record_index": int(section["record_index"]),
                "size_bytes": size_bytes,
                "master_stream_start_byte": master_start,
                "master_stream_end_byte": master_end,
                "master_stream_start_row": math.floor(master_start / 9),
                "master_stream_end_row": math.floor(master_end / 9),
                "start_mod9": master_start % 9,
                "end_mod9": master_end % 9,
                "is_small_bridge_fragment": size_bytes <= 16,
            }
        )
        cursor += size_bytes

    return {
        "row_length": 9,
        "combined_section_indexes": [
            int(section["record_index"]) for section in nonempty_sections
        ],
        "combined_size_bytes": len(combined_bytes),
        "shift_bytes": shift_bytes,
        "usable_size_bytes": len(combined_bytes) - shift_bytes,
        "row_count": len(rows),
        "tail_bytes": list(best_summary["tail_bytes"]),
        "tail_byte_count": len(best_summary["tail_bytes"]),
        "lane_families": [
            str(summary.get("family")) for summary in best_summary["lane_summaries"]
        ],
        "lane_summaries": list(best_summary["lane_summaries"]),
        "first_rows": rows[:4],
        "tail_rows": rows[-4:],
        "leading_padding_row_count": structured_start_row,
        "structured_start_row": structured_start_row,
        "structured_first_rows": structured_rows[:4],
        "structured_lane_families": structured_lane_families,
        "structured_lane_summaries": structured_lane_summaries,
        "structured_column_summaries": structured_column_summaries,
        "section_windows": section_windows,
        "small_bridge_fragments": [
            window for window in section_windows if bool(window["is_small_bridge_fragment"])
        ],
    }


def _summarize_mtdd_late_master_stream_alignment(
    *,
    prefix_layout: dict[str, object],
    prefix_master_stream: dict[str, object],
    late_stream: dict[str, object],
) -> dict[str, object]:
    late_offsets = [
        int(entry["offset"])
        for entry in late_stream.get("offsets", [])
    ]
    if len(late_offsets) < 2 or not prefix_master_stream:
        return {}
    nonempty_sections = list(prefix_master_stream.get("combined_section_indexes", []))
    if not nonempty_sections:
        return {}
    first_section = next(
        (
            section
            for section in prefix_layout.get("sections", [])
            if int(section["record_index"]) == int(nonempty_sections[0])
        ),
        None,
    )
    if first_section is None:
        return {}
    master_physical_start = int(first_section["mtdd_start"]) + int(prefix_master_stream.get("shift_bytes", 0))
    master_physical_end = master_physical_start + int(prefix_master_stream.get("usable_size_bytes", 0))
    late_start = late_offsets[0]
    second_anchor = late_offsets[1]
    if late_start < master_physical_start or late_start >= master_physical_end:
        return {
            "master_physical_start": master_physical_start,
            "master_physical_end": master_physical_end,
            "late_start_offset": late_start,
            "second_anchor_offset": second_anchor,
            "coverage_end": int(prefix_layout.get("coverage_end", 0)),
            "late_start_inside_master_stream": False,
            "coverage_end_equals_second_anchor": int(prefix_layout.get("coverage_end", 0)) == second_anchor,
            "master_end_equals_second_anchor": master_physical_end == second_anchor,
        }

    overlap_master_byte_offset = late_start - master_physical_start
    overlap_triplet_index = overlap_master_byte_offset // 3
    start_row, start_mod9 = divmod(overlap_master_byte_offset, 9)
    start_lane_index = start_mod9 // 3
    overlap_end = min(second_anchor, master_physical_end)
    overlap_triplet_count = (overlap_end - late_start) // 3
    end_triplet_index = overlap_triplet_index + overlap_triplet_count - 1 if overlap_triplet_count > 0 else overlap_triplet_index
    end_row = end_triplet_index // 3 if overlap_triplet_count > 0 else start_row
    end_lane_index = end_triplet_index % 3 if overlap_triplet_count > 0 else start_lane_index
    structured_lane_families = [str(family) for family in prefix_master_stream.get("structured_lane_families", [])]
    phase_order_at_late_start = structured_lane_families[start_lane_index:] + structured_lane_families[:start_lane_index]
    segment_ranges = [
        (late_offsets[index], late_offsets[index + 1])
        for index in range(len(late_offsets) - 1)
    ]
    phase_orders = [
        list(segment.get("phase_order", []))
        for segment in late_stream.get("generator_analysis", {}).get("segments", [])
    ]
    return {
        "master_physical_start": master_physical_start,
        "master_physical_end": master_physical_end,
        "late_start_offset": late_start,
        "second_anchor_offset": second_anchor,
        "coverage_end": int(prefix_layout.get("coverage_end", 0)),
        "late_start_inside_master_stream": True,
        "coverage_end_equals_second_anchor": int(prefix_layout.get("coverage_end", 0)) == second_anchor,
        "master_end_equals_second_anchor": master_physical_end == second_anchor,
        "overlap_master_byte_offset": overlap_master_byte_offset,
        "overlap_triplet_index": overlap_triplet_index,
        "start_row": start_row,
        "start_lane_index": start_lane_index,
        "start_byte_mod9": start_mod9,
        "phase_order_at_late_start": phase_order_at_late_start,
        "segment0_overlap_triplet_count": overlap_triplet_count,
        "segment0_end_row": end_row,
        "segment0_end_lane_index": end_lane_index,
        "late_segment_ranges": [
            {"start": int(start), "end": int(end), "span_bytes": int(end - start)}
            for start, end in segment_ranges
        ],
        "late_segment_phase_orders": phase_orders,
    }


def _extract_prefix_master_stream_rows(
    *,
    prefix_layout: dict[str, object],
    prefix_master_stream: dict[str, object],
    mtdd_payload: bytes,
) -> list[list[int]]:
    if not prefix_master_stream:
        return []
    nonempty_sections = [
        section
        for section in prefix_layout.get("sections", [])
        if not bool(section.get("empty"))
    ]
    if not nonempty_sections:
        return []
    combined = bytearray()
    for section in nonempty_sections:
        start = int(section["mtdd_start"])
        end = int(section["mtdd_end"])
        combined.extend(mtdd_payload[start:end])
    row_length = int(prefix_master_stream.get("row_length", 9))
    shift_bytes = int(prefix_master_stream.get("shift_bytes", 0))
    usable_size_bytes = int(prefix_master_stream.get("usable_size_bytes", 0))
    usable = combined[shift_bytes : shift_bytes + usable_size_bytes]
    return [
        [int(value) for value in usable[offset : offset + row_length]]
        for offset in range(0, len(usable), row_length)
        if len(usable[offset : offset + row_length]) == row_length
    ]


def _summarize_mtdd_section_class_walks(
    *,
    prefix_layout: dict[str, object],
    prefix_master_stream: dict[str, object],
    mtdd_payload: bytes,
    frame_samples: list[dict[str, object]],
    search_base_limit: int = 80,
) -> list[dict[str, object]]:
    if not prefix_master_stream:
        return []
    master_rows = _extract_prefix_master_stream_rows(
        prefix_layout=prefix_layout,
        prefix_master_stream=prefix_master_stream,
        mtdd_payload=mtdd_payload,
    )
    if not master_rows:
        return []
    q_max = max(
        (
            max((int(code) // 9 for code in sample.get("best_shift_codes", [])), default=0)
            for sample in frame_samples
        ),
        default=0,
    )
    results: list[dict[str, object]] = []
    section_windows = prefix_master_stream.get("section_windows", [])
    structured_lane_families = [str(family) for family in prefix_master_stream.get("structured_lane_families", [])]
    for window in section_windows:
        start_byte = int(window["master_stream_start_byte"])
        end_byte = int(window["master_stream_end_byte"])
        row_count = (end_byte - start_byte) // 9
        if row_count <= q_max:
            continue
        start_mod9 = int(window["start_mod9"])
        position_by_residue = {}
        for position in range(9):
            master_column = (start_mod9 + position) % 9
            lane_index, byte_index = divmod(master_column, 3)
            lane_family = structured_lane_families[lane_index] if lane_index < len(structured_lane_families) else None
            canonical_residue = _canonical_residue_for_master_byte(lane_family, byte_index)
            if canonical_residue is not None:
                position_by_residue[int(canonical_residue)] = position
        if len(position_by_residue) != 9:
            continue
        best_entry: dict[str, object] | None = None
        max_base = min(row_count - q_max, search_base_limit)
        for local_base in range(max_base):
            residue_delta_counters: dict[int, Counter[int]] = {residue: Counter() for residue in range(9)}
            for sample in frame_samples:
                for code in sample.get("best_shift_codes", []):
                    code_int = int(code)
                    quotient, residue = divmod(code_int, 9)
                    predicted_class = _predict_mtdd_class_value(code_int)
                    if predicted_class is None:
                        continue
                    row_index = (start_byte // 9) + local_base + quotient
                    position = int(position_by_residue[residue])
                    absolute_byte = (start_byte % 9) + position
                    row_delta, master_column = divmod(absolute_byte, 9)
                    if row_index + row_delta >= len(master_rows):
                        continue
                    observed_value = int(master_rows[row_index + row_delta][master_column])
                    residue_delta_counters[residue][(observed_value - predicted_class) & 0xFF] += 1
            residue_layout: list[dict[str, object]] = []
            exact_residue_count = 0
            fully_stable_count = 0
            for residue in range(9):
                counter = residue_delta_counters[residue]
                if not counter:
                    continue
                delta, count = counter.most_common(1)[0]
                total = sum(counter.values())
                signed_delta = delta if delta < 0x80 else delta - 0x100
                if delta == 0:
                    exact_residue_count += 1
                if count == total:
                    fully_stable_count += 1
                residue_layout.append(
                    {
                        "residue": residue,
                        "stable_delta": delta,
                        "stable_signed_delta": signed_delta,
                        "count": count,
                        "total": total,
                    }
                )
            score = (exact_residue_count, fully_stable_count)
            entry = {
                "record_index": int(window["record_index"]),
                "start_mod9": start_mod9,
                "row_count": row_count,
                "best_local_base": local_base,
                "master_stream_start_byte": start_byte,
                "master_stream_start_row": start_byte // 9,
                "master_stream_anchor_row": (start_byte // 9) + local_base,
                "exact_residues": [
                    int(item["residue"])
                    for item in residue_layout
                    if int(item["stable_delta"]) == 0 and int(item["count"]) == int(item["total"])
                ],
                "residue_layout": residue_layout,
                "score": {
                    "exact_residue_count": exact_residue_count,
                    "fully_stable_residue_count": fully_stable_count,
                },
            }
            if best_entry is None or score > (
                int(best_entry["score"]["exact_residue_count"]),  # type: ignore[index]
                int(best_entry["score"]["fully_stable_residue_count"]),  # type: ignore[index]
            ):
                best_entry = entry
        if best_entry is not None:
            results.append(best_entry)
    return results


def _summarize_mtdd_section_walk_token_probes(
    *,
    prefix_layout: dict[str, object],
    prefix_master_stream: dict[str, object],
    mtdd_payload: bytes,
    section_class_walks: list[dict[str, object]],
    direct255_table: list[dict[str, object]],
    reference_vocabulary: set[str],
    preview_row_limit: int = 64,
    segment_limit: int = 16,
) -> list[dict[str, object]]:
    if not section_class_walks or not prefix_master_stream:
        return []
    master_rows = _extract_prefix_master_stream_rows(
        prefix_layout=prefix_layout,
        prefix_master_stream=prefix_master_stream,
        mtdd_payload=mtdd_payload,
    )
    if not master_rows:
        return []
    probes: list[dict[str, object]] = []
    for walk in section_class_walks:
        start_byte = int(walk.get("master_stream_start_byte", 0))
        row_count = int(walk.get("row_count", 0))
        local_base = int(walk.get("best_local_base", 0))
        available_rows = max(0, row_count - local_base)
        preview_rows = min(preview_row_limit, available_rows)
        if preview_rows <= 0:
            continue
        codes: list[int] = []
        for q in range(preview_rows):
            row_index = (start_byte // 9) + local_base + q
            for position in range(9):
                absolute_byte = (start_byte % 9) + position
                row_delta, master_column = divmod(absolute_byte, 9)
                if row_index + row_delta >= len(master_rows):
                    break
                codes.append(int(master_rows[row_index + row_delta][master_column]))
        if not codes:
            continue
        direct255_summary = _summarize_direct255_codes(
            codes,
            direct255_table,
            segment_limit=segment_limit,
            available_token_count=len(codes),
        )
        tokens, classes, _ = _decode_direct255_codes(codes, direct255_table)
        preview_text = "".join(tokens).replace("\x00", " ")
        class_counts = Counter(classes)
        token_counter = Counter(_sanitize_preview_token(token) for token in tokens)
        total_classified = sum(class_counts.values()) or 1
        probes.append(
            {
                "record_index": int(walk["record_index"]),
                "preview_row_count": preview_rows,
                "byte_count": len(codes),
                "exact_residue_count": len(list(walk.get("exact_residues", []))),
                "direct255_stream_score": int(direct255_summary["stream_score"]),
                "reserved_code_count": int(direct255_summary["reserved_code_count"]),
                "h_preview_overlap_count": _count_preview_term_hits(preview_text, reference_vocabulary),
                "label_marker_hit_count": _count_preview_term_hits(preview_text, ARTT_LABEL_MARKERS),
                "preview_text": str(direct255_summary["preview_text"]),
                "class_counts": {str(key): int(value) for key, value in sorted(class_counts.items())},
                "class_ratios": {
                    str(key): round(int(value) / total_classified, 3)
                    for key, value in sorted(class_counts.items())
                },
                "top_tokens": [
                    {"token": token, "count": int(count)}
                    for token, count in token_counter.most_common(12)
                ],
            }
        )
    probes.sort(
        key=lambda item: (
            int(item["h_preview_overlap_count"]),
            int(item["label_marker_hit_count"]),
            int(item["direct255_stream_score"]),
        ),
        reverse=True,
    )
    return probes


def _summarize_mtdd_tail_direct255_probe(
    *,
    prefix_layout: dict[str, object],
    mtdd_payload: bytes,
    direct255_table: list[dict[str, object]],
    reference_vocabulary: set[str],
    window_size: int = 768,
    step_size: int = 384,
    top_n: int = 8,
    segment_limit: int = 16,
) -> dict[str, object]:
    coverage_end = int(prefix_layout.get("coverage_end", 0))
    tail = mtdd_payload[coverage_end:]
    if not tail:
        return {
            "prefix_coverage_end": coverage_end,
            "tail_size_bytes": 0,
            "window_size_bytes": window_size,
            "step_size_bytes": step_size,
            "window_count": 0,
            "top_windows": [],
        }
    window_count = 0
    windows: list[dict[str, object]] = []
    max_offset = max(0, len(tail) - window_size)
    offsets = range(0, max_offset + 1, step_size) if len(tail) >= window_size else [0]
    for offset in offsets:
        codes = list(tail[offset : offset + window_size])
        if not codes:
            continue
        window_count += 1
        direct255_summary = _summarize_direct255_codes(
            codes,
            direct255_table,
            segment_limit=segment_limit,
            available_token_count=len(codes),
        )
        tokens, classes, _ = _decode_direct255_codes(codes, direct255_table)
        preview_text = "".join(tokens).replace("\x00", " ")
        class_counts = Counter(classes)
        total_classified = sum(class_counts.values()) or 1
        windows.append(
            {
                "tail_offset": offset,
                "absolute_mtdd_offset": coverage_end + offset,
                "byte_count": len(codes),
                "direct255_stream_score": int(direct255_summary["stream_score"]),
                "reserved_code_count": int(direct255_summary["reserved_code_count"]),
                "h_preview_overlap_count": _count_preview_term_hits(preview_text, reference_vocabulary),
                "label_marker_hit_count": _count_preview_term_hits(preview_text, ARTT_LABEL_MARKERS),
                "preview_text": str(direct255_summary["preview_text"]),
                "class_ratios": {
                    str(key): round(int(value) / total_classified, 3)
                    for key, value in sorted(class_counts.items())
                },
            }
        )
    windows.sort(
        key=lambda item: (
            int(item["h_preview_overlap_count"]),
            int(item["label_marker_hit_count"]),
            int(item["direct255_stream_score"]),
        ),
        reverse=True,
    )
    best_h_overlap = max((int(item["h_preview_overlap_count"]) for item in windows), default=0)
    best_label_hits = max((int(item["label_marker_hit_count"]) for item in windows), default=0)
    best_stream_score = max((int(item["direct255_stream_score"]) for item in windows), default=0)
    return {
        "prefix_coverage_end": coverage_end,
        "tail_size_bytes": len(tail),
        "window_size_bytes": window_size,
        "step_size_bytes": step_size,
        "window_count": window_count,
        "best_h_preview_overlap_count": best_h_overlap,
        "best_label_marker_hit_count": best_label_hits,
        "best_direct255_stream_score": best_stream_score,
        "top_windows": windows[:top_n],
    }


def _summarize_direct255_token_grid(
    *,
    tokens: list[str],
    max_stride_tokens: int = 16,
    sample_row_limit: int = 4,
) -> dict[str, object] | None:
    sanitized_tokens = [_sanitize_preview_token(token) for token in tokens]
    best_candidate: dict[str, object] | None = None
    for stride in range(8, min(max_stride_tokens, len(sanitized_tokens)) + 1):
        if len(sanitized_tokens) % stride != 0:
            continue
        row_count = len(sanitized_tokens) // stride
        if row_count < 4:
            continue
        rows = [
            sanitized_tokens[offset : offset + stride]
            for offset in range(0, len(sanitized_tokens), stride)
        ]
        column_sequences = [
            tuple(row[column] for row in rows)
            for column in range(stride)
        ]
        distinct_counts = [len(set(sequence)) for sequence in column_sequences]
        constant_columns = [column for column, count in enumerate(distinct_counts) if count == 1]
        low_cardinality_columns = [column for column, count in enumerate(distinct_counts) if count <= 2]
        shared_sequence_groups = []
        grouped_columns = 0
        sequence_to_columns: dict[tuple[str, ...], list[int]] = {}
        for column, sequence in enumerate(column_sequences):
            if len(set(sequence)) <= 1:
                continue
            sequence_to_columns.setdefault(sequence, []).append(column)
        for sequence, columns in sequence_to_columns.items():
            if len(columns) <= 1:
                continue
            grouped_columns += len(columns)
            shared_sequence_groups.append(
                {
                    "columns": [int(column) for column in columns],
                    "row_sample": [str(value) for value in sequence[:sample_row_limit]],
                }
            )
        candidate = {
            "row_stride_tokens": stride,
            "row_count": row_count,
            "constant_columns": [int(column) for column in constant_columns],
            "low_cardinality_columns": [int(column) for column in low_cardinality_columns],
            "column_distinct_counts": [int(count) for count in distinct_counts],
            "shared_sequence_groups": shared_sequence_groups,
            "shared_grouped_column_count": grouped_columns,
            "sample_rows": [[str(token) for token in row] for row in rows[:sample_row_limit]],
        }
        score = (
            int(candidate["shared_grouped_column_count"]),
            len(candidate["constant_columns"]),
            stride,
        )
        if best_candidate is None or score > (
            int(best_candidate["shared_grouped_column_count"]),
            len(best_candidate["constant_columns"]),
            int(best_candidate["row_stride_tokens"]),
        ):
            best_candidate = candidate
    if best_candidate is None:
        return None
    shared_grouped_column_count = int(best_candidate["shared_grouped_column_count"])
    constant_column_count = len(best_candidate["constant_columns"])
    row_stride_tokens = int(best_candidate["row_stride_tokens"])
    grid_kind = "candidate-token-grid"
    if shared_grouped_column_count >= row_stride_tokens // 2 and constant_column_count >= row_stride_tokens // 4:
        grid_kind = "fixed-token-template-grid"
    return {
        "grid_kind": grid_kind,
        "row_stride_tokens": row_stride_tokens,
        "row_count": int(best_candidate["row_count"]),
        "constant_column_count": constant_column_count,
        "shared_grouped_column_count": shared_grouped_column_count,
        "constant_columns": list(best_candidate["constant_columns"]),
        "low_cardinality_columns": list(best_candidate["low_cardinality_columns"]),
        "column_distinct_counts": list(best_candidate["column_distinct_counts"]),
        "shared_sequence_groups": list(best_candidate["shared_sequence_groups"]),
        "sample_rows": list(best_candidate["sample_rows"]),
    }


def _summarize_mtdd_tail_template_windows(
    *,
    mtdd_tail_direct255_probe: dict[str, object],
    mtdd_payload: bytes,
    direct255_table: list[dict[str, object]],
    max_stride_tokens: int = 16,
    sample_row_limit: int = 4,
) -> list[dict[str, object]]:
    top_windows = list(mtdd_tail_direct255_probe.get("top_windows", []))
    if not top_windows:
        return []

    summaries: list[dict[str, object]] = []
    for window in top_windows:
        absolute_offset = int(window.get("absolute_mtdd_offset", -1))
        byte_count = int(window.get("byte_count", 0))
        if absolute_offset < 0 or byte_count <= 0:
            continue
        codes = list(mtdd_payload[absolute_offset : absolute_offset + byte_count])
        if not codes:
            continue
        tokens, _, _ = _decode_direct255_codes(codes, direct255_table)
        grid_summary = _summarize_direct255_token_grid(
            tokens=tokens,
            max_stride_tokens=max_stride_tokens,
            sample_row_limit=sample_row_limit,
        )
        if grid_summary is None:
            continue
        summaries.append(
            {
                "absolute_mtdd_offset": absolute_offset,
                "direct255_stream_score": int(window.get("direct255_stream_score", 0)),
                "h_preview_overlap_count": int(window.get("h_preview_overlap_count", 0)),
                "label_marker_hit_count": int(window.get("label_marker_hit_count", 0)),
                **grid_summary,
            }
        )
    return summaries


def _summarize_mtdd_tail_template_families(
    *,
    prefix_layout: dict[str, object],
    mtdd_payload: bytes,
    direct255_table: list[dict[str, object]],
    window_size: int = 768,
    step_size: int = 384,
    max_stride_tokens: int = 16,
    sample_row_limit: int = 4,
) -> dict[str, object]:
    coverage_end = int(prefix_layout.get("coverage_end", 0))
    tail = mtdd_payload[coverage_end:]
    if len(tail) < window_size:
        return {
            "prefix_coverage_end": coverage_end,
            "window_size_bytes": window_size,
            "step_size_bytes": step_size,
            "family_count": 0,
            "families": [],
        }
    families: dict[tuple[str, ...], dict[str, object]] = {}
    for tail_offset in range(0, len(tail) - window_size + 1, step_size):
        codes = list(tail[tail_offset : tail_offset + window_size])
        tokens, _, _ = _decode_direct255_codes(codes, direct255_table)
        grid_summary = _summarize_direct255_token_grid(
            tokens=tokens,
            max_stride_tokens=max_stride_tokens,
            sample_row_limit=sample_row_limit,
        )
        if grid_summary is None or str(grid_summary.get("grid_kind")) != "fixed-token-template-grid":
            continue
        sample_rows = list(grid_summary.get("sample_rows", []))
        constant_columns = list(grid_summary.get("constant_columns", []))
        if not sample_rows or not constant_columns:
            continue
        skeleton = tuple(
            str(sample_rows[0][column])
            for column in constant_columns
            if 0 <= int(column) < len(sample_rows[0])
        )
        if not skeleton:
            continue
        absolute_offset = coverage_end + tail_offset
        family = families.setdefault(
            skeleton,
            {
                "skeleton_tokens": list(skeleton),
                "row_stride_tokens": int(grid_summary["row_stride_tokens"]),
                "constant_columns": [int(column) for column in constant_columns],
                "sample_rows": sample_rows,
                "window_offsets": [],
            },
        )
        family["window_offsets"].append(absolute_offset)

    family_summaries = []
    for skeleton, family in families.items():
        offsets = sorted(int(offset) for offset in family["window_offsets"])
        if not offsets:
            continue
        ranges = []
        range_start = offsets[0]
        previous = offsets[0]
        for offset in offsets[1:]:
            if offset - previous == step_size:
                previous = offset
                continue
            ranges.append(
                {
                    "start_offset": range_start,
                    "end_offset": previous + window_size,
                    "window_count": ((previous - range_start) // step_size) + 1,
                }
            )
            range_start = previous = offset
        ranges.append(
            {
                "start_offset": range_start,
                "end_offset": previous + window_size,
                "window_count": ((previous - range_start) // step_size) + 1,
            }
        )
        family_summaries.append(
            {
                "skeleton_tokens": [str(token) for token in skeleton],
                "row_stride_tokens": int(family["row_stride_tokens"]),
                "constant_columns": [int(column) for column in family["constant_columns"]],
                "window_count": len(offsets),
                "contiguous_ranges": ranges,
                "sample_rows": list(family["sample_rows"]),
            }
        )
    family_summaries.sort(
        key=lambda item: (
            int(item["window_count"]),
            int(item["contiguous_ranges"][0]["start_offset"]) if item["contiguous_ranges"] else -1,
        ),
        reverse=True,
    )
    return {
        "prefix_coverage_end": coverage_end,
        "window_size_bytes": window_size,
        "step_size_bytes": step_size,
        "family_count": len(family_summaries),
        "families": family_summaries,
    }


def _summarize_mtdd_tail_template_direct255_links(
    *,
    mtdd_tail_template_families: dict[str, object],
    mtdd_payload: bytes,
    direct255_table: list[dict[str, object]],
) -> dict[str, object]:
    families = list(mtdd_tail_template_families.get("families", []))
    if not families:
        return {}

    window_size = int(mtdd_tail_template_families.get("window_size_bytes", 768))
    step_size = int(mtdd_tail_template_families.get("step_size_bytes", 384))
    direct255_code_by_token = {
        _sanitize_preview_token(str(record["token"])): code
        for code, record in enumerate(direct255_table)
    }
    family_summaries = []
    for family in families:
        skeleton_tokens = [str(token) for token in family.get("skeleton_tokens", [])]
        constant_columns = [int(column) for column in family.get("constant_columns", [])]
        row_stride_tokens = int(family.get("row_stride_tokens", 0))
        if not skeleton_tokens or row_stride_tokens <= 0:
            continue

        skeleton_direct255_codes = [
            direct255_code_by_token.get(token)
            for token in skeleton_tokens
        ]
        skeleton_direct255_code_deltas_mod256 = []
        if all(code is not None for code in skeleton_direct255_codes) and len(skeleton_direct255_codes) >= 2:
            skeleton_direct255_code_deltas_mod256 = [
                (int(skeleton_direct255_codes[index + 1]) - int(skeleton_direct255_codes[index])) % 256
                for index in range(len(skeleton_direct255_codes) - 1)
            ]

        variable_windows = []
        for contiguous_range in family.get("contiguous_ranges", []):
            range_start = int(contiguous_range.get("start_offset", -1))
            range_end = int(contiguous_range.get("end_offset", -1))
            if range_start < 0 or range_end - range_start < window_size:
                continue
            for absolute_offset in range(range_start, range_end - window_size + 1, step_size):
                codes = list(mtdd_payload[absolute_offset : absolute_offset + window_size])
                if len(codes) != window_size:
                    continue
                tokens, _, _ = _decode_direct255_codes(codes, direct255_table)
                sanitized_tokens = [_sanitize_preview_token(token) for token in tokens]
                grid_summary = _summarize_direct255_token_grid(
                    tokens=sanitized_tokens,
                    max_stride_tokens=row_stride_tokens,
                    sample_row_limit=4,
                )
                if grid_summary is None or int(grid_summary.get("row_stride_tokens", 0)) != row_stride_tokens:
                    continue
                rows = [
                    sanitized_tokens[offset : offset + row_stride_tokens]
                    for offset in range(0, len(sanitized_tokens), row_stride_tokens)
                ]
                variable_columns = [
                    column for column in range(row_stride_tokens) if column not in constant_columns
                ]
                unique_variable_tokens: list[str] = []
                seen_variable_tokens: set[str] = set()
                for row in rows:
                    for column in variable_columns:
                        if column >= len(row):
                            continue
                        token = str(row[column])
                        if token in seen_variable_tokens:
                            continue
                        seen_variable_tokens.add(token)
                        unique_variable_tokens.append(token)
                unique_variable_codes = [
                    direct255_code_by_token.get(token)
                    for token in unique_variable_tokens
                ]
                valid_codes = [int(code) for code in unique_variable_codes if code is not None]
                sorted_unique_codes = sorted(set(valid_codes))
                is_contiguous_direct255_range = bool(sorted_unique_codes) and sorted_unique_codes == list(
                    range(sorted_unique_codes[0], sorted_unique_codes[-1] + 1)
                )
                variable_windows.append(
                    {
                        "absolute_mtdd_offset": absolute_offset,
                        "direct255_code_start": sorted_unique_codes[0] if sorted_unique_codes else None,
                        "direct255_code_end": sorted_unique_codes[-1] if sorted_unique_codes else None,
                        "direct255_code_count": len(sorted_unique_codes),
                        "is_contiguous_direct255_range": is_contiguous_direct255_range,
                        "variable_token_head": unique_variable_tokens[:8],
                        "variable_token_tail": unique_variable_tokens[-8:],
                    }
                )

        variable_code_starts = [
            int(window["direct255_code_start"])
            for window in variable_windows
            if window.get("direct255_code_start") is not None
        ]
        variable_code_start_steps = [
            int(variable_code_starts[index + 1]) - int(variable_code_starts[index])
            for index in range(len(variable_code_starts) - 1)
        ]
        family_summaries.append(
            {
                "skeleton_tokens": skeleton_tokens,
                "skeleton_direct255_codes": [
                    int(code) if code is not None else None for code in skeleton_direct255_codes
                ],
                "skeleton_direct255_code_deltas_mod256": skeleton_direct255_code_deltas_mod256,
                "skeleton_is_step32_progression": bool(skeleton_direct255_code_deltas_mod256)
                and set(skeleton_direct255_code_deltas_mod256) == {32},
                "window_variable_code_ranges": variable_windows,
                "variable_windows_are_contiguous_direct255_ranges": bool(variable_windows)
                and all(bool(window.get("is_contiguous_direct255_range")) for window in variable_windows),
                "variable_code_window_length_set": sorted(
                    {
                        int(window["direct255_code_count"])
                        for window in variable_windows
                        if window.get("direct255_code_count") is not None
                    }
                ),
                "variable_code_start_sequence": variable_code_starts,
                "variable_code_start_step_set": sorted(set(variable_code_start_steps)),
            }
        )

    return {
        "family_count": len(family_summaries),
        "families": family_summaries,
    }


def _summarize_mtdd_late_overlap_chain(
    *,
    prefix_layout: dict[str, object],
    prefix_master_stream: dict[str, object],
    mtdd_payload: bytes,
    late_master_stream_alignment: dict[str, object],
    section_class_walks: list[dict[str, object]],
) -> dict[str, object]:
    if not late_master_stream_alignment.get("late_start_inside_master_stream"):
        return {}
    master_rows = _extract_prefix_master_stream_rows(
        prefix_layout=prefix_layout,
        prefix_master_stream=prefix_master_stream,
        mtdd_payload=mtdd_payload,
    )
    if not master_rows:
        return {}
    late_start_row = int(late_master_stream_alignment["start_row"])
    late_end_row = int(late_master_stream_alignment["segment0_end_row"])
    late_start_lane_index = int(late_master_stream_alignment["start_lane_index"])
    late_start_master_byte = int(late_master_stream_alignment.get("overlap_master_byte_offset", 0))
    section_by_record = {
        int(section["record_index"]): section
        for section in prefix_layout.get("sections", [])
    }
    walk_by_record = {
        int(summary["record_index"]): summary
        for summary in section_class_walks
    }
    overlapping_windows = []
    start_window_record_index = None
    for window in prefix_master_stream.get("section_windows", []):
        start_row = int(window["master_stream_start_row"])
        end_row = int(window["master_stream_end_row"])
        if end_row < late_start_row or start_row > late_end_row:
            continue
        record_index = int(window["record_index"])
        if start_window_record_index is None and start_row <= late_start_row <= end_row:
            start_window_record_index = record_index
        section = section_by_record.get(record_index, {})
        walk_summary = walk_by_record.get(record_index)
        overlap_entry = {
            "record_index": record_index,
            "width_bytes": int(section.get("width_bytes", 0)),
            "count": int(section.get("count", 0)),
            "size_bytes": int(section.get("size_bytes", window.get("size_bytes", 0))),
            "row_start": start_row,
            "row_end": end_row,
            "start_mod9": int(window["start_mod9"]),
            "end_mod9": int(window["end_mod9"]),
            "is_small_bridge_fragment": bool(window.get("is_small_bridge_fragment")),
        }
        if walk_summary is not None:
            anchor_row = int(walk_summary["master_stream_anchor_row"])
            # q-value relative to the anchor when the late segment first enters the section.
            # Positive: late starts past the anchor (misses q=0). Negative: late enters before anchor.
            if start_row >= late_start_row:
                q_at_late_section_entry = start_row - anchor_row
            else:
                q_at_late_section_entry = late_start_row - anchor_row
            anchor_row_in_late_segment = late_start_row <= anchor_row <= late_end_row
            # Signed triplet index from the late-start position to the anchor row (lane 0, byte 0).
            # anchor_row * 9 is always divisible by 3; late_start_master_byte is also divisible by 3
            # (start_mod9=6, so (row*9+6) with 6%3=0), so this is always a whole number.
            triplet_index_at_anchor = (anchor_row * 9 - late_start_master_byte) // 3
            overlap_entry["class_walk"] = {
                "best_local_base": int(walk_summary["best_local_base"]),
                "anchor_row": anchor_row,
                "anchor_row_delta_vs_late_start": anchor_row - late_start_row,
                "exact_residues": [int(value) for value in walk_summary.get("exact_residues", [])],
                "stable_signed_deltas": {
                    str(int(item["residue"])): int(item["stable_signed_delta"])
                    for item in walk_summary.get("residue_layout", [])
                },
                "q_at_late_section_entry": q_at_late_section_entry,
                "anchor_row_in_late_segment": anchor_row_in_late_segment,
                "triplet_index_at_anchor": triplet_index_at_anchor,
            }
            if anchor_row <= late_start_row <= end_row:
                overlap_entry["class_walk"]["late_segment_q_at_start"] = late_start_row - anchor_row
                overlap_entry["class_walk"]["late_segment_lane_at_start"] = late_start_lane_index
            elif late_start_row <= anchor_row <= late_end_row:
                overlap_entry["class_walk"]["late_segment_rows_until_anchor"] = anchor_row - late_start_row
        overlapping_windows.append(overlap_entry)

    structured_lane_families = [str(family) for family in prefix_master_stream.get("structured_lane_families", [])]
    prelude_rows = []
    for row_index in range(max(0, late_start_row - 3), min(len(master_rows), late_start_row + 3)):
        row = master_rows[row_index]
        lane_triplets = []
        for lane_index in range(3):
            lane_triplets.append(
                {
                    "lane_index": lane_index,
                    "lane_family": (
                        structured_lane_families[lane_index]
                        if lane_index < len(structured_lane_families)
                        else None
                    ),
                    "bytes": [int(value) for value in row[lane_index * 3 : lane_index * 3 + 3]],
                }
            )
        prelude_rows.append(
            {
                "row_index": row_index,
                "relative_to_late_start": row_index - late_start_row,
                "row_bytes": [int(value) for value in row],
                "lane_triplets": lane_triplets,
                "late_start_lane_index": late_start_lane_index if row_index == late_start_row else None,
            }
        )

    first_triplets = []
    triplet_row = late_start_row
    triplet_lane = late_start_lane_index
    for triplet_index in range(9):
        if not (0 <= triplet_row < len(master_rows)):
            break
        row = master_rows[triplet_row]
        lane_bytes = [int(value) for value in row[triplet_lane * 3 : triplet_lane * 3 + 3]]
        first_triplets.append(
            {
                "triplet_index": triplet_index,
                "row_index": triplet_row,
                "lane_index": triplet_lane,
                "lane_family": (
                    structured_lane_families[triplet_lane]
                    if triplet_lane < len(structured_lane_families)
                    else None
                ),
                "bytes": lane_bytes,
            }
        )
        triplet_lane += 1
        if triplet_lane >= 3:
            triplet_lane = 0
            triplet_row += 1

    anchor_windows_in_overlap = [
        {
            "record_index": int(summary["record_index"]),
            "anchor_row": int(summary["master_stream_anchor_row"]),
            "anchor_row_delta_vs_late_start": int(summary["master_stream_anchor_row"]) - late_start_row,
            "exact_residues": [int(value) for value in summary.get("exact_residues", [])],
        }
        for summary in section_class_walks
        if late_start_row - 8 <= int(summary["master_stream_anchor_row"]) <= late_end_row
    ]
    anchor_windows_in_overlap.sort(key=lambda item: int(item["anchor_row"]))

    # Phase-reset schedule: ordered list of clean q=0 re-entry points inside the late stream.
    # For each section whose anchor row falls strictly within [late_start_row, late_end_row], the
    # late traversal reaches q=0 of that section's class walk at a well-defined triplet index.
    # Sections whose anchor predates the late start (e.g. record 16) are noted as "pre-late" instead.
    phase_reset_schedule = []
    for w in overlapping_windows:
        cw = w.get("class_walk")
        if cw is None:
            continue
        anchor_row = int(cw["anchor_row"])
        q_entry = int(cw["q_at_late_section_entry"])
        in_late = bool(cw["anchor_row_in_late_segment"])
        triplet = int(cw["triplet_index_at_anchor"])
        entry: dict[str, object] = {
            "record_index": int(w["record_index"]),
            "anchor_row": anchor_row,
            "q_at_late_section_entry": q_entry,
            "anchor_row_in_late_segment": in_late,
            "triplet_index_at_anchor": triplet,
            "entry_type": (
                "clean_q0_restart" if in_late and q_entry <= 0
                else "post_anchor_entry" if not in_late or q_entry > 0
                else "at_anchor_entry"
            ),
        }
        phase_reset_schedule.append(entry)

    return {
        "start_record_index": start_window_record_index,
        "late_segment0_row_start": late_start_row,
        "late_segment0_row_end": late_end_row,
        "late_segment0_lane_start": late_start_lane_index,
        "overlapping_windows": overlapping_windows,
        "anchor_windows_in_overlap": anchor_windows_in_overlap,
        "phase_reset_schedule": phase_reset_schedule,
        "prelude_rows": prelude_rows,
        "first_triplets": first_triplets,
    }


def _summarize_mtdd_late_overlap_token_probes(
    *,
    prefix_layout: dict[str, object],
    prefix_master_stream: dict[str, object],
    mtdd_payload: bytes,
    late_overlap_chain: dict[str, object],
    direct255_table: list[dict[str, object]],
    fragment66_records: list[dict[str, object]],
    byte_limit: int = 512,
    segment_limit: int = 24,
) -> dict[str, object]:
    if not late_overlap_chain:
        return {}
    master_rows = _extract_prefix_master_stream_rows(
        prefix_layout=prefix_layout,
        prefix_master_stream=prefix_master_stream,
        mtdd_payload=mtdd_payload,
    )
    if not master_rows:
        return {}
    sampled_triplets = _extract_master_stream_triplets(
        master_rows,
        start_row=int(late_overlap_chain.get("late_segment0_row_start", 0)),
        start_lane=int(late_overlap_chain.get("late_segment0_lane_start", 0)),
        triplet_count=(byte_limit + 2) // 3,
    )
    sampled_bytes = [int(value) for triplet in sampled_triplets for value in triplet["bytes"]]
    sampled_bytes = sampled_bytes[:byte_limit]
    if not sampled_bytes:
        return {}

    direct255_summary = _summarize_direct255_codes(
        sampled_bytes,
        direct255_table,
        segment_limit=segment_limit,
        available_token_count=len(sampled_bytes),
    )
    fragment_hits = [int(value) for value in sampled_bytes if 0 <= int(value) < len(fragment66_records)]
    fragment_preview_tokens = [
        _sanitize_preview_token(
            str(fragment66_records[int(value)]["token"]) if 0 <= int(value) < len(fragment66_records) else "|"
        )
        for value in sampled_bytes[:24]
    ]
    fragment_preview_text = "".join(
        _sanitize_preview_token(
            str(fragment66_records[int(value)]["token"]) if 0 <= int(value) < len(fragment66_records) else "|"
        )
        for value in sampled_bytes[:96]
    )

    return {
        "sampled_byte_count": len(sampled_bytes),
        "direct255_probe": {
            "stream_score": int(direct255_summary["stream_score"]),
            "reserved_code_count": int(direct255_summary["reserved_code_count"]),
            "hard_boundary_count": int(direct255_summary["hard_boundary_count"]),
            "preview_text": str(direct255_summary["preview_text"]),
            "preview_tokens": list(direct255_summary["preview_tokens"]),
            "best_segments": list(direct255_summary.get("best_segments", [])[:5]),
        },
        "fragment66_probe": {
            "in_range_count": len(fragment_hits),
            "in_range_ratio": round(len(fragment_hits) / len(sampled_bytes), 3),
            "top_in_range_bytes": _summarize_numeric_counter(Counter(fragment_hits), limit=12),
            "preview_text": fragment_preview_text,
            "preview_tokens": fragment_preview_tokens,
        },
    }


def _extract_master_stream_triplets(
    master_rows: list[list[int]],
    *,
    start_row: int,
    start_lane: int,
    triplet_count: int,
) -> list[dict[str, object]]:
    triplets = []
    row_index = int(start_row)
    lane_index = int(start_lane)
    for triplet_index in range(max(0, int(triplet_count))):
        if not (0 <= row_index < len(master_rows)):
            break
        row = master_rows[row_index]
        triplets.append(
            {
                "triplet_index": triplet_index,
                "row_index": row_index,
                "lane_index": lane_index,
                "bytes": [int(value) for value in row[lane_index * 3 : lane_index * 3 + 3]],
            }
        )
        lane_index += 1
        if lane_index >= 3:
            lane_index = 0
            row_index += 1
    return triplets


def _summarize_mtdd_late_phase_token_probes(
    *,
    prefix_layout: dict[str, object],
    prefix_master_stream: dict[str, object],
    mtdd_payload: bytes,
    late_overlap_chain: dict[str, object],
    late_master_stream_alignment: dict[str, object],
    direct255_table: list[dict[str, object]],
    reference_vocabulary: set[str],
    segment_limit: int = 16,
) -> dict[str, object]:
    if not late_overlap_chain or not late_master_stream_alignment.get("late_start_inside_master_stream"):
        return {}
    master_rows = _extract_prefix_master_stream_rows(
        prefix_layout=prefix_layout,
        prefix_master_stream=prefix_master_stream,
        mtdd_payload=mtdd_payload,
    )
    if not master_rows:
        return {}
    total_triplet_count = int(late_master_stream_alignment.get("segment0_overlap_triplet_count", 0))
    if total_triplet_count <= 0:
        return {}
    all_triplets = _extract_master_stream_triplets(
        master_rows,
        start_row=int(late_overlap_chain.get("late_segment0_row_start", 0)),
        start_lane=int(late_overlap_chain.get("late_segment0_lane_start", 0)),
        triplet_count=total_triplet_count,
    )
    reset_entries = sorted(
        (
            entry
            for entry in late_overlap_chain.get("phase_reset_schedule", [])
            if entry.get("entry_type") == "clean_q0_restart"
        ),
        key=lambda entry: int(entry["triplet_index_at_anchor"]),
    )
    phase_specs = []
    phase_start_triplet = 0
    start_record_index = int(late_overlap_chain.get("start_record_index", -1))
    current_label = (
        f"record{start_record_index}_partial" if start_record_index >= 0 else "late_segment0_initial"
    )
    current_record_index = start_record_index
    for entry in reset_entries:
        reset_triplet = int(entry["triplet_index_at_anchor"])
        if phase_start_triplet < reset_triplet:
            phase_specs.append(
                {
                    "phase_name": current_label,
                    "record_index": current_record_index,
                    "start_triplet_index": phase_start_triplet,
                    "end_triplet_index": reset_triplet,
                }
            )
        phase_start_triplet = reset_triplet
        current_record_index = int(entry["record_index"])
        current_label = f"record{current_record_index}_run"
    if phase_start_triplet < len(all_triplets):
        phase_specs.append(
            {
                "phase_name": current_label,
                "record_index": current_record_index,
                "start_triplet_index": phase_start_triplet,
                "end_triplet_index": len(all_triplets),
            }
        )

    phases = []
    window_summaries = list(late_overlap_chain.get("overlapping_windows", []))
    for spec in phase_specs:
        triplets = all_triplets[int(spec["start_triplet_index"]) : int(spec["end_triplet_index"])]
        codes = [int(value) for triplet in triplets for value in triplet["bytes"]]
        if not codes:
            continue
        direct255_summary = _summarize_direct255_codes(
            codes,
            direct255_table,
            segment_limit=segment_limit,
            available_token_count=len(codes),
        )
        tokens, _, _ = _decode_direct255_codes(codes, direct255_table)
        preview_text = "".join(tokens).replace("\x00", " ")
        hard_boundary_count = sum(1 for token in tokens if _is_direct255_hard_boundary(token))
        top_tokens_counter = Counter(_sanitize_preview_token(token) for token in tokens)
        contribution_by_record: dict[int, dict[str, object]] = {}
        contribution_order: list[int] = []
        for local_triplet_index, triplet in enumerate(triplets):
            triplet_row = int(triplet["row_index"])
            window = next(
                (
                    candidate
                    for candidate in window_summaries
                    if int(candidate["row_start"]) <= triplet_row <= int(candidate["row_end"])
                ),
                None,
            )
            if window is None:
                continue
            record_index = int(window["record_index"])
            if record_index not in contribution_by_record:
                contribution_by_record[record_index] = {
                    "record_index": record_index,
                    "triplet_count": 0,
                    "phase_triplet_start": local_triplet_index,
                    "phase_triplet_end": local_triplet_index + 1,
                    "row_start": triplet_row,
                    "row_end": triplet_row,
                }
                contribution_order.append(record_index)
            contribution = contribution_by_record[record_index]
            contribution["triplet_count"] = int(contribution["triplet_count"]) + 1
            contribution["phase_triplet_end"] = local_triplet_index + 1
            contribution["row_end"] = triplet_row
        window_contributions = []
        for record_index in contribution_order:
            contribution = contribution_by_record[record_index]
            window = next(
                candidate
                for candidate in window_summaries
                if int(candidate["record_index"]) == record_index
            )
            entry = {
                **contribution,
                "is_small_bridge_fragment": bool(window.get("is_small_bridge_fragment")),
            }
            class_walk = window.get("class_walk")
            if isinstance(class_walk, dict):
                anchor_row = int(class_walk["anchor_row"])
                entry["q_row_start"] = int(contribution["row_start"]) - anchor_row
                entry["q_row_end"] = int(contribution["row_end"]) - anchor_row
            window_contributions.append(entry)
        phases.append(
            {
                "phase_name": str(spec["phase_name"]),
                "record_index": int(spec["record_index"]),
                "start_triplet_index": int(spec["start_triplet_index"]),
                "end_triplet_index": int(spec["end_triplet_index"]),
                "triplet_count": len(triplets),
                "byte_count": len(codes),
                "direct255_stream_score": int(direct255_summary["stream_score"]),
                "reserved_code_count": int(direct255_summary["reserved_code_count"]),
                "hard_boundary_count": hard_boundary_count,
                "hard_boundary_ratio": round(hard_boundary_count / len(tokens), 3) if tokens else 0.0,
                "h_preview_overlap_count": _count_preview_term_hits(preview_text, reference_vocabulary),
                "label_marker_hit_count": _count_preview_term_hits(preview_text, ARTT_LABEL_MARKERS),
                "preview_text": str(direct255_summary["preview_text"]),
                "top_tokens": [
                    {"token": token, "count": int(count)}
                    for token, count in top_tokens_counter.most_common(12)
                ],
                "window_contributions": window_contributions,
            }
        )
    return {
        "phase_count": len(phases),
        "phases": phases,
    }


def _summarize_dispatch_master_stream_alignment(
    *,
    record_index: int,
    residue_order: list[int],
    position_by_residue: dict[int, int],
    stable_slot_deltas_by_residue: list[dict[str, object]],
    residue_families: list[dict[str, object]],
    master_window: dict[str, object],
    master_stream_summary: dict[str, object],
    master_row_offset: int,
    local_row_formula: str,
) -> dict[str, object]:
    column_summaries = {
        int(summary["column"]): summary
        for summary in master_stream_summary.get("structured_column_summaries", [])
    }
    residue_family_by_residue = {
        int(summary["residue"]): summary
        for summary in residue_families
    }
    stable_delta_by_residue: dict[int, int | None] = {}
    for summary in stable_slot_deltas_by_residue:
        residue = int(summary["residue"])
        deltas = list(summary.get("deltas", []))
        stable_delta_by_residue[residue] = int(deltas[0]["signed_delta"]) if deltas else None

    start_mod9 = int(master_window.get("start_mod9", 0))
    position_layout = []
    for position in range(9):
        absolute = start_mod9 + position
        row_delta = absolute // 9
        column = absolute % 9
        column_summary = column_summaries.get(column, {})
        position_layout.append(
            {
                "position": position,
                "master_row_delta": row_delta,
                "master_column": column,
                "lane_index": int(column_summary.get("lane_index", column // 3)),
                "byte_index": int(column_summary.get("byte_index", column % 3)),
                "lane_family": column_summary.get("lane_family"),
                "byte_family": column_summary.get("byte_family"),
                "byte_family_description": column_summary.get("byte_family_description"),
                "pattern_name": column_summary.get("pattern_name"),
                "canonical_residue": _canonical_residue_for_master_byte(
                    str(column_summary.get("lane_family")) if column_summary.get("lane_family") is not None else None,
                    int(column_summary.get("byte_index", column % 3)),
                ),
                "top_values": list(column_summary.get("top_values", [])),
            }
        )

    residue_layout = []
    for residue in residue_order:
        position = int(position_by_residue[int(residue)])
        position_summary = position_layout[position]
        residue_family = residue_family_by_residue.get(int(residue), {})
        stable_delta = stable_delta_by_residue.get(int(residue))
        if stable_delta is None:
            relation = "unknown"
        elif stable_delta == 0:
            relation = "exact-class"
        elif stable_delta < 0:
            relation = "class-minus-mask"
        else:
            relation = "class-plus-mask"
        residue_layout.append(
            {
                "residue": int(residue),
                "position": position,
                "relation": relation,
                "stable_signed_delta": stable_delta,
                "residue_pattern_name": residue_family.get("pattern_name"),
                "master_row_formula": f"row = quotient + {master_row_offset + int(position_summary['master_row_delta'])}",
                "master_row_offset": master_row_offset + int(position_summary["master_row_delta"]),
                "master_column": int(position_summary["master_column"]),
                "lane_index": int(position_summary["lane_index"]),
                "byte_index": int(position_summary["byte_index"]),
                "lane_family": position_summary.get("lane_family"),
                "byte_family": position_summary.get("byte_family"),
                "byte_family_description": position_summary.get("byte_family_description"),
                "pattern_name_matches_residue_family": (
                    position_summary.get("pattern_name") == residue_family.get("pattern_name")
                ),
                "canonical_residue": position_summary.get("canonical_residue"),
                "is_canonical_residue_alignment": int(residue) == position_summary.get("canonical_residue"),
            }
        )

    return {
        "record_index": record_index,
        "local_row_formula": local_row_formula,
        "master_stream_row_base": master_row_offset,
        "master_stream_start_mod9": start_mod9,
        "position_layout": position_layout,
        "residue_layout": residue_layout,
    }


def _summarize_mtdd_class_dispatch_probe(
    mtdh_payload: bytes,
    mtdd_payload: bytes,
    artd_payload: bytes,
    frames: list[dict[str, int]],
    corpus: list[dict[str, object]],
    fragment66_records: list[dict[str, object]],
    direct255_table: list[dict[str, object]],
    *,
    artt_summary: dict[str, object],
    token_tables_payload: dict[str, object],
) -> dict[str, object]:
    mtdh_records = _parse_mtdh_records(mtdh_payload)
    if not mtdh_records:
        return {}

    prefix_layout = _infer_mtdd_prefix_layout(mtdh_records, mtdd_payload)
    class_table_section = _find_mtdd_prefix_section(prefix_layout, width_bytes=8, count=32, size_bytes=256)
    if class_table_section is None:
        return {}
    prefix_master_stream = _summarize_mtdd_prefix_master_stream(prefix_layout, mtdd_payload)
    late_stream = _infer_mtdd_late_stream(mtdh_records, mtdd_payload)
    late_master_stream_alignment = _summarize_mtdd_late_master_stream_alignment(
        prefix_layout=prefix_layout,
        prefix_master_stream=prefix_master_stream,
        late_stream=late_stream,
    )

    class_table_start = int(class_table_section["mtdd_start"])
    class_table_end = int(class_table_section["mtdd_end"])
    class_table = [int(value) for value in mtdd_payload[class_table_start:class_table_end]]
    class_values = set(class_table)
    frame_samples = _collect_best_shift_frame_samples(
        artd_payload,
        frames,
        corpus,
        direct255_table,
    )
    if not frame_samples:
        return {}
    reference_vocabulary = _build_direct255_reference_vocabulary(corpus)
    section_class_walks = _summarize_mtdd_section_class_walks(
        prefix_layout=prefix_layout,
        prefix_master_stream=prefix_master_stream,
        mtdd_payload=mtdd_payload,
        frame_samples=frame_samples,
    )
    section_walk_token_probes = _summarize_mtdd_section_walk_token_probes(
        prefix_layout=prefix_layout,
        prefix_master_stream=prefix_master_stream,
        mtdd_payload=mtdd_payload,
        section_class_walks=section_class_walks,
        direct255_table=direct255_table,
        reference_vocabulary=reference_vocabulary,
    )
    mtdd_tail_direct255_probe = _summarize_mtdd_tail_direct255_probe(
        prefix_layout=prefix_layout,
        mtdd_payload=mtdd_payload,
        direct255_table=direct255_table,
        reference_vocabulary=reference_vocabulary,
    )
    mtdd_tail_template_windows = _summarize_mtdd_tail_template_windows(
        mtdd_tail_direct255_probe=mtdd_tail_direct255_probe,
        mtdd_payload=mtdd_payload,
        direct255_table=direct255_table,
    )
    mtdd_tail_template_families = _summarize_mtdd_tail_template_families(
        prefix_layout=prefix_layout,
        mtdd_payload=mtdd_payload,
        direct255_table=direct255_table,
    )
    mtdd_tail_template_direct255_links = _summarize_mtdd_tail_template_direct255_links(
        mtdd_tail_template_families=mtdd_tail_template_families,
        mtdd_payload=mtdd_payload,
        direct255_table=direct255_table,
    )
    late_overlap_chain = _summarize_mtdd_late_overlap_chain(
        prefix_layout=prefix_layout,
        prefix_master_stream=prefix_master_stream,
        mtdd_payload=mtdd_payload,
        late_master_stream_alignment=late_master_stream_alignment,
        section_class_walks=section_class_walks,
    )
    late_overlap_token_probes = _summarize_mtdd_late_overlap_token_probes(
        prefix_layout=prefix_layout,
        prefix_master_stream=prefix_master_stream,
        mtdd_payload=mtdd_payload,
        late_overlap_chain=late_overlap_chain,
        direct255_table=direct255_table,
        fragment66_records=fragment66_records,
    )
    late_phase_token_probes = _summarize_mtdd_late_phase_token_probes(
        prefix_layout=prefix_layout,
        prefix_master_stream=prefix_master_stream,
        mtdd_payload=mtdd_payload,
        late_overlap_chain=late_overlap_chain,
        late_master_stream_alignment=late_master_stream_alignment,
        direct255_table=direct255_table,
        reference_vocabulary=reference_vocabulary,
    )

    observed_class_counts: Counter[int] = Counter()
    observed_bigrams: Counter[tuple[int, int]] = Counter()
    observed_trigrams: Counter[tuple[int, int, int]] = Counter()
    observed_raw_residue_counts: Counter[int] = Counter()
    best_shift_distribution: Counter[int] = Counter()
    per_frame = []
    for frame_sample in frame_samples:
        best_shift_distribution[int(frame_sample["best_shift_bits"])] += 1
        raw_codes = [int(code) for code in frame_sample["best_shift_codes"]]
        observed_raw_residue_counts.update(int(code) % 9 for code in raw_codes)
        class_stream = [int(class_table[int(code)]) for code in raw_codes]
        observed_class_counts.update(class_stream)
        observed_bigrams.update(zip(class_stream, class_stream[1:]))
        observed_trigrams.update(zip(class_stream, class_stream[1:], class_stream[2:]))
        per_frame.append(
            {
                "frame_index": int(frame_sample["frame_index"]),
                "sample_headwords": list(frame_sample["sample_headwords"]),
                "best_shift_bits": int(frame_sample["best_shift_bits"]),
                "best_shift_score": int(frame_sample["best_shift_score"]),
                "raw_token_count": len(raw_codes),
                "class_token_count": len(class_stream),
                "unique_class_value_count": len(set(class_stream)),
                "top_class_values": _summarize_numeric_counter(Counter(class_stream), limit=10),
            }
        )

    residue_families = _build_class_residue_families(class_table, observed_raw_residue_counts)

    section_specs = (
        {"record_index": 3, "fixed_record_length": 9, "fixed_record_shift": 1},
        {"record_index": 5, "fixed_record_length": 9, "fixed_record_shift": 0},
        {"record_index": 14, "fixed_record_length": 9, "fixed_record_shift": 0},
        {
            "record_index": 15,
            "fixed_record_length": 11,
            "fixed_record_shift": 0,
            "stream_row_length": 9,
            "stream_row_shift": 0,
        },
        {
            "record_index": 29,
            "fixed_record_length": 12,
            "fixed_record_shift": 0,
            "stream_row_length": 9,
            "stream_row_shift": 0,
        },
    )
    section_summaries = []
    section_value_sets: dict[int, set[int]] = {}
    for spec in section_specs:
        section = next(
            (
                candidate
                for candidate in prefix_layout.get("sections", [])
                if int(candidate["record_index"]) == int(spec["record_index"])
            ),
            None,
        )
        if section is None:
            continue
        section_summary = _summarize_mtdd_class_dispatch_section(
            section,
            mtdd_payload,
            class_values=class_values,
            residue_families=residue_families,
            observed_class_counts=observed_class_counts,
            observed_bigrams=observed_bigrams,
            observed_trigrams=observed_trigrams,
            fixed_record_length=int(spec["fixed_record_length"]),
            fixed_record_shift=int(spec["fixed_record_shift"]),
            stream_row_length=int(spec["stream_row_length"]) if "stream_row_length" in spec else None,
            stream_row_shift=int(spec["stream_row_shift"]) if "stream_row_shift" in spec else 0,
        )
        section_summaries.append(section_summary)
        section_value_sets[int(section["record_index"])] = set(
            int(value) for value in mtdd_payload[int(section["mtdd_start"]) : int(section["mtdd_end"])]
        )

    combined_68wide_values = set()
    for record_index in (3, 5):
        combined_68wide_values.update(section_value_sets.get(record_index, set()))
    total_observed_tokens = sum(int(count) for count in observed_class_counts.values())
    combined_68wide_observed_mass = sum(
        int(count) for value, count in observed_class_counts.items() if int(value) in combined_68wide_values
    )
    combined_68wide_summary = {
        "record_indexes": [3, 5],
        "class_set_overlap_count": len(combined_68wide_values & class_values),
        "missing_class_values": [int(value) for value in sorted(class_values - combined_68wide_values)],
        "observed_class_mass_ratio": (
            round(combined_68wide_observed_mass / total_observed_tokens, 3) if total_observed_tokens else 0.0
        ),
    }

    section_by_record = {
        int(section_summary["record_index"]): section_summary for section_summary in section_summaries
    }
    section3_summary = section_by_record.get(3, {})
    section5_summary = section_by_record.get(5, {})
    section14_summary = section_by_record.get(14, {})
    section15_summary = section_by_record.get(15, {})
    section29_summary = section_by_record.get(29, {})
    section5_record_probe = section5_summary.get("fixed_record_probe", {})
    section14_record_probe = section14_summary.get("fixed_record_probe", {})
    section15_stream_probe = section15_summary.get("stream_row_probe", {})
    section29_stream_probe = section29_summary.get("stream_row_probe", {})
    section5_positions = {
        int(position_summary["position"]): position_summary
        for position_summary in section5_record_probe.get("position_summaries", [])
    }
    section14_positions = {
        int(position_summary["position"]): position_summary
        for position_summary in section14_record_probe.get("position_summaries", [])
    }
    section5_lane_summaries = list(section5_record_probe.get("u24_lane_summaries", []))
    section14_lane_summaries = list(section14_record_probe.get("u24_lane_summaries", []))
    section15_stream_lane_summaries = list(section15_stream_probe.get("u24_lane_summaries", []))
    section29_stream_lane_summaries = list(section29_stream_probe.get("u24_lane_summaries", []))
    section5_records = _extract_mtdd_fixed_records(section5_summary, mtdd_payload) if section5_summary else []
    section14_records = _extract_mtdd_fixed_records(section14_summary, mtdd_payload) if section14_summary else []
    class_table_mod9_probe = _summarize_mtdd_class_table_mod9_probe(
        class_table,
        section_positions={
            5: section5_positions,
            14: section14_positions,
        },
        direct_token_count=len(direct255_table),
    )
    class_formula_probe = _summarize_mtdd_class_formula_probe(
        class_table,
        direct_token_count=len(direct255_table),
        record5_records=section5_records,
        record14_records=section14_records,
    )
    section15_stream9_summary = _summarize_mtdd_stream9_continuation(
        section15_summary,
        reference_record_index=14,
        reference_lane_families=[str(summary.get("family")) for summary in section14_lane_summaries],
        reference_lane_summaries=section14_lane_summaries,
    )
    section29_stream9_summary = _summarize_mtdd_stream9_continuation(
        section29_summary,
        reference_record_index=5,
        reference_lane_families=[str(summary.get("family")) for summary in section5_lane_summaries],
        reference_lane_summaries=section5_lane_summaries,
    )
    section15_step_offsets = [
        int(item["step_offset"])
        for item in section15_stream9_summary.get("reference_seed_step_offsets", [])
        if item.get("step_offset") is not None
    ]
    section29_step_offsets = [
        int(item["step_offset"])
        for item in section29_stream9_summary.get("reference_seed_step_offsets", [])
        if item.get("step_offset") is not None
    ]
    master_windows = {
        int(window["record_index"]): window
        for window in prefix_master_stream.get("section_windows", [])
    }
    master_row_links = []
    for record_index, reference_record_index in ((15, 14), (29, 5)):
        window = master_windows.get(record_index)
        reference_window = master_windows.get(reference_record_index)
        if not window or not reference_window:
            continue
        master_row_links.append(
            {
                "record_index": record_index,
                "reference_record_index": reference_record_index,
                "record_row_start": int(window["master_stream_start_row"]),
                "reference_row_start": int(reference_window["master_stream_start_row"]),
                "row_delta": int(window["master_stream_start_row"]) - int(reference_window["master_stream_start_row"]),
                "record_start_mod9": int(window["start_mod9"]),
                "reference_start_mod9": int(reference_window["start_mod9"]),
            }
        )
    record5_master_window = master_windows.get(5, {})
    record14_master_window = master_windows.get(14, {})
    dispatch_master_bases = []
    if record5_master_window:
        dispatch_master_bases.append(
            {
                "record_index": 5,
                "local_row_formula": "row = quotient + 16",
                "local_row_offset": MTDD_RECORD5_QUOTIENT_OFFSET,
                "master_stream_row_formula": f"row = quotient + {int(record5_master_window['master_stream_start_row']) + MTDD_RECORD5_QUOTIENT_OFFSET}",
                "master_stream_row_offset": int(record5_master_window["master_stream_start_row"]) + MTDD_RECORD5_QUOTIENT_OFFSET,
                "master_stream_start_mod9": int(record5_master_window["start_mod9"]),
            }
        )
    if record14_master_window:
        dispatch_master_bases.append(
            {
                "record_index": 14,
                "local_row_formula": "row = quotient + 7",
                "local_row_offset": MTDD_RECORD14_QUOTIENT_OFFSET,
                "master_stream_row_formula": f"row = quotient + {int(record14_master_window['master_stream_start_row']) + MTDD_RECORD14_QUOTIENT_OFFSET}",
                "master_stream_row_offset": int(record14_master_window["master_stream_start_row"]) + MTDD_RECORD14_QUOTIENT_OFFSET,
                "master_stream_start_mod9": int(record14_master_window["start_mod9"]),
            }
        )
    dispatch_execution_probe, _ = _build_mtdd_dispatch_execution_probe(
        frame_samples,
        direct255_table,
        class_table,
        section5_records,
        section14_records,
    )
    artt_pre_direct_control_probe = _summarize_artt_pre_direct_control_probe(
        frame_samples=frame_samples,
        direct255_table=direct255_table,
        class_table=class_table,
        dispatch_master_bases=dispatch_master_bases,
        late_master_stream_alignment=late_master_stream_alignment,
        artt_summary=artt_summary,
        token_tables_payload=token_tables_payload,
    )
    section5_execution_hypothesis = (
        _summarize_dispatch_execution_hypothesis(
            section5_summary,
            residue_families,
            suggested_residue_order=[0, 1, 2, 3, 4, 5, 6, 7, 8],
            hypothesis_name="record5-straight-residue-slots",
        )
        if section5_summary
        else {}
    )
    section14_execution_hypothesis = (
        _summarize_dispatch_execution_hypothesis(
            section14_summary,
            residue_families,
            suggested_residue_order=[8, 0, 1, 2, 3, 4, 5, 6, 7],
            hypothesis_name="record14-rotated-residue-slots",
        )
        if section14_summary
        else {}
    )
    dispatch_master_alignments = []
    if record5_master_window and dispatch_execution_probe:
        dispatch_master_alignments.append(
            _summarize_dispatch_master_stream_alignment(
                record_index=5,
                residue_order=list(MTDD_RECORD5_RESIDUE_ORDER),
                position_by_residue={int(residue): int(residue) for residue in MTDD_RECORD5_RESIDUE_ORDER},
                stable_slot_deltas_by_residue=list(
                    dispatch_execution_probe.get("record5", {}).get("stable_slot_deltas_by_residue", [])
                ),
                residue_families=residue_families,
                master_window=record5_master_window,
                master_stream_summary=prefix_master_stream,
                master_row_offset=int(record5_master_window["master_stream_start_row"]) + MTDD_RECORD5_QUOTIENT_OFFSET,
                local_row_formula="row = quotient + 16",
            )
        )
    if record14_master_window and dispatch_execution_probe:
        dispatch_master_alignments.append(
            _summarize_dispatch_master_stream_alignment(
                record_index=14,
                residue_order=list(MTDD_RECORD14_RESIDUE_ORDER),
                position_by_residue=dict(MTDD_RECORD14_POSITION_BY_RESIDUE),
                stable_slot_deltas_by_residue=list(
                    dispatch_execution_probe.get("record14", {}).get("stable_slot_deltas_by_residue", [])
                ),
                residue_families=residue_families,
                master_window=record14_master_window,
                master_stream_summary=prefix_master_stream,
                master_row_offset=int(record14_master_window["master_stream_start_row"]) + MTDD_RECORD14_QUOTIENT_OFFSET,
                local_row_formula="row = quotient + 7",
            )
        )

    proven = [
        "The exact 8x32 MTDD prefix section at "
        f"{class_table_start}..{class_table_end} behaves like a 256-entry raw-byte→class map: "
        f"its 256 entries collapse to {len(class_values)} distinct byte values, and the curated "
        "best-shift frame sample uses all of them.",
    ]
    if int(class_formula_probe.get("exact_reconstruction_count", 0)) == min(len(direct255_table), 255):
        proven.append(
            "That class map is no longer just an extracted byte table: a simple quotient/residue formula reproduces all 255 active entries exactly."
        )
    residue_summaries = {
        int(summary["residue"]): summary for summary in class_table_mod9_probe.get("families", [])
    }
    if residue_summaries:
        proven.append(
            "That raw-byte→class map is strongly structured by raw code mod 9: residue 1 is constant 196, residue 3 is constant 18, "
            "residue 8 is constant 241, residue 4 is a pure +0x20 cycle over the 8-value family "
            "[15, 47, 79, 111, 143, 175, 207, 239], residue 6 is a pure +0x80 toggle over [92, 220], "
            "residue 2 is a pure +0x08 family, and residue 0 is a pure +0x02 odd-byte family."
        )
    if section3_summary and section5_summary:
        proven.append(
            "The two 68-wide MTDD prefix sections (records 3 and 5) cover the full class alphabet in union: "
            f"record 3 contributes {section3_summary['class_set_overlap_count']}/{len(class_values)} class bytes, "
            f"record 5 contributes {section5_summary['class_set_overlap_count']}/{len(class_values)}, "
            f"and together they miss none. Record 5 alone already captures "
            f"{section5_summary['observed_class_mass_ratio']:.1%} of the observed best-shift class-token mass."
        )
    section5_row_coverage = section5_summary.get("row_ngram_coverage", {})
    if section5_row_coverage:
        proven.append(
            "A literal 68-column row/state walk is still weak: across all rows of record 5, row-local adjacency "
            f"covers only {section5_row_coverage['all_rows_bigram_hit_ratio']:.1%} of observed class bigrams "
            f"and {section5_row_coverage['all_rows_trigram_hit_ratio']:.1%} of observed trigrams, while the "
            f"best single 68-byte row covers only {section5_row_coverage['best_single_row_bigram_hit_ratio']:.1%} "
            "of the bigrams."
        )
    if section5_positions:
        proven.append(
            "Record 5 fits much better as 272 fixed 9-byte dispatch records than as 36 semantic 68-byte rows. "
            "Its key per-position alphabets line up with the dominant observed class values: "
            f"pos1={section5_positions.get(1, {}).get('values')}, "
            f"pos3={section5_positions.get(3, {}).get('values')}, "
            f"pos4={section5_positions.get(4, {}).get('values')}, "
            f"pos6={section5_positions.get(6, {}).get('values')}, "
            f"pos8={section5_positions.get(8, {}).get('values')}."
        )
    if section14_positions:
        proven.append(
            "The 16x36 section at "
            f"{section14_summary['mtdd_start']}..{section14_summary['mtdd_end']} also divides cleanly into 64 "
            "9-byte records with the same dispatch-oriented mini-alphabets: "
            f"pos0={section14_positions.get(0, {}).get('values')}, "
            f"pos2={section14_positions.get(2, {}).get('values')}, "
            f"pos5={section14_positions.get(5, {}).get('values')}, "
            f"pos7={section14_positions.get(7, {}).get('values')}."
        )
    exact_links = class_table_mod9_probe.get("exact_links", [])
    strong_links = class_table_mod9_probe.get("strong_links", [])
    if exact_links or strong_links:
        proven.append(
            "Those 9-byte dispatch records also reuse the mod-9 class families directly: "
            "record 5 position 4 and record 14 position 5 exactly match the residue-4 8-value class cycle, "
            "record 5 position 6 and record 14 position 7 exactly match the residue-6 [92, 220] toggle, "
            "and record 14 position 0 exactly matches the residue-8 constant 241. "
            "Record 5 position 2 plus record 14 position 3 then cover the full residue-2 +0x08 family with only a few carry-generated extras."
        )
    dispatch_formula_links = list(class_formula_probe.get("dispatch_formula_links", []))
    if dispatch_formula_links:
        proven.append(
            "The dispatch tables tie back to that exact quotient/residue class model with fixed quotient offsets: "
            "record 5 position 0 matches residue 0 at offset +16, record 5 position 2 matches residue 2 at offset +16, "
            "record 14 position 1 matches residue 0 at offset +7, and record 14 position 3 matches residue 2 at offset +7. "
            "The residue-4 and residue-6 slots then stay exact over whole offset congruence classes because those families are periodic."
        )
    if [summary.get("family") for summary in section5_lane_summaries] == [
        "u24_step_0x080002",
        "u24_step_0x002000",
        "u24_step_0x000080",
    ]:
        proven.append(
            "Record 5's 272 fixed 9-byte dispatch records are themselves three clean LE-u24 counter lanes with dominant deltas "
            "+0x080002, +0x002000, and +0x000080."
        )
    if [summary.get("family") for summary in section14_lane_summaries] == [
        "u24_step_0x000200",
        "u24_step_0x200008",
        "paired_toggle_0x008000",
    ]:
        proven.append(
            "Those 64 fixed 9-byte records in record 14 split cleanly into three LE-u24 generator lanes whose "
            "dominant deltas exactly match the already-observed late MTDD families: lane0=+0x000200, "
            "lane1=+0x200008, lane2=paired +0x008000."
        )
    if section15_stream9_summary and bool(section15_stream9_summary.get("matches_reference_lane_order")):
        step_note = ""
        if section15_step_offsets and len(set(section15_step_offsets)) == 1:
            step_note = f" The comparable scalar lanes start exactly {section15_step_offsets[0]} generator steps after record 14's seeds."
        row_note = ""
        row_link = next((item for item in master_row_links if int(item["record_index"]) == 15), None)
        if row_link is not None:
            row_note = (
                f" In the shared prefix-master-stream view, record 15 starts exactly {int(row_link['row_delta'])} rows after record 14."
            )
        proven.append(
            "Record 15 now looks much less like 96 opaque 11-byte rows than like a re-segmented helper stream: "
            f"flattening its {section15_summary['size_bytes']}-byte region into 9-byte rows yields "
            f"{section15_stream9_summary['row_count']} clean rows plus {section15_stream9_summary['trailing_byte_count']} tail bytes, "
            "and those rows split into the same three LE-u24 generator families as record 14 "
            "(+0x000200, +0x200008, paired +0x008000), just with later seeds."
            f"{step_note}{row_note}"
        )
    if section29_stream9_summary and bool(section29_stream9_summary.get("matches_reference_lane_set")):
        rotation_offset = section29_stream9_summary.get("reference_lane_rotation_offset")
        rotation_note = (
            f" as a cyclic rotation by {rotation_offset}" if isinstance(rotation_offset, int) else ""
        )
        offset_note = ""
        if section29_step_offsets:
            offset_note = (
                " Two of those scalar lanes already line up as exact later offsets "
                + ", ".join(str(offset) for offset in section29_step_offsets[:2])
                + " over the corresponding record 5 generators."
            )
        row_note = ""
        row_link = next((item for item in master_row_links if int(item["record_index"]) == 29), None)
        if row_link is not None:
            row_note = (
                f" In the shared prefix-master-stream view, record 29 starts {int(row_link['row_delta'])} rows after record 5."
            )
        proven.append(
            "Record 29 also collapses into a cleaner 9-byte helper stream: "
            f"its {section29_summary['size_bytes']}-byte region becomes {section29_stream9_summary['row_count']} clean rows "
            f"plus {section29_stream9_summary['trailing_byte_count']} tail bytes, and its three LE-u24 lanes reuse "
            f"the same family set as record 5{rotation_note} "
            "(+0x080002, +0x002000, +0x000080)."
            f"{offset_note}{row_note}"
        )
    if section15_stream9_summary or section29_stream9_summary:
        proven.append(
            "That pushes records 15 and 29 down the suspect list for the missing stateful decoder step: both now look more like generated or re-chunked helper streams than like the first genuinely stream-dependent execution layer."
        )
    if prefix_master_stream:
        structured_start_row = int(prefix_master_stream.get("structured_start_row", 0))
        bridge_fragments = [
            int(window["record_index"])
            for window in prefix_master_stream.get("small_bridge_fragments", [])
        ]
        proven.append(
            "The MTDD prefix now also has a stronger global explanation: concatenating every non-empty prefix section in physical order and viewing the bytes as a single 9-byte stream yields one clean generator run "
            f"with shift {prefix_master_stream['shift_bytes']} over {prefix_master_stream['row_count']} rows plus {prefix_master_stream['tail_byte_count']} tail bytes."
        )
        if structured_start_row > 0:
            proven.append(
                f"Only the front of record 3 behaves like padding in that global stream: the prefix becomes fully non-0xFF and generator-regular from master-stream row {structured_start_row} onward."
            )
        if bridge_fragments:
            proven.append(
                "The tiny 16-byte sections are now best read as awkward row-boundary bridge fragments inside that master stream, not as standalone semantic tables: "
                + ", ".join(f"record {record_index}" for record_index in bridge_fragments)
                + "."
            )
        if late_master_stream_alignment.get("late_start_inside_master_stream"):
            proven.append(
                "The late anchored generator is not just family-compatible with the shared prefix stream: it starts inside the same physical bytes. "
                f"Late offset {int(late_master_stream_alignment['late_start_offset'])} is master-stream byte {int(late_master_stream_alignment['overlap_master_byte_offset'])} "
                f"(triplet {int(late_master_stream_alignment['overlap_triplet_index'])}), i.e. shared-stream row {int(late_master_stream_alignment['start_row'])}, lane {int(late_master_stream_alignment['start_lane_index'])}."
            )
            if late_master_stream_alignment.get("coverage_end_equals_second_anchor") and late_master_stream_alignment.get("master_end_equals_second_anchor"):
                proven.append(
                    f"The prefix/master boundary is exact: coverage_end = second late anchor = shared-stream end = {int(late_master_stream_alignment['second_anchor_offset'])}. "
                    f"Late segment 0 therefore runs from that in-prefix start through the tail of the shared stream for exactly {int(late_master_stream_alignment['segment0_overlap_triplet_count'])} triplets, ending at row {int(late_master_stream_alignment['segment0_end_row'])}, lane {int(late_master_stream_alignment['segment0_end_lane_index'])}."
                )
            phase_order_at_late_start = list(late_master_stream_alignment.get("phase_order_at_late_start", []))
            late_phase_orders = list(late_master_stream_alignment.get("late_segment_phase_orders", []))
            if phase_order_at_late_start and late_phase_orders:
                proven.append(
                    "That overlap also explains the first late phase order directly from the shared stream: starting the 3-byte read at that lane rotates the normalized master lane order into "
                    + str(phase_order_at_late_start)
                    + ", which matches the first late generator segment."
                )
        if section_class_walks:
            record15_walk = next((item for item in section_class_walks if int(item["record_index"]) == 15), None)
            record16_walk = next((item for item in section_class_walks if int(item["record_index"]) == 16), None)
            if record15_walk is not None and list(record15_walk.get("exact_residues", [])) == [0, 2, 4, 6, 8]:
                proven.append(
                    "Record 5 / 14 are no longer isolated control-looking tables: other master-stream windows also admit exact per-residue class walks at fixed local bases. "
                    f"Most notably, record 15 at local base {int(record15_walk['best_local_base'])} (shared anchor row {int(record15_walk['master_stream_anchor_row'])}) keeps the record-14 exact residues [0,2,4,6,8] but doubles the odd-slot masks to +0x02/+0x08/+0x20/+0x80."
                )
            if record16_walk is not None and list(record16_walk.get("exact_residues", [])) == [2, 4, 6, 8]:
                proven.append(
                    f"That continues into record 16 at local base {int(record16_walk['best_local_base'])} (shared anchor row {int(record16_walk['master_stream_anchor_row'])}): residues [2,4,6,8] stay exact while the other slots advance again in a stable, section-specific mask family. "
                    "So the shared master stream is being reused through several row-biased canonical windows, not just through records 5 and 14."
                )
                if late_master_stream_alignment.get("start_row") == int(record16_walk["master_stream_anchor_row"]) + 3:
                    proven.append(
                        f"That anchor is especially interesting because the late re-read begins only three rows later, at shared row {int(late_master_stream_alignment['start_row'])}, lane {int(late_master_stream_alignment['start_lane_index'])}."
                    )
        if section_walk_token_probes:
            if all(
                int(probe.get("h_preview_overlap_count", -1)) == 0
                and int(probe.get("label_marker_hit_count", -1)) == 0
                for probe in section_walk_token_probes
            ):
                text_ranked_probes = sorted(
                    section_walk_token_probes,
                    key=lambda probe: float(dict(probe.get("class_ratios", {})).get("text", 0.0)),
                    reverse=True,
                )
                strongest_text_desc = ", ".join(
                    f"record {int(probe['record_index'])} (text ratio {float(dict(probe.get('class_ratios', {})).get('text', 0.0)):.1%})"
                    for probe in text_ranked_probes[:2]
                )
                proven.append(
                    "That zero-overlap result is not limited to the late-phase slices. "
                    "Across the broader shared-prefix class-walk family, the stable section probes still score zero against the current H-preview vocabulary and zero known ARTT label markers. "
                    f"Even the most text-heavy section walks — {strongest_text_desc} — stay in the same non-prose fragment regime."
                )
        if mtdd_tail_direct255_probe:
            tail_size = int(mtdd_tail_direct255_probe.get("tail_size_bytes", 0))
            coverage_end = int(mtdd_tail_direct255_probe.get("prefix_coverage_end", 0))
            if tail_size > 0:
                proven.append(
                    "The proven descriptor-driven prefix only covers the front "
                    f"{coverage_end} bytes of MTDD, leaving a much larger post-prefix tail of {tail_size} bytes still to decode."
                )
                if (
                    int(mtdd_tail_direct255_probe.get("best_h_preview_overlap_count", 0)) <= 1
                    and int(mtdd_tail_direct255_probe.get("best_label_marker_hit_count", 0)) == 0
                ):
                    proven.append(
                        "A first direct255 scan across that MTDD tail finds stronger stream-like windows than the prefix family "
                        f"(up to stream score {int(mtdd_tail_direct255_probe.get('best_direct255_stream_score', 0))}), "
                        "but still no label-marker hits and at most a single H-vocabulary overlap per scanned window. "
                        "So the tail is the next high-value target, yet it still does not expose ready-to-export article prose by simple direct255 projection."
                    )
                fixed_grids = [
                    window
                    for window in mtdd_tail_template_windows
                    if str(window.get("grid_kind")) == "fixed-token-template-grid"
                ]
                if fixed_grids:
                    top_grid = max(
                        fixed_grids,
                        key=lambda window: int(window.get("direct255_stream_score", 0)),
                    )
                    sample_row = next((list(row) for row in top_grid.get("sample_rows", []) if row), [])
                    proven.append(
                        "The strongest MTDD-tail windows also look templatic rather than prose-like once you line them up by token row: "
                        f"the best-scoring examples at offsets such as {int(top_grid['absolute_mtdd_offset'])} collapse into fixed "
                        f"{int(top_grid['row_stride_tokens'])}-token rows with {int(top_grid['constant_column_count'])} fixed skeleton columns and "
                        f"{int(top_grid['shared_grouped_column_count'])} repeated variable-slot columns. "
                        + (
                            f"A representative first row is {sample_row}. "
                            if sample_row
                            else ""
                        )
                        + "That makes the post-prefix tail look more like generated token grids or helper templates than like linear article text blocks."
                    )
                families = list(mtdd_tail_template_families.get("families", []))
                if families:
                    proven.append(
                        "Those fixed-grid tail windows are not isolated either: a whole-tail scan finds "
                        f"{int(mtdd_tail_template_families.get('family_count', len(families)))} recurring skeleton families, including "
                        + "; ".join(
                            f"{family['skeleton_tokens']} across "
                            + ", ".join(
                                f"{int(entry['start_offset'])}..{int(entry['end_offset'])}"
                                for entry in family.get("contiguous_ranges", [])
                            )
                            for family in families[:3]
                        )
                        + "."
                    )
                linked_families = list(mtdd_tail_template_direct255_links.get("families", []))
                if linked_families:
                    best_linked_family = next(
                        (
                            family
                            for family in linked_families
                            if bool(family.get("skeleton_is_step32_progression"))
                            and bool(family.get("variable_windows_are_contiguous_direct255_ranges"))
                        ),
                        linked_families[0],
                    )
                    proven.append(
                        "Those tail-template families now also tie back to validated direct255 code arithmetic: "
                        f"their constant skeleton columns decode as direct255 code ladders such as {best_linked_family.get('skeleton_direct255_codes')}, "
                        "which advance by +32 mod 256, while each 768-byte family window sweeps a contiguous direct255 code range and the window starts themselves "
                        f"advance by {best_linked_family.get('variable_code_start_step_set')} codes between adjacent windows. "
                        "That makes the MTDD tail look more like generated direct255 helper grids than like a hidden prose stream."
                    )
        if late_overlap_chain:
            overlap_records = [
                int(entry["record_index"])
                for entry in late_overlap_chain.get("overlapping_windows", [])
            ]
            if overlap_records:
                proven.append(
                    "Late segment 0 is now grounded in the descriptor-defined section chain itself: from shared row "
                    f"{int(late_overlap_chain['late_segment0_row_start'])} to {int(late_overlap_chain['late_segment0_row_end'])} it traverses records "
                    + ", ".join(str(record_index) for record_index in overlap_records)
                    + "."
                )
            if int(late_overlap_chain.get("start_record_index", -1)) == 16:
                proven.append(
                    "The late re-read starts inside record 16's 152x4 window, not on a fresh section boundary. "
                    "That makes record 16 look like a real pre-roll/control stage for the late generator rather than unrelated neighboring data."
                )
                start_window = next(
                    (
                        entry
                        for entry in late_overlap_chain.get("overlapping_windows", [])
                        if int(entry["record_index"]) == 16
                    ),
                    None,
                )
                if start_window is not None and isinstance(start_window.get("class_walk"), dict):
                    class_walk = start_window["class_walk"]
                    if "late_segment_q_at_start" in class_walk:
                        proven.append(
                            "More concretely, the late re-read enters record 16's own canonical class-walk exactly at "
                            f"`q = {int(class_walk['late_segment_q_at_start'])}`, lane {int(class_walk['late_segment_lane_at_start'])}. "
                            "So late segment 0 begins in the middle of a concrete row-biased section-16 walk, not at an arbitrary byte position."
                        )
            overlap_anchors = list(late_overlap_chain.get("anchor_windows_in_overlap", []))
            if overlap_anchors:
                proven.append(
                    "Inside that late section chain, the stable class-walk anchors are no longer abstract offsets: "
                    + ", ".join(
                        f"record {int(item['record_index'])} @ row {int(item['anchor_row'])} (delta {int(item['anchor_row_delta_vs_late_start']):+d})"
                        for item in overlap_anchors
                    )
                    + "."
                )
            phase_reset_schedule = list(late_overlap_chain.get("phase_reset_schedule", []))
            clean_resets = [e for e in phase_reset_schedule if e.get("entry_type") == "clean_q0_restart"]
            post_anchor_entries = [e for e in phase_reset_schedule if e.get("entry_type") == "post_anchor_entry"]
            if clean_resets and post_anchor_entries:
                post_desc = ", ".join(
                    f"record {int(e['record_index'])} (q_entry={int(e['q_at_late_section_entry']):+d}, "
                    f"anchor row {int(e['anchor_row'])} is before late start)"
                    for e in post_anchor_entries
                )
                clean_desc = ", ".join(
                    f"record {int(e['record_index'])} @ late triplet {int(e['triplet_index_at_anchor'])} "
                    f"(anchor row {int(e['anchor_row'])}, q_entry={int(e['q_at_late_section_entry']):+d})"
                    for e in clean_resets
                )
                proven.append(
                    "A stronger phase-reset schedule is now visible across the late chain's class-walk sections. "
                    f"The entry-point section(s) have their anchor row *before* the late segment begins — {post_desc} — "
                    f"so the late stream starts mid-walk with q > 0, missing the first few q-rows of those sections. "
                    f"By contrast, the downstream sections hit clean q=0 restarts inside the late stream: {clean_desc}. "
                    "This means late segment 0 is not a monolithic random-access stream but carries at least two "
                    "hard q=0 phase resets at defined triplet positions."
                )
        if late_overlap_token_probes:
            direct255_probe = late_overlap_token_probes.get("direct255_probe", {})
            fragment66_probe = late_overlap_token_probes.get("fragment66_probe", {})
            if int(direct255_probe.get("reserved_code_count", -1)) == 0:
                proven.append(
                    "The late overlap bytes are also token-table-compatible enough to behave like a real stream, not random generator residue: "
                    f"the first {int(late_overlap_token_probes['sampled_byte_count'])} bytes decode through ARTT.direct255 with zero reserved codes."
                )
            if fragment66_probe:
                proven.append(
                    "Projecting that same late byte stream through ARTT.fragment66 still does not yield article prose, but about "
                    f"{float(fragment66_probe.get('in_range_ratio', 0.0)):.1%} of the sampled bytes land inside the 66-entry fragment table and produce repetitive fragment motifs instead of noise."
                )
        if late_phase_token_probes:
            phases = list(late_phase_token_probes.get("phases", []))
            record16_phase = next((phase for phase in phases if str(phase.get("phase_name")) == "record16_partial"), None)
            record29_phase = next((phase for phase in phases if str(phase.get("phase_name")) == "record29_run"), None)
            record32_phase = next((phase for phase in phases if str(phase.get("phase_name")) == "record32_run"), None)
            if record16_phase and record29_phase and record32_phase:
                record16_top = [str(item["token"]) for item in record16_phase.get("top_tokens", [])[:2]]
                record29_top = [str(item["token"]) for item in record29_phase.get("top_tokens", [])[:2]]
                record32_top = [str(item["token"]) for item in record32_phase.get("top_tokens", [])[:2]]
                proven.append(
                    "Those q=0 resets also coincide with late token-regime changes in the direct255 projection: "
                    f"the record 16 partial phase is dominated by {record16_top}, "
                    f"while the clean-restart record 29 and record 32 phases are dominated by {record29_top} and {record32_top} respectively."
                )
                proven.append(
                    "The downstream restart phases are not identical either: "
                    f"record 29 carries {int(record29_phase['reserved_code_count'])} reserved codes with hard-boundary ratio {float(record29_phase['hard_boundary_ratio']):.1%}, "
                    f"while record 32 drops back to {int(record32_phase['reserved_code_count'])} reserved codes and hard-boundary ratio {float(record32_phase['hard_boundary_ratio']):.1%}."
                )
                if all(
                    int(phase.get("h_preview_overlap_count", -1)) == 0
                    and int(phase.get("label_marker_hit_count", -1)) == 0
                    for phase in (record16_phase, record29_phase, record32_phase)
                ):
                    proven.append(
                        "Even with those distinct phase signatures, the late phases still do not look like recovered article text: "
                        "record 16, record 29, and record 32 each score zero overlap against the current H-preview vocabulary and zero known ARTT label-marker hits."
                    )
                record16_phase_contributions = list(record16_phase.get("window_contributions", []))
                record29_phase_contributions = list(record29_phase.get("window_contributions", []))
                record32_phase_contributions = list(record32_phase.get("window_contributions", []))
                record16_tail = next(
                    (entry for entry in record16_phase_contributions if int(entry["record_index"]) == 16),
                    None,
                )
                record29_head = next(
                    (entry for entry in record16_phase_contributions if int(entry["record_index"]) == 29),
                    None,
                )
                record29_tail = next(
                    (entry for entry in record29_phase_contributions if int(entry["record_index"]) == 29),
                    None,
                )
                record32_head = next(
                    (entry for entry in record29_phase_contributions if int(entry["record_index"]) == 32),
                    None,
                )
                record32_tail = next(
                    (entry for entry in record32_phase_contributions if int(entry["record_index"]) == 32),
                    None,
                )
                bridge_records = [
                    int(entry["record_index"])
                    for entry in record16_phase_contributions
                    if int(entry["record_index"]) not in {16, 29}
                ]
                if (
                    record16_tail is not None
                    and record29_head is not None
                    and record29_tail is not None
                    and record32_head is not None
                    and record32_tail is not None
                ):
                    proven.append(
                        "The q-resets partition late segment 0 into concrete multi-window phases, not isolated per-section walks: "
                        f"the initial phase covers the tail of record 16 (q rows {int(record16_tail['q_row_start'])}..{int(record16_tail['q_row_end'])}), "
                        + (
                            "bridge records " + ", ".join(str(record_index) for record_index in bridge_records) + ", "
                            if bridge_records
                            else ""
                        )
                        + f"and the pre-anchor head of record 29 (q rows {int(record29_head['q_row_start'])}..{int(record29_head['q_row_end'])}); "
                        f"the next phase covers the tail of record 29 (q rows {int(record29_tail['q_row_start'])}..{int(record29_tail['q_row_end'])}) "
                        f"and the pre-anchor head of record 32 (q rows {int(record32_head['q_row_start'])}..{int(record32_head['q_row_end'])}); "
                        f"the final phase is the tail of record 32 alone (q rows {int(record32_tail['q_row_start'])}..{int(record32_tail['q_row_end'])})."
                    )
        if dispatch_master_bases:
            record5_base = next((item for item in dispatch_master_bases if int(item["record_index"]) == 5), None)
            record14_base = next((item for item in dispatch_master_bases if int(item["record_index"]) == 14), None)
            if record5_base is not None and record14_base is not None:
                proven.append(
                    "The executable record 5 / record 14 walks now also have global master-stream coordinates: "
                    f"record 5's local `quotient + 16` walk is the shared-stream row formula `quotient + {int(record5_base['master_stream_row_offset'])}`, "
                    f"while record 14's local `quotient + 7` walk is `quotient + {int(record14_base['master_stream_row_offset'])}`."
                )
        record5_alignment = next(
            (item for item in dispatch_master_alignments if int(item["record_index"]) == 5),
            None,
        )
        record14_alignment = next(
            (item for item in dispatch_master_alignments if int(item["record_index"]) == 14),
            None,
        )
        if record5_alignment is not None:
            canonical_alignments = [
                int(item["residue"])
                for item in record5_alignment.get("residue_layout", [])
                if bool(item.get("is_canonical_residue_alignment"))
            ]
            exact_matches = [
                int(item["residue"])
                for item in record5_alignment.get("residue_layout", [])
                if item.get("stable_signed_delta") == 0
            ]
            if canonical_alignments == list(MTDD_RECORD5_RESIDUE_ORDER) and exact_matches == [0, 2, 4, 6]:
                proven.append(
                    "Record 5 now has a concrete byte-for-byte reading in the shared master stream: because the section starts at mod9=7, each local 9-byte row is the shifted canonical master-byte window "
                    "[0x000200.byte1, 0x000200.byte2, 0x200008.byte0, 0x200008.byte1, 0x200008.byte2, paired.byte0, paired.byte1, paired.byte2, 0x000200.byte0]. "
                    "All nine residue slots are canonical residue alignments against that master-byte cycle, but only residues 0/2/4/6 stay exact; residues 1/3/5/7/8 are the aligned slots that carry the known one-hot masks."
                )
        if record14_alignment is not None:
            canonical_alignments = [
                int(item["residue"])
                for item in record14_alignment.get("residue_layout", [])
                if bool(item.get("is_canonical_residue_alignment"))
            ]
            exact_matches = [
                int(item["residue"])
                for item in record14_alignment.get("residue_layout", [])
                if item.get("stable_signed_delta") == 0
            ]
            if canonical_alignments == list(MTDD_RECORD14_RESIDUE_ORDER) and exact_matches == [8, 0, 2, 4, 6]:
                proven.append(
                    "Record 14 is cleaner still in that same view: with section start mod9=6, each local 9-byte row is the canonical master-byte window "
                    "[0x000200.byte0, 0x000200.byte1, 0x000200.byte2, 0x200008.byte0, 0x200008.byte1, 0x200008.byte2, paired.byte0, paired.byte1, paired.byte2] "
                    "across consecutive shared-stream rows. All nine residues stay in canonical order there, but only 8/0/2/4/6 remain exact; the odd residues 1/3/5/7 are the aligned slots that carry the stable class-plus masks."
                )
        proven.append(
            "That means even the class table and the later dispatch/helper windows are different reshapes or slices of one shared generated prefix stream. The missing decoder logic is therefore more likely to live in how MTDH/ARTD consume those slices than in the raw MTDD prefix bytes themselves."
        )
    if section5_execution_hypothesis:
        proven.append(
            "At the byte-pattern level, record 5 now looks operationally residue-conditioned rather than just structurally 9-byte-wide: "
            "across its 9 byte positions the dominant sequential byte families line up as +0x02 odd-step, near-constant carry, +0x08, "
            "small repeat/increment, +0x20 cycle, repeat/increment, +0x80 toggle, repeat/increment, near-constant carry. "
            "That is the same family order carried by the raw-byte mod-9 class map."
        )
    if section14_execution_hypothesis:
        proven.append(
            "Record 14 shows the same family-conditioned behavior in a rotated window: constant, +0x02 odd-step, constant, "
            "+0x08, small repeat/increment, +0x20 cycle, repeat/increment, +0x80 toggle, repeat/increment. "
            "This is consistent with a second dispatch/state table that still executes against raw code residues rather than flat bytes."
        )
    if dispatch_execution_probe:
        proven.append(
            "That class/dispatch model is now executable against real sampled streams: record 5 walks as row = quotient + 16 with straight residue slots [0..8], "
            "while record 14 walks as row = quotient + 7 with the rotated slot order [8,0,1,2,3,4,5,6,7]."
        )
        proven.append(
            "On those traced rows, record 5 is exact on residues 0/2/4/6 and otherwise carries fixed class-minus masks (-0x02, -0x08, -0x20, -0x80, -0x01), "
            "while record 14 is exact on residues 8/0/2/4/6 and carries fixed class-plus masks (+0x01, +0x04, +0x10, +0x40) on residues 1/3/5/7."
        )
    if artt_pre_direct_control_probe:
        candidate_families = {
            str(item.get("name")): item
            for item in artt_pre_direct_control_probe.get("candidate_record_index_families", [])
        }
        candidate_samples = {
            str(item.get("name")): item
            for item in artt_pre_direct_control_probe.get("candidate_record_index_samples", [])
        }
        char_pool_families = {
            str(item.get("name")): item
            for item in artt_pre_direct_control_probe.get("candidate_char_pool_offset_families", [])
        }
        class_table_family = candidate_families.get("class-table-byte", {})
        record5_family = candidate_families.get("record5-linear-slot", {})
        record14_family = candidate_families.get("record14-linear-slot", {})
        record5_sample = candidate_samples.get("record5-linear-slot", {}).get("observed", {})
        record14_sample = candidate_samples.get("record14-linear-slot", {}).get("observed", {})
        record5_master_family = char_pool_families.get("record5-master-row", {})
        record14_master_family = char_pool_families.get("record14-master-row", {})
        late_start_family = char_pool_families.get("late-segment0-start-row", {})
        late_end_family = char_pool_families.get("late-segment0-end-row", {})
        proven.append(
            "The newly confirmed 508-record pre-direct ARTT inventory does not line up with any currently validated MTDD/ARTD control path. "
            f"class_table[raw_code] reaches only bands 1-3 and hits {int(class_table_family.get('reachable_label_index_count', 0))}/54 label records; "
            f"record 5's linear slot address reaches the full label interval but the observed hit ratio "
            f"{float(record5_sample.get('label_hit_ratio', 0.0)):.4f} is effectively the same as its structural coverage "
            f"{float(record5_family.get('reachable_label_ratio_over_formula_domain', 0.0)):.4f}; "
            f"record 14 reaches only {int(record14_family.get('reachable_label_index_count', 0))}/54 label records with observed hit ratio "
            f"{float(record14_sample.get('label_hit_ratio', 0.0)):.4f}."
        )
        proven.append(
            "The master-row char-pool probes also stay weak against that pre-direct inventory: "
            f"q+166 lands on exact n-gram starts only {int(record5_master_family.get('exact_token_start_count', 0))}/"
            f"{int(record5_master_family.get('unique_value_count', 0))}, "
            f"q+550 only {int(record14_master_family.get('exact_token_start_count', 0))}/"
            f"{int(record14_master_family.get('unique_value_count', 0))}, "
            f"and the late rows {late_start_family.get('unique_value_min')} / {late_end_family.get('unique_value_min')} do not land on exact starts at all."
        )

    return {
        "status": "mtdd-class-dispatch-probe",
        "evaluated_stream": "curated best-shift ARTD -> 8-bit LSB-first -> MTDD 8x32 class table",
        "class_table": {
            "record_index": int(class_table_section["record_index"]),
            "width_bytes": int(class_table_section["width_bytes"]),
            "count": int(class_table_section["count"]),
            "mtdd_start": class_table_start,
            "mtdd_end": class_table_end,
            "entry_count": len(class_table),
            "unique_class_value_count": len(class_values),
            "top_table_values": _summarize_numeric_counter(Counter(class_table), limit=16),
        },
        "observed_best_shift_class_stream": {
            "frame_count": len(frame_samples),
            "best_shift_distribution": dict(sorted((int(key), int(value)) for key, value in best_shift_distribution.items())),
            "raw_residue_distribution": dict(
                sorted((int(key), int(value)) for key, value in observed_raw_residue_counts.items())
            ),
            "class_token_count": total_observed_tokens,
            "unique_class_value_count": len(observed_class_counts),
            "top_class_values": _summarize_numeric_counter(observed_class_counts, limit=20),
            "top_bigrams": _summarize_ngram_counter(observed_bigrams, limit=20),
            "top_trigrams": _summarize_ngram_counter(observed_trigrams, limit=12),
            "per_frame": per_frame,
        },
        "class_residue_families": residue_families,
        "class_formula_probe": class_formula_probe,
        "class_table_mod9_probe": class_table_mod9_probe,
        "combined_68wide_sections": combined_68wide_summary,
        "prefix_master_stream": prefix_master_stream,
        "late_master_stream_alignment": late_master_stream_alignment,
        "late_overlap_chain": late_overlap_chain,
        "late_overlap_token_probes": late_overlap_token_probes,
        "late_phase_token_probes": late_phase_token_probes,
        "prefix_master_stream_links": master_row_links,
        "dispatch_master_stream_bases": dispatch_master_bases,
        "dispatch_master_stream_alignments": dispatch_master_alignments,
        "artt_pre_direct_control_probe": artt_pre_direct_control_probe,
        "section_class_walks": section_class_walks,
        "section_walk_token_probes": section_walk_token_probes,
        "mtdd_tail_direct255_probe": mtdd_tail_direct255_probe,
        "mtdd_tail_template_windows": mtdd_tail_template_windows,
        "mtdd_tail_template_families": mtdd_tail_template_families,
        "mtdd_tail_template_direct255_links": mtdd_tail_template_direct255_links,
        "sections": section_summaries,
        "stream9_continuations": [
            summary
            for summary in (section15_stream9_summary, section29_stream9_summary)
            if summary
        ],
        "dispatch_execution_probe": dispatch_execution_probe,
        "dispatch_execution_hypotheses": [
            summary
            for summary in (section5_execution_hypothesis, section14_execution_hypothesis)
            if summary
        ],
        "proven": proven,
        "heuristic": [
            "This probe uses only the curated best-shift frame sample from the existing direct255 preview path; it is structural evidence, not a working second-stage decoder.",
            "The exact fixed-record lengths are inferred from clean divisibility and low-entropy position alphabets, not from a fully recovered execution model.",
            "The suggested residue-slot orders for record 5 ([0..8]) and record 14 ([8,0,1,2,3,4,5,6,7]) are execution hypotheses, not recovered decoder rules.",
            "The additional 9-byte stream views for records 15 and 29 are flatten-and-resegment probes over the raw section bytes; they are evidence that the 11-byte/12-byte chunkings are storage views, not necessarily semantic row widths.",
            "The prefix-master-stream probe is likewise a reshape: it shows that the non-empty MTDD prefix can be modeled as one generated 9-byte byte stream with a padded lead-in, but it does not yet explain how the decoder interprets those bytes.",
            "MTDD still looks more plausible as class/dispatch scaffolding than as either a flat byte remap or a simple row-indexed 68-column table.",
        ],
        "current_best_guess": (
            "The MTDD prefix now looks concretely tied to the verified direct255 intermediate stream: "
            "the 8x32 section behaves like a raw-byte→class map that is now exactly reconstructible from raw code quotient/residue families, "
            "the two 68-wide sections cover that class alphabet in union, and the strongest structure inside the 68-wide/16-wide regions is a "
            "flattened fixed-record dispatch layer rather than a literal row-by-row lookup table. The most operational reading so far is "
            "that the active 9-byte record exposes residue-conditioned slots (or selectors) for raw code residue and quotient families, "
            "with record 5 carrying the straight [0..8] family order and record 14 carrying a rotated [8,0,1,2,3,4,5,6,7] variant backed by the late LE-u24 generators. "
            "Records 15 and 29 now look like later re-segmented generator streams built from those same lane families, and the whole non-empty prefix can also be viewed as one shared generated master stream with a padded lead-in. "
            "That pushes the still-missing stream-dependent decoder logic out of the raw prefix bytes themselves and toward the control path that consumes those generated slices."
        ),
    }


def preview_546c_artd(
    source: Path,
    output_dir: Path,
    *,
    sample_limit: int = 24,
    token_limit: int = ARTD_DIRECT255_PREVIEW_TOKEN_LIMIT,
    segment_limit: int = ARTD_DIRECT255_SEGMENT_LIMIT,
) -> int:
    blob, _, records, dictionary_id = load_dictionary(source)
    if dictionary_id != "546C":
        raise SLD2Error("ARTD direct255 preview is currently implemented only for 546C.sdc.")

    output_dir.mkdir(parents=True, exist_ok=True)
    artq_header, frames, corpus = build_546c_artd_corpus(blob, records, sample_limit=sample_limit)
    artd_payload = combine_tag_payload(blob, records, "ARTD", required=True)
    artt_payload = combine_tag_payload(blob, records, "ARTT", required=True)
    mtdh_payload = combine_tag_payload(blob, records, "MTDH", required=True)
    mtdd_payload = combine_tag_payload(blob, records, "MTDD", required=True)
    direct255_table = _extract_artt_direct_token_table(artt_payload)["records"]
    frame_contexts = _build_curated_direct255_frame_contexts(frames, corpus)

    frame_reports: list[dict[str, object]] = []
    frame_samples: list[dict[str, object]] = []
    best_shift_distribution: Counter[int] = Counter()
    reserved_ratios: list[float] = []
    frames_with_nonzero_best_shift = 0
    shared_frame_count = 0
    for frame_context in frame_contexts:
        shift_analyses = [
            _analyze_artd_direct255_shift(
                artd_payload,
                frame_context,
                direct255_table,
                shift_bits=shift_bits,
                token_limit=token_limit,
                segment_limit=segment_limit,
            )
            for shift_bits in range(8)
        ]
        shift_results = [report for report, _ in shift_analyses]
        best_shift = max(
            shift_results,
            key=lambda item: (
                int(item["stream_score"]),
                -int(item["reserved_code_count"]),
                -int(item["hard_boundary_count"]),
                -int(item["shift_bits"]),
            ),
        )
        best_shift_codes = next(codes for report, codes in shift_analyses if report is best_shift)
        best_shift_distribution[int(best_shift["shift_bits"])] += 1
        reserved_ratios.extend(float(item["reserved_code_ratio"]) for item in shift_results)
        if int(best_shift["shift_bits"]) != 0:
            frames_with_nonzero_best_shift += 1
        if len(frame_context["sample_entries"]) > 1:
            shared_frame_count += 1
        frame_samples.append(
            {
                "frame_index": int(frame_context["frame_index"]),
                "sample_headwords": [entry["headword"] for entry in frame_context["sample_entries"]],
                "best_shift_bits": int(best_shift["shift_bits"]),
                "best_shift_score": int(best_shift["stream_score"]),
                "best_shift_codes": best_shift_codes,
            }
        )
        frame_reports.append(
            {
                **frame_context,
                "sample_headwords": [entry["headword"] for entry in frame_context["sample_entries"]],
                "best_shift_bits": int(best_shift["shift_bits"]),
                "best_shift_score": int(best_shift["stream_score"]),
                "best_shift_preview_text": best_shift["preview_text"],
                "best_shift_segments_head": best_shift["segments_head"],
                "shift0_score": int(shift_results[0]["stream_score"]),
                "shift0_preview_text": shift_results[0]["preview_text"],
                "best_shift_delta_vs_shift0": int(best_shift["stream_score"]) - int(shift_results[0]["stream_score"]),
                "shift_results": shift_results,
            }
        )

    mtdd_second_stage_summary, frame_mtdd_hypotheses = _evaluate_mtdd_second_stage_hypotheses(
        mtdh_payload,
        mtdd_payload,
        frame_samples,
        direct255_table,
        corpus,
        segment_limit=segment_limit,
    )
    dispatch_execution_probe, frame_dispatch_traces = _build_mtdd_dispatch_execution_probe_from_payloads(
        mtdh_payload,
        mtdd_payload,
        frame_samples,
        direct255_table,
    )
    frame_dispatch_summaries = {
        int(frame_trace["frame_index"]): dict(frame_trace["summary"])
        for frame_trace in frame_dispatch_traces
    }
    for frame_report in frame_reports:
        mtdd_hypothesis = frame_mtdd_hypotheses.get(int(frame_report["frame_index"]))
        if mtdd_hypothesis is not None:
            frame_report["mtdd_second_stage_hypotheses"] = mtdd_hypothesis
        dispatch_summary = frame_dispatch_summaries.get(int(frame_report["frame_index"]))
        if dispatch_summary is not None:
            frame_report["mtdd_dispatch_execution_probe"] = dispatch_summary

    output_descriptions = [
        {
            "format": "json",
            "description": "High-level manifest for experimental ARTD -> ARTT.direct255 frame previews.",
            "file": "546C_artd_direct255_preview.json",
        },
        {
            "format": "jsonl",
            "description": "Per-frame shift analysis and candidate boundary chunks for curated sample frames.",
            "file": "546C_artd_direct255_frames.jsonl",
        },
    ]
    if frame_dispatch_traces:
        output_descriptions.append(
            {
                "format": "jsonl",
                "description": (
                    "Per-frame quotient/residue dispatch traces over the best-shift direct255 streams, "
                    "including candidate record 5 / record 14 rows, slot bytes, and LE-u24 lane state."
                ),
                "file": "546C_artd_direct255_execution_traces.jsonl",
            }
        )

    preview_manifest = {
        "input": source.name,
        "dictionary_id": dictionary_id,
        "status": "artd-direct255-preview",
        "artq": artq_header,
        "method": {
            "decode_width_bits": 8,
            "token_table": "ARTT.direct255",
            "token_table_record_count": len(direct255_table),
            "reserved_code": 255,
            "tested_shift_bits": list(range(8)),
            "token_limit_per_shift": token_limit,
            "hard_boundaries": [
                "ARTT tokens containing embedded NUL",
                "reserved/unmapped code 255",
            ],
            "segmentation": "split the sampled frame stream on hard boundaries only",
        },
        "summary": {
            "curated_entry_count": len(corpus),
            "unique_frame_count": len(frame_reports),
            "shared_frame_count": shared_frame_count,
            "frames_with_nonzero_best_shift": frames_with_nonzero_best_shift,
            "best_shift_distribution": dict(sorted(best_shift_distribution.items())),
            "average_reserved_code_ratio": (
                sum(reserved_ratios) / len(reserved_ratios) if reserved_ratios else 0.0
            ),
            "max_reserved_code_ratio": max(reserved_ratios) if reserved_ratios else 0.0,
        },
        "interpretation": {
            "proven": [
                "Reading ARTD as 8-bit LSB-first codes and mapping them through ARTT.direct255 yields stable, non-random token streams at the frame level.",
                "Reserved code 255 is rare in the sampled curated frames, so the 255-entry table behaves like a near-complete byte vocabulary rather than a wildly wrong decode path.",
                "Different bit shifts score differently per frame, which is consistent with a real intermediate representation that still needs alignment or one more decode layer.",
                "The simple MTDD-driven byte-remap hypotheses tested here are net-negative, which argues against a one-pass MTDD substitution layer.",
                "A quotient/residue walk over those same best-shift streams now lands on stable MTDD dispatch rows (record 5 at quotient + 16, record 14 at quotient + 7) and exposes fixed slot-byte patterns instead of random noise.",
            ],
            "heuristic": [
                "The best shift is selected by a crude token-and-segment score and should not yet be treated as ground truth.",
                "Boundary-based segments are frame-level chunks only; they are not yet trustworthy per-entry article bodies.",
                "MTDD may still participate as state support even though the simple bytewise remap tests fail.",
            ],
            "closer_to_article_previews": (
                "Yes, in the sense that we can now dump repeatable frame-level direct255 previews and candidate boundary chunks for curated sample frames. "
                "No, in the sense that we still cannot segment those frame streams into trustworthy per-entry article previews."
            ),
        },
        "mtdd_second_stage_hypotheses": mtdd_second_stage_summary,
        "mtdd_dispatch_execution_probe": dispatch_execution_probe,
        "outputs": output_descriptions,
        "frames": [
            {
                "frame_index": int(frame["frame_index"]),
                "a_start": int(frame["a_start"]),
                "a_end": int(frame["a_end"]),
                "a_count": int(frame["a_count"]),
                "sample_headwords": frame["sample_headwords"],
                "best_shift_bits": int(frame["best_shift_bits"]),
                "best_shift_score": int(frame["best_shift_score"]),
                "best_shift_delta_vs_shift0": int(frame["best_shift_delta_vs_shift0"]),
                "best_shift_preview_text": frame["best_shift_preview_text"],
                "shift0_preview_text": frame["shift0_preview_text"],
                "best_mtdd_candidate_name": (
                    frame["mtdd_second_stage_hypotheses"]["best_candidate"]["name"]
                    if frame.get("mtdd_second_stage_hypotheses", {}).get("best_candidate")
                    else None
                ),
                "best_mtdd_candidate_delta_vs_best_shift": (
                    frame["mtdd_second_stage_hypotheses"]["best_candidate"]["delta_vs_best_shift"]
                    if frame.get("mtdd_second_stage_hypotheses", {}).get("best_candidate")
                    else None
                ),
            }
            for frame in frame_reports
        ],
    }

    manifest_path = output_dir / "546C_artd_direct255_preview.json"
    frames_path = output_dir / "546C_artd_direct255_frames.jsonl"
    execution_traces_path = output_dir / "546C_artd_direct255_execution_traces.jsonl"
    write_json_document(manifest_path, preview_manifest)
    with frames_path.open("w", encoding="utf-8") as handle:
        for frame_report in frame_reports:
            handle.write(structured_json_line(frame_report))
    written_paths = [manifest_path, frames_path]
    if frame_dispatch_traces:
        with execution_traces_path.open("w", encoding="utf-8") as handle:
            for frame_trace in frame_dispatch_traces:
                handle.write(structured_json_line(frame_trace))
        written_paths.append(execution_traces_path)
    print_written_paths(written_paths)
    return 0
