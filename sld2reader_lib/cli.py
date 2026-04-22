from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .aliasing import ALIAS_MODE_FORMAT_FAITHFUL, SUPPORTED_ALIAS_MODES
from .artd import analyze_546c_artd, analyze_546c_article_codec
from .artd_preview import preview_546c_artd
from .exporters import export_decoded, export_readable
from .inspection import format_human_summary, inspection_summary
from .shared import SLD2Error
from .validation import validate_546c


def cmd_inspect(args: argparse.Namespace) -> int:
    summaries = [inspection_summary(Path(item)) for item in args.files]
    if args.json:
        json.dump(summaries if len(summaries) > 1 else summaries[0], sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
        return 0

    for index, summary in enumerate(summaries):
        if index:
            print()
        print(format_human_summary(summary))
    return 0


def cmd_export_readable(args: argparse.Namespace) -> int:
    return export_readable(Path(args.file), Path(args.output_dir))


def cmd_export_decoded(args: argparse.Namespace) -> int:
    return export_decoded(
        Path(args.file),
        Path(args.output_dir),
        include_missing_h_placeholders=args.include_missing_h_placeholders,
        alias_mode=args.alias_mode,
    )


def cmd_analyze_546c_artd(args: argparse.Namespace) -> int:
    return analyze_546c_artd(
        Path(args.file),
        Path(args.output_dir),
        sample_limit=args.sample_limit,
    )


def cmd_analyze_546c_article_codec(args: argparse.Namespace) -> int:
    return analyze_546c_article_codec(
        Path(args.file),
        Path(args.output_dir),
        sample_limit=args.sample_limit,
    )


def cmd_preview_546c_artd(args: argparse.Namespace) -> int:
    return preview_546c_artd(
        Path(args.file),
        Path(args.output_dir),
        sample_limit=args.sample_limit,
        token_limit=args.token_limit,
        segment_limit=args.segment_limit,
    )


def cmd_validate_546c(args: argparse.Namespace) -> int:
    return validate_546c(
        Path(args.file),
        Path(args.output_dir),
        external_smoke_test=args.external_smoke_test,
        alias_mode=args.alias_mode,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect SLD2 dictionary files and export readable, first-pass open, "
            "or experimental direct-decoded data. This tool is safe for BYO-files workflows: "
            "it does not bundle dictionary content."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Print a metadata summary for one or more .sdc files.",
    )
    inspect_parser.add_argument("files", nargs="+", help="One or more .sdc files to inspect.")
    inspect_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of the text summary.",
    )
    inspect_parser.set_defaults(func=cmd_inspect)

    export_parser = subparsers.add_parser(
        "export-readable",
        help="Export directly readable UTF-16 tables into a directory.",
    )
    export_parser.add_argument("file", help="A single .sdc file to export from.")
    export_parser.add_argument("output_dir", help="Destination directory.")
    export_parser.set_defaults(func=cmd_export_readable)

    decoded_parser = subparsers.add_parser(
        "export-decoded",
        help="Export the best currently understood open form for supported dictionaries.",
    )
    decoded_parser.add_argument(
        "--include-missing-h-placeholders",
        action="store_true",
        help=(
            "Retained for the legacy 546C A/B/H baseline export path. The full 546C "
            "ARTD export ignores this flag because it decodes every A article directly."
        ),
    )
    decoded_parser.add_argument(
        "--alias-mode",
        choices=SUPPORTED_ALIAS_MODES,
        default=ALIAS_MODE_FORMAT_FAITHFUL,
        help=(
            "How to treat 546C B-layer lookup terms: format-faithful keeps only display-safe variants as "
            "exported aliases, while legacy emits every raw B term as an alias."
        ),
    )
    decoded_parser.add_argument("file", help="A single .sdc file to export from.")
    decoded_parser.add_argument("output_dir", help="Destination directory.")
    decoded_parser.set_defaults(func=cmd_export_decoded)

    artd_parser = subparsers.add_parser(
        "analyze-546c-artd",
        help="Write ARTQ/ARTD framing analysis and a curated 546C sample corpus.",
    )
    artd_parser.add_argument("file", help="A single 546C.sdc file to analyze.")
    artd_parser.add_argument("output_dir", help="Destination directory.")
    artd_parser.add_argument(
        "--sample-limit",
        type=int,
        default=24,
        help="Maximum number of curated sample entries to include in the analysis manifest.",
    )
    artd_parser.set_defaults(func=cmd_analyze_546c_artd)

    article_codec_parser = subparsers.add_parser(
        "analyze-546c-article-codec",
        help="Write structured ARTS/ARTT/MTD summaries for the deeper 546C article codec.",
    )
    article_codec_parser.add_argument("file", help="A single 546C.sdc file to analyze.")
    article_codec_parser.add_argument("output_dir", help="Destination directory.")
    article_codec_parser.add_argument(
        "--sample-limit",
        type=int,
        default=24,
        help="Maximum number of curated sample entries to attach for frame context.",
    )
    article_codec_parser.set_defaults(func=cmd_analyze_546c_article_codec)

    preview_parser = subparsers.add_parser(
        "preview-546c-artd",
        help="Write experimental ARTD -> ARTT.direct255 frame previews for curated 546C sample frames.",
    )
    preview_parser.add_argument("file", help="A single 546C.sdc file to analyze.")
    preview_parser.add_argument("output_dir", help="Destination directory.")
    preview_parser.add_argument(
        "--sample-limit",
        type=int,
        default=24,
        help="Maximum number of curated sample entries to use when selecting frames.",
    )
    preview_parser.add_argument(
        "--token-limit",
        type=int,
        default=512,
        help="Maximum number of 8-bit codes to sample per frame shift.",
    )
    preview_parser.add_argument(
        "--segment-limit",
        type=int,
        default=8,
        help="Maximum number of candidate boundary chunks to retain per shift.",
    )
    preview_parser.set_defaults(func=cmd_preview_546c_artd)

    validate_parser = subparsers.add_parser(
        "validate-546c",
        help="Validate the current 546C export and write a regression report.",
    )
    validate_parser.add_argument("file", help="A single 546C.sdc file to validate.")
    validate_parser.add_argument("output_dir", help="Destination directory.")
    validate_parser.add_argument(
        "--external-smoke-test",
        action="store_true",
        help="Also convert the generated DSL to StarDict with pyglossary if it is available on PATH.",
    )
    validate_parser.add_argument(
        "--alias-mode",
        choices=SUPPORTED_ALIAS_MODES,
        default=ALIAS_MODE_FORMAT_FAITHFUL,
        help=(
            "Validate either the default format-faithful alias export or the legacy broad B-term alias mode."
        ),
    )
    validate_parser.set_defaults(func=cmd_validate_546c)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except SLD2Error as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
