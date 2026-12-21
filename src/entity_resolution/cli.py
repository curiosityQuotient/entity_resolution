from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from ._version import __version__
from .client import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_GREEDINESS,
    GREEDINESS_LEVELS,
    OpenRouterError,
)
from .fileio import (
    InputError,
    clusters_to_payload,
    load_mentions,
    parse_mentions,
)
from .gsn import clusters_to_gsn_dataset
from .models import Mention
from .resolver import resolve_mentions
from .samples import SAMPLE_MENTIONS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="entity-resolution",
        description=(
            "Cluster mentions that refer to the same real-world entity using "
            "OpenRouter embeddings and chat adjudication."
        ),
    )
    parser.add_argument(
        "input",
        nargs="?",
        help=(
            "Path to a mentions JSON/JSONL file, or '-' to read from stdin. "
            "Omit to run the built-in sample."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Same-type candidates to retrieve per mention (default: 4).",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.0,
        help="Minimum cosine similarity for a candidate pair (default: 0.0).",
    )
    parser.add_argument(
        "--embed-model",
        default=None,
        help=(
            "OpenRouter embedding model (default: OPENROUTER_EMBED_MODEL or "
            f"{DEFAULT_EMBED_MODEL})."
        ),
    )
    parser.add_argument(
        "--chat-model",
        default=None,
        help=(
            "OpenRouter chat model for adjudication (default: "
            f"OPENROUTER_CHAT_MODEL or {DEFAULT_CHAT_MODEL})."
        ),
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Concurrent adjudication requests (default: 4).",
    )
    parser.add_argument(
        "--greediness",
        choices=GREEDINESS_LEVELS,
        default=DEFAULT_GREEDINESS,
        help=(
            "Adjudication merge policy: strict, balanced, or aggressive "
            f"(default: {DEFAULT_GREEDINESS})."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Texts per embeddings request (default: 64).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Adjudication sampling temperature (default: 0.0).",
    )
    parser.add_argument(
        "--no-temperature",
        action="store_true",
        help=(
            "Omit the temperature parameter entirely. Useful for reasoning "
            "models that reject an explicit temperature."
        ),
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write output to this file instead of stdout.",
    )
    parser.add_argument(
        "--gsn-output",
        type=Path,
        default=None,
        help=(
            "Also write the resolved clusters as a GSN safety-case dataset "
            "conforming to gsn-dataset.schema.json."
        ),
    )
    parser.add_argument(
        "--gsn-case-id",
        default=None,
        help="Safety case ID for --gsn-output (default: derived from case title).",
    )
    parser.add_argument(
        "--gsn-case-title",
        default=None,
        help="Safety case title for --gsn-output (default: derived from source).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _format_text(clusters: Mapping[str, Sequence[Mention]]) -> str:
    lines = []
    for index, members in enumerate(clusters.values(), start=1):
        labels = [f"{mention.mention_id}:{mention.text}" for mention in members]
        lines.append(f"Cluster {index}: {labels}")
    return "\n".join(lines) + ("\n" if lines else "")


def _format_json(clusters: Mapping[str, Sequence[Mention]]) -> str:
    return json.dumps(clusters_to_payload(clusters), indent=2, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.no_temperature and not (0.0 <= args.temperature <= 2.0):
        parser.error("--temperature must be between 0.0 and 2.0")

    try:
        if args.input is None:
            mentions = list(SAMPLE_MENTIONS)
        elif args.input == "-":
            mentions = parse_mentions(sys.stdin.read())
        else:
            mentions = load_mentions(args.input)

        clusters = resolve_mentions(
            mentions,
            top_k=args.top_k,
            embed_model=args.embed_model,
            chat_model=args.chat_model,
            min_similarity=args.min_similarity,
            batch_size=args.batch_size,
            max_workers=args.max_workers,
            temperature=None if args.no_temperature else args.temperature,
            greediness=args.greediness,
        )

        rendered = (
            _format_json(clusters)
            if args.format == "json"
            else _format_text(clusters)
        )
        if args.output is not None:
            args.output.write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
        if args.gsn_output is not None:
            dataset = clusters_to_gsn_dataset(
                clusters,
                case_id=args.gsn_case_id,
                case_title=args.gsn_case_title,
            )
            args.gsn_output.write_text(
                json.dumps(dataset, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return 0
    except (InputError, OpenRouterError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
