from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .models import Mention

_REQUIRED_FIELDS = ("mention_id", "text", "entity_type", "doc_id", "context")


class InputError(ValueError):
    """Raised when mention input is malformed."""


def mention_from_dict(row: Any) -> Mention:
    if not isinstance(row, dict):
        raise InputError("Each mention must be a JSON object")
    missing = [field for field in _REQUIRED_FIELDS if field not in row]
    if missing:
        raise InputError(
            "Mention is missing required field(s): " + ", ".join(missing)
        )
    try:
        return Mention(**{field: row[field] for field in _REQUIRED_FIELDS})
    except ValueError as exc:
        raise InputError(str(exc)) from exc


def _ensure_unique(mentions: Sequence[Mention]) -> None:
    seen: set[str] = set()
    for mention in mentions:
        if mention.mention_id in seen:
            raise InputError(f"Duplicate mention_id: {mention.mention_id!r}")
        seen.add(mention.mention_id)


def _parse_jsonl(text: str) -> list[Mention]:
    mentions: list[Mention] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise InputError(
                f"Invalid JSON on line {line_number}: {exc.msg}"
            ) from exc
        try:
            mentions.append(mention_from_dict(row))
        except InputError as exc:
            raise InputError(f"Line {line_number}: {exc}") from exc
    _ensure_unique(mentions)
    return mentions


def parse_mentions(text: str) -> list[Mention]:
    """Parse mentions from a JSON array, a ``{"mentions": [...]}`` object, or JSONL."""

    stripped = text.strip()
    if not stripped:
        return []

    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return _parse_jsonl(text)

    if isinstance(data, dict):
        data = data["mentions"] if "mentions" in data else [data]
    if not isinstance(data, list):
        raise InputError(
            "Input must be a JSON array of mentions, a {'mentions': [...]} "
            "object, or JSON Lines"
        )

    mentions: list[Mention] = []
    for index, row in enumerate(data):
        try:
            mentions.append(mention_from_dict(row))
        except InputError as exc:
            raise InputError(f"Mention at index {index}: {exc}") from exc
    _ensure_unique(mentions)
    return mentions


def load_mentions(path: str | Path) -> list[Mention]:
    """Read and parse mentions from a UTF-8 JSON or JSONL file."""

    return parse_mentions(Path(path).read_text(encoding="utf-8"))


def clusters_to_payload(
    clusters: Mapping[str, Sequence[Mention]],
) -> dict[str, Any]:
    """Convert internal clusters to a stable JSON-serializable payload."""

    return {
        "clusters": [
            {
                "cluster_id": f"cluster_{index}",
                "mentions": [asdict(mention) for mention in members],
            }
            for index, members in enumerate(clusters.values(), start=1)
        ]
    }
