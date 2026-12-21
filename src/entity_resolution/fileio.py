from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .models import Mention

_REQUIRED_FIELDS = ("mention_id", "text", "entity_type", "doc_id", "context")
_OPTIONAL_FIELDS = ("source_entity_id", "canonical_name", "aliases")
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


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
    kwargs: dict[str, Any] = {field: row[field] for field in _REQUIRED_FIELDS}
    for field in _OPTIONAL_FIELDS:
        if field in row:
            kwargs[field] = row[field]
    try:
        return Mention(**kwargs)
    except (TypeError, ValueError) as exc:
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


def _token_tuple(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN_PATTERN.findall(text.casefold()))


def _is_prefix_fragment(shorter: Mention, longer: Mention) -> bool:
    if shorter.doc_id != longer.doc_id or shorter.context != longer.context:
        return False
    left = _token_tuple(shorter.text)
    right = _token_tuple(longer.text)
    return bool(left) and len(left) < len(right) and right[: len(left)] == left


def _parse_entity_export(data: dict[str, Any]) -> list[Mention]:
    entities = data.get("entities")
    if not isinstance(entities, list):
        raise InputError("Entity export field 'entities' must be a JSON array")

    source = data.get("source")
    if not isinstance(source, str) or not source.strip():
        raise InputError("Entity export is missing required top-level field: source")
    doc_id = source.strip()

    parsed_entities: list[list[Mention]] = []
    for entity_index, entity in enumerate(entities):
        if not isinstance(entity, dict):
            raise InputError(f"Entity at index {entity_index} must be a JSON object")
        entity_type = entity.get("entity_type")
        if not isinstance(entity_type, str) or not entity_type.strip():
            raise InputError(
                f"Entity at index {entity_index} is missing required field: entity_type"
            )
        raw_mentions = entity.get("mentions")
        if not isinstance(raw_mentions, list):
            raise InputError(
                f"Entity at index {entity_index} is missing required field: mentions"
            )

        raw_entity_id = entity.get("id")
        source_entity_id = (
            raw_entity_id.strip()
            if isinstance(raw_entity_id, str) and raw_entity_id.strip()
            else f"entity_{entity_index}"
        )
        raw_canonical_name = entity.get("canonical_name")
        canonical_name = (
            raw_canonical_name.strip()
            if isinstance(raw_canonical_name, str) and raw_canonical_name.strip()
            else None
        )
        raw_aliases = entity.get("aliases", [])
        if raw_aliases is None:
            raw_aliases = []
        if not isinstance(raw_aliases, list):
            raise InputError(
                f"Entity at index {entity_index} field 'aliases' must be a JSON array"
            )

        entity_mentions: list[Mention] = []
        for mention_index, raw_mention in enumerate(raw_mentions):
            location = (
                f"Entity at index {entity_index}, mention at index {mention_index}"
            )
            if not isinstance(raw_mention, dict):
                raise InputError(f"{location} must be a JSON object")
            missing = [
                field
                for field in ("id", "text", "passage")
                if field not in raw_mention
            ]
            if missing:
                raise InputError(
                    f"{location} is missing required field(s): " + ", ".join(missing)
                )
            try:
                entity_mentions.append(
                    Mention(
                        mention_id=raw_mention["id"],
                        text=raw_mention["text"],
                        entity_type=entity_type,
                        doc_id=doc_id,
                        context=raw_mention["passage"],
                        source_entity_id=source_entity_id,
                        canonical_name=canonical_name,
                        aliases=tuple(raw_aliases),
                    )
                )
            except ValueError as exc:
                raise InputError(f"{location}: {exc}") from exc
        parsed_entities.append(entity_mentions)

    all_mentions = [
        mention for entity_mentions in parsed_entities for mention in entity_mentions
    ]
    _ensure_unique(all_mentions)

    mentions: list[Mention] = []
    for entity_mentions in parsed_entities:
        if entity_mentions and all(
            any(
                _is_prefix_fragment(mention, other)
                for other in all_mentions
                if other.source_entity_id != mention.source_entity_id
            )
            for mention in entity_mentions
        ):
            # A pure prefix fragment of another entity's label (for example
            # "Oil Spill" extracted from "Oil Spill Response Contractor") is an
            # extraction artifact rather than an independent entity.
            continue
        mentions.extend(entity_mentions)
    return mentions


def parse_mentions(text: str) -> list[Mention]:
    """Parse mentions from a flat list or an entity-extraction export.

    Accepted shapes:
    - JSON array of mention objects
    - ``{"mentions": [...]}``
    - one mention object
    - entity extraction export: ``{"source": ..., "entities": [{"entity_type": ...,
      "mentions": [{"id": ..., "text": ..., "passage": ...}]}]}``
    - JSON Lines of mention objects
    """

    stripped = text.strip()
    if not stripped:
        return []

    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return _parse_jsonl(text)

    if isinstance(data, dict):
        if "entities" in data:
            return _parse_entity_export(data)
        data = data["mentions"] if "mentions" in data else [data]
    if not isinstance(data, list):
        raise InputError(
            "Input must be a JSON array of mentions, a {'mentions': [...]} "
            "object, an entity extraction export with 'source' and 'entities', "
            "or JSON Lines"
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


def _mention_to_payload(mention: Mention) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "mention_id": mention.mention_id,
        "text": mention.text,
        "entity_type": mention.entity_type,
        "doc_id": mention.doc_id,
        "context": mention.context,
    }
    if mention.source_entity_id is not None:
        payload["source_entity_id"] = mention.source_entity_id
    if mention.canonical_name is not None:
        payload["canonical_name"] = mention.canonical_name
    if mention.aliases:
        payload["aliases"] = list(mention.aliases)
    return payload


def clusters_to_payload(
    clusters: Mapping[str, Sequence[Mention]],
) -> dict[str, Any]:
    """Convert internal clusters to a stable JSON-serializable payload."""

    return {
        "clusters": [
            {
                "cluster_id": f"cluster_{index}",
                "mentions": [
                    _mention_to_payload(mention) for mention in members
                ],
            }
            for index, members in enumerate(clusters.values(), start=1)
        ]
    }
