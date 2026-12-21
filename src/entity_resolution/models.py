from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Mention:
    """A single mention of an entity in a document.

    ``source_entity_id``, ``canonical_name``, and ``aliases`` are optional
    provenance populated for entity-extraction exports. Mentions sharing a
    ``source_entity_id`` came from the same extracted entity and are treated
    as known co-referent during resolution.
    """

    mention_id: str
    text: str
    entity_type: str
    doc_id: str
    context: str
    source_entity_id: str | None = None
    canonical_name: str | None = None
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("mention_id", "text", "entity_type", "doc_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if not isinstance(self.context, str):
            raise ValueError("context must be a string")
        if self.source_entity_id is not None:
            if not isinstance(self.source_entity_id, str) or not self.source_entity_id.strip():
                raise ValueError(
                    "source_entity_id must be a non-empty string or None"
                )
            object.__setattr__(
                self, "source_entity_id", self.source_entity_id.strip()
            )
        if self.canonical_name is not None:
            if not isinstance(self.canonical_name, str) or not self.canonical_name.strip():
                raise ValueError("canonical_name must be a non-empty string or None")
            object.__setattr__(self, "canonical_name", self.canonical_name.strip())
        if isinstance(self.aliases, (str, bytes)) or not isinstance(
            self.aliases, Iterable
        ):
            raise ValueError("aliases must be an iterable of strings")
        normalized_aliases: list[str] = []
        for alias in self.aliases:
            if not isinstance(alias, str) or not alias.strip():
                raise ValueError("aliases must contain only non-empty strings")
            normalized_aliases.append(alias.strip())
        object.__setattr__(self, "aliases", tuple(normalized_aliases))
