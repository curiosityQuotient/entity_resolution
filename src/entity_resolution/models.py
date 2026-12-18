from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Mention:
    """A single mention of an entity in a document."""

    mention_id: str
    text: str
    entity_type: str
    doc_id: str
    context: str

    def __post_init__(self) -> None:
        for field_name in ("mention_id", "text", "entity_type", "doc_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if not isinstance(self.context, str):
            raise ValueError("context must be a string")
