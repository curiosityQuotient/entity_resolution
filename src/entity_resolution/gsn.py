from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .fileio import mention_from_dict
from .models import Mention

# The extractor taxonomy groups entity types into five review categories.
ENTITY_TYPE_CATEGORY: dict[str, str] = {
    "chemical_hazard": "hazard",
    "physical_hazard": "hazard",
    "biological_hazard": "hazard",
    "process_hazard": "hazard",
    "human_receptor": "receptor",
    "ecological_receptor": "receptor",
    "environmental_media": "receptor",
    "infrastructure": "receptor",
    "transport_mechanism": "pathway",
    "exposure_route": "pathway",
    "engineered_control": "control",
    "administrative_control": "control",
    "natural_attenuation": "control",
    "location": "contextual",
    "timeframe": "contextual",
    "condition": "contextual",
    "regulatory_reference": "contextual",
}

# The canonical GSN schema only permits GOAL, STRATEGY, SOLUTION, CONTEXT,
# ASSUMPTION, JUSTIFICATION and MODULE. Controls are the evidence-producing
# items, so they become SOLUTION nodes. Everything else bounds the case and
# becomes a CONTEXT node.
CATEGORY_NODE_TYPE: dict[str, str] = {
    "hazard": "CONTEXT",
    "receptor": "CONTEXT",
    "pathway": "CONTEXT",
    "control": "SOLUTION",
    "contextual": "CONTEXT",
}

GSN_ROLES = ("REVIEWER", "LEAD_ASSESSOR", "AUTHOR", "ADMIN")


def _utc_timestamp(value: str | datetime | None = None) -> str:
    if value is None:
        moment = datetime.now(timezone.utc)
    elif isinstance(value, datetime):
        moment = value
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("created_at must be a non-empty ISO 8601 timestamp")
        try:
            moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(
                f"created_at is not a valid ISO 8601 timestamp: {value!r}"
            ) from exc
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
    else:
        raise ValueError("created_at must be a datetime, ISO 8601 string, or None")

    return (
        moment.astimezone(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")


def _source_title(doc_ids: Sequence[str]) -> str:
    if not doc_ids:
        return "Entity Resolution"
    base = Path(doc_ids[0]).name
    for suffix in (
        ".entities.resolved.json",
        ".entities.json",
        ".resolved.json",
        ".json",
        ".pdf",
    ):
        if base.casefold().endswith(suffix):
            base = base[: -len(suffix)]
            break
    title = re.sub(r"[_-]+", " ", base).strip()
    return title or "Entity Resolution"


def _coerce_mention(value: Mention | Mapping[str, Any]) -> Mention:
    if isinstance(value, Mention):
        return value
    return mention_from_dict(value)


def _normalize_clusters(
    clusters: Mapping[str, Any] | Sequence[Any],
) -> list[tuple[str, list[Mention]]]:
    """Accept internal clusters, CLI JSON payloads, or a list of clusters."""

    raw_clusters: Any
    if isinstance(clusters, Mapping):
        if "clusters" in clusters:
            raw_clusters = clusters["clusters"]
        else:
            raw_clusters = [
                {"cluster_id": f"cluster_{index}", "mentions": members}
                for index, (_, members) in enumerate(clusters.items(), start=1)
            ]
    else:
        raw_clusters = clusters

    if not isinstance(raw_clusters, Sequence) or isinstance(
        raw_clusters, (str, bytes)
    ):
        raise TypeError("clusters must be a mapping or a sequence of clusters")

    normalized: list[tuple[str, list[Mention]]] = []
    seen_mention_ids: set[str] = set()
    for index, raw_cluster in enumerate(raw_clusters, start=1):
        if not isinstance(raw_cluster, Mapping):
            raise TypeError(f"Cluster at index {index - 1} must be an object")
        raw_mentions = raw_cluster.get("mentions")
        if not isinstance(raw_mentions, Sequence) or isinstance(
            raw_mentions, (str, bytes)
        ):
            raise TypeError(
                f"Cluster at index {index - 1} must contain a 'mentions' array"
            )
        cluster_id = str(raw_cluster.get("cluster_id") or f"cluster_{index}")
        members = [_coerce_mention(raw) for raw in raw_mentions]
        if not members:
            continue
        for member in members:
            if member.mention_id in seen_mention_ids:
                raise ValueError(
                    f"Duplicate mention_id across clusters: {member.mention_id!r}"
                )
            seen_mention_ids.add(member.mention_id)
        normalized.append((cluster_id, members))
    return normalized


def _cluster_title(members: Sequence[Mention]) -> str:
    counts = Counter(member.text for member in members)
    first_index: dict[str, int] = {}
    for index, member in enumerate(members):
        first_index.setdefault(member.text, index)
    return max(counts, key=lambda text: (counts[text], -first_index[text]))


def _digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _artifact_type(doc_id: str) -> str:
    suffix = Path(doc_id).suffix.casefold()
    if suffix == ".pdf":
        return "PDF_REPORT"
    return "DATASET"


def clusters_to_gsn_dataset(
    clusters: Mapping[str, Any] | Sequence[Any],
    *,
    case_id: str | None = None,
    case_title: str | None = None,
    domain: str = "Entity resolution",
    created_at: str | datetime | None = None,
    version_label: str = "v1.0",
    version_id: str = "ver-entity-resolution",
    user_id: str = "u-entity-resolution",
    user_display_name: str = "Entity Resolution",
    user_role: str = "REVIEWER",
    user_role_label: str = "Entity Resolution Reviewer",
    user_initials: str = "ER",
) -> dict[str, Any]:
    """Convert resolved clusters into a canonical GSN safety-case dataset.

    Each cluster becomes a GSN node. Control entities become ``SOLUTION`` nodes;
    all other categories become ``CONTEXT`` nodes. A root ``GOAL`` links to every
    node, and each mention becomes an evidence artifact plus an evidence link.

    The returned object conforms to ``gsn-dataset.schema.json`` (Draft 2020-12).
    """

    if user_role not in GSN_ROLES:
        raise ValueError(f"user_role must be one of: {', '.join(GSN_ROLES)}")
    if not 1 <= len(user_initials) <= 4:
        raise ValueError("user_initials must contain 1 to 4 characters")
    if not version_label.strip():
        raise ValueError("version_label must be non-empty")
    if not version_id.strip():
        raise ValueError("version_id must be non-empty")
    if not case_id or not case_id.strip():
        case_id = None
    if not case_title or not case_title.strip():
        case_title = None

    normalized = _normalize_clusters(clusters)
    mention_count = sum(len(members) for _, members in normalized)
    source_documents = sorted(
        {member.doc_id for _, members in normalized for member in members}
    )
    timestamp = _utc_timestamp(created_at)

    resolved_title = case_title or _source_title(source_documents)
    resolved_case_id = case_id or f"sc-{_slug(resolved_title) or 'entity-resolution'}"
    width = max(3, len(str(len(normalized))))

    root_id = "G1"
    root_statement = (
        f"The safety case is supported by {len(normalized)} resolved entities "
        f"extracted from {len(source_documents)} source document(s), based on "
        f"{mention_count} mentions."
    )
    nodes: list[dict[str, Any]] = [
        {
            "id": root_id,
            "version_id": version_id,
            "type": "GOAL",
            "title": resolved_title,
            "statement": root_statement,
            "parent_tree_id": None,
            "is_undeveloped": False,
            "is_instantiated": True,
            "change_status": "UNCHANGED",
            "subtree_digest": _digest(
                {"title": resolved_title, "statement": root_statement}
            ),
            "metadata": {
                "adapter": "entity-resolution",
                "source_documents": source_documents,
                "cluster_count": len(normalized),
                "mention_count": mention_count,
            },
        }
    ]
    edges: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    evidence_links: list[dict[str, Any]] = []

    for cluster_index, (cluster_id, members) in enumerate(normalized, start=1):
        node_id = f"E{cluster_index:0{width}d}"
        entity_type = members[0].entity_type
        category = ENTITY_TYPE_CATEGORY.get(entity_type.strip().casefold(), "contextual")
        node_type = CATEGORY_NODE_TYPE.get(category, "CONTEXT")
        title = _cluster_title(members)
        surface_forms = sorted({member.text for member in members})
        statement = (
            f"Resolved {category} entity of type {entity_type} from "
            f"{len(members)} mention(s). Surface forms: "
            + ", ".join(surface_forms)
            + "."
        )
        node_metadata = {
            "adapter": "entity-resolution",
            "cluster_id": cluster_id,
            "entity_type": entity_type,
            "category": category,
            "mention_count": len(members),
            "doc_ids": sorted({member.doc_id for member in members}),
            "surface_forms": surface_forms,
            "mention_ids": [member.mention_id for member in members],
        }
        nodes.append(
            {
                "id": node_id,
                "version_id": version_id,
                "type": node_type,
                "title": title,
                "statement": statement,
                "parent_tree_id": root_id,
                "is_undeveloped": False,
                "is_instantiated": True,
                "change_status": "UNCHANGED",
                "subtree_digest": _digest(
                    {
                        "title": title,
                        "statement": statement,
                        "metadata": node_metadata,
                    }
                ),
                "metadata": node_metadata,
            }
        )
        edges.append(
            {
                "id": f"edge-{root_id.casefold()}-{node_id.casefold()}",
                "version_id": version_id,
                "source_node_id": root_id,
                "target_node_id": node_id,
                "type": "SUPPORTED_BY" if node_type == "SOLUTION" else "IN_CONTEXT_OF",
                "change_status": "UNCHANGED",
                "metadata": {
                    "derived": True,
                    "cluster_id": cluster_id,
                    "category": category,
                },
            }
        )

        mention_width = max(3, len(str(len(members))))
        for mention_index, member in enumerate(members, start=1):
            suffix = f"{node_id.casefold()}-m{mention_index:0{mention_width}d}"
            artifact_id = f"art-{suffix}"
            evidence_id = f"evl-{suffix}"
            artifact_hash = _digest(
                {
                    "mention_id": member.mention_id,
                    "text": member.text,
                    "doc_id": member.doc_id,
                    "context": member.context,
                }
            )
            artifacts.append(
                {
                    "id": artifact_id,
                    "title": f"{title} — {member.text}",
                    "artifact_type": _artifact_type(member.doc_id),
                    "uri": (
                        "entity://"
                        f"{quote(member.doc_id, safe='')}/"
                        f"{quote(member.mention_id, safe='')}"
                    ),
                    "sha256_hash": artifact_hash,
                    "generated_at": timestamp,
                    "tool_provenance": "entity-resolution · gsn-adapter",
                    "preview": {
                        "kind": "markdown",
                        "sections": [
                            {
                                "heading": member.text,
                                "body": [member.context] if member.context else [],
                            }
                        ],
                        "highlightSection": member.text,
                    },
                }
            )
            evidence_links.append(
                {
                    "id": evidence_id,
                    "version_id": version_id,
                    "solution_node_id": node_id,
                    "artifact_id": artifact_id,
                    "locator": {
                        "excerpt_quote": member.context or member.text,
                    },
                }
            )

    version = {
        "id": version_id,
        "label": version_label,
        "case_id": resolved_case_id,
        "version_label": version_label,
        "lifecycle_state": "DRAFT_REVIEW",
        "created_at": timestamp,
        "kind": "gsn",
        "nodes": nodes,
        "edges": edges,
        "acps": [],
        "artifacts": artifacts,
        "evidenceLinks": evidence_links,
        "reviewStates": [],
        "threads": [],
        "auditLog": [],
    }
    return {
        "users": {
            user_id: {
                "id": user_id,
                "display_name": user_display_name,
                "role": user_role,
                "role_label": user_role_label,
                "initials": user_initials,
            }
        },
        "safetyCase": {
            "id": resolved_case_id,
            "title": resolved_title,
            "domain": domain,
            "created_at": timestamp,
            "kind": "gsn",
            "source": source_documents[0] if source_documents else "",
            "variant": "entity-resolution",
        },
        "versions": {version_label: version},
    }
