from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .client import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_GREEDINESS,
    Adjudication,
    OpenRouterClient,
    normalize_greediness,
)
from .models import Mention


class UnionFind:
    """Disjoint-set structure for transitive clustering."""

    def __init__(self, ids: Iterable[str]) -> None:
        id_list = list(ids)
        seen: set[str] = set()
        for item in id_list:
            if item in seen:
                raise ValueError(f"Duplicate id: {item!r}")
            seen.add(item)
        self.parent = {item: item for item in id_list}
        self._size = {item: 1 for item in id_list}

    def find(self, x: str) -> str:
        if x not in self.parent:
            raise KeyError(f"Unknown id: {x!r}")
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            parent = self.parent[x]
            self.parent[x] = root
            x = parent
        return root

    def union(self, a: str, b: str) -> bool:
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return False
        if self._size[root_a] < self._size[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        self._size[root_a] += self._size[root_b]
        return True


def _resolve_model(explicit: str | None, env_var: str, default: str) -> str:
    if explicit is not None:
        if not explicit.strip():
            raise ValueError("model name must be a non-empty string")
        return explicit
    env_value = os.environ.get(env_var, "").strip()
    return env_value or default


def _validate_top_k(top_k: int) -> None:
    if top_k < 0:
        raise ValueError("top_k must be non-negative")


def _validate_unique_ids(mentions: Sequence[Mention]) -> None:
    seen: set[str] = set()
    for mention in mentions:
        if mention.mention_id in seen:
            raise ValueError(f"Duplicate mention_id: {mention.mention_id!r}")
        seen.add(mention.mention_id)


def _mention_text(mention: Mention) -> str:
    parts = [f"[{mention.entity_type}] {mention.text}"]
    if mention.canonical_name and mention.canonical_name != mention.text:
        parts.append(f"Entity: {mention.canonical_name}")
    if mention.aliases:
        parts.append("Aliases: " + ", ".join(mention.aliases))
    parts.append(f"Context: {mention.context}")
    return " | ".join(parts)


def _apply_source_entity_links(
    union_find: UnionFind, mentions: Sequence[Mention]
) -> None:
    """Union mentions that came from the same extracted source entity."""

    first_by_source: dict[tuple[str, str], str] = {}
    for mention in mentions:
        source_entity_id = mention.source_entity_id
        if not source_entity_id:
            continue
        key = (mention.doc_id, source_entity_id)
        first = first_by_source.get(key)
        if first is None:
            first_by_source[key] = mention.mention_id
        else:
            union_find.union(first, mention.mention_id)


def _filter_connected_candidates(
    union_find: UnionFind,
    mentions: Sequence[Mention],
    candidates: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    filtered: list[tuple[int, int]] = []
    for pair in candidates:
        i, j = pair
        if union_find.find(mentions[i].mention_id) == union_find.find(
            mentions[j].mention_id
        ):
            continue
        filtered.append(pair)
    return filtered


def _type_key(entity_type: str) -> str:
    return entity_type.strip().casefold()


def _retrieve_candidates_from_embeddings(
    mentions: Sequence[Mention],
    embeddings: np.ndarray,
    *,
    top_k: int,
    min_similarity: float,
) -> list[tuple[int, int]]:
    if embeddings.ndim != 2 or embeddings.shape[0] != len(mentions):
        raise ValueError(
            "embeddings must be a 2D array with one row per mention "
            f"(expected {len(mentions)} rows, got shape {embeddings.shape})"
        )
    if not mentions or top_k == 0:
        return []

    similarity = embeddings @ embeddings.T
    similarity = (similarity + similarity.T) * 0.5
    type_keys = [_type_key(mention.entity_type) for mention in mentions]

    pairs: set[tuple[int, int]] = set()
    for i in range(len(mentions)):
        eligible = [
            j
            for j in range(len(mentions))
            if j != i
            and type_keys[j] == type_keys[i]
            and float(similarity[i, j]) >= min_similarity
        ]
        # Deterministic ordering: highest similarity first, then lower index.
        eligible.sort(key=lambda j: (-float(similarity[i, j]), j))
        for j in eligible[:top_k]:
            pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def retrieve_candidates(
    mentions: Sequence[Mention],
    embed_model: str | None = None,
    top_k: int = 4,
    *,
    min_similarity: float = 0.0,
    batch_size: int = 64,
    client: OpenRouterClient | None = None,
) -> list[tuple[int, int]]:
    """Retrieve unique same-type candidate pairs using embedding similarity.

    Each mention selects its ``top_k`` most similar same-type mentions. Pairs
    are deduplicated, oriented as ``(lower_index, higher_index)``, and sorted.
    """

    _validate_top_k(top_k)
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    mention_list = list(mentions)
    _validate_unique_ids(mention_list)
    if not mention_list or top_k == 0:
        return []

    if client is None:
        client = OpenRouterClient()
    resolved_embed_model = _resolve_model(
        embed_model, "OPENROUTER_EMBED_MODEL", DEFAULT_EMBED_MODEL
    )
    embeddings = client.embed(
        [_mention_text(mention) for mention in mention_list],
        model=resolved_embed_model,
        batch_size=batch_size,
    )
    return _retrieve_candidates_from_embeddings(
        mention_list,
        embeddings,
        top_k=top_k,
        min_similarity=min_similarity,
    )


def adjudicate_pair(
    mention_a: Mention,
    mention_b: Mention,
    chat_model: str | None = None,
    *,
    temperature: float | None = 0.0,
    greediness: str = DEFAULT_GREEDINESS,
    client: OpenRouterClient | None = None,
) -> Adjudication:
    """Adjudicate one mention pair and return the verdict plus its reason."""

    if client is None:
        client = OpenRouterClient()
    resolved_chat_model = _resolve_model(
        chat_model, "OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL
    )
    resolved_greediness = normalize_greediness(greediness)
    return client.adjudicate(
        mention_a,
        mention_b,
        model=resolved_chat_model,
        temperature=temperature,
        greediness=resolved_greediness,
    )


def llm_adjudicate(
    mention_a: Mention,
    mention_b: Mention,
    chat_model: str | None = None,
    *,
    temperature: float | None = 0.0,
    greediness: str = DEFAULT_GREEDINESS,
    client: OpenRouterClient | None = None,
) -> bool:
    """Return True when the chat model judges both mentions to be the same entity."""

    return adjudicate_pair(
        mention_a,
        mention_b,
        chat_model,
        temperature=temperature,
        greediness=greediness,
        client=client,
    ).same_entity


def _adjudicate_candidates(
    mentions: Sequence[Mention],
    candidates: Sequence[tuple[int, int]],
    *,
    client: OpenRouterClient,
    chat_model: str,
    temperature: float | None,
    greediness: str,
    max_workers: int,
) -> list[Adjudication]:
    def adjudicate(pair: tuple[int, int]) -> Adjudication:
        i, j = pair
        return client.adjudicate(
            mentions[i],
            mentions[j],
            model=chat_model,
            temperature=temperature,
            greediness=greediness,
        )

    if max_workers == 1 or len(candidates) <= 1:
        return [adjudicate(pair) for pair in candidates]

    workers = min(max_workers, len(candidates))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(adjudicate, pair) for pair in candidates]
        try:
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def resolve_mentions(
    mentions: Sequence[Mention],
    top_k: int = 4,
    *,
    embed_model: str | None = None,
    chat_model: str | None = None,
    min_similarity: float = 0.0,
    batch_size: int = 64,
    max_workers: int = 4,
    temperature: float | None = 0.0,
    greediness: str = DEFAULT_GREEDINESS,
    client: OpenRouterClient | None = None,
) -> dict[str, list[Mention]]:
    """Cluster mentions that refer to the same real-world entity.

    Pipeline:
    1. Embed mentions in batches through OpenRouter.
    2. Retrieve up to ``top_k`` same-type candidates per mention.
    3. Ask the chat model to adjudicate each unique candidate pair using the
       requested ``greediness`` policy (``strict``, ``balanced``, or
       ``aggressive``).
    4. Merge accepted pairs with union-find.
    """

    _validate_top_k(top_k)
    resolved_greediness = normalize_greediness(greediness)
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    mention_list = list(mentions)
    _validate_unique_ids(mention_list)
    if not mention_list:
        return {}

    union_find = UnionFind(mention.mention_id for mention in mention_list)
    _apply_source_entity_links(union_find, mention_list)

    if top_k == 0:
        return _collect_clusters(union_find, mention_list)

    resolved_embed_model = _resolve_model(
        embed_model, "OPENROUTER_EMBED_MODEL", DEFAULT_EMBED_MODEL
    )
    resolved_chat_model = _resolve_model(
        chat_model, "OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL
    )
    if client is None:
        client = OpenRouterClient()

    embeddings = client.embed(
        [_mention_text(mention) for mention in mention_list],
        model=resolved_embed_model,
        batch_size=batch_size,
    )
    candidates = _retrieve_candidates_from_embeddings(
        mention_list,
        embeddings,
        top_k=top_k,
        min_similarity=min_similarity,
    )
    candidates = _filter_connected_candidates(
        union_find, mention_list, candidates
    )

    if candidates:
        verdicts = _adjudicate_candidates(
            mention_list,
            candidates,
            client=client,
            chat_model=resolved_chat_model,
            temperature=temperature,
            greediness=resolved_greediness,
            max_workers=max_workers,
        )
        for (i, j), verdict in zip(candidates, verdicts):
            if verdict.same_entity:
                union_find.union(
                    mention_list[i].mention_id, mention_list[j].mention_id
                )

    return _collect_clusters(union_find, mention_list)


def _collect_clusters(
    union_find: UnionFind, mentions: Sequence[Mention]
) -> dict[str, list[Mention]]:
    clusters: dict[str, list[Mention]] = {}
    for mention in mentions:
        root = union_find.find(mention.mention_id)
        clusters.setdefault(root, []).append(mention)
    return clusters
