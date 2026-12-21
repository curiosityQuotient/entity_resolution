from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from entity_resolution import (
    Adjudication,
    Mention,
    UnionFind,
    adjudicate_pair,
    llm_adjudicate,
    resolve_mentions,
    retrieve_candidates,
)
from entity_resolution.samples import SAMPLE_MENTIONS


class FakeClient:
    def __init__(
        self,
        embeddings: Any,
        verdicts: dict[tuple[str, str], Any] | None = None,
    ) -> None:
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.verdicts = dict(verdicts or {})
        self.embed_calls: list[dict[str, Any]] = []
        self.adjudicate_calls: list[tuple[str, str, str, float | None]] = []
        self.greediness_calls: list[str] = []

    def embed(self, texts, model, *, batch_size=64):
        self.embed_calls.append(
            {"texts": list(texts), "model": model, "batch_size": batch_size}
        )
        return self.embeddings

    def adjudicate(
        self,
        mention_a,
        mention_b,
        model,
        *,
        temperature=0.0,
        greediness="balanced",
    ):
        self.adjudicate_calls.append(
            (mention_a.mention_id, mention_b.mention_id, model, temperature)
        )
        self.greediness_calls.append(greediness)
        key = (mention_a.mention_id, mention_b.mention_id)
        reverse = (mention_b.mention_id, mention_a.mention_id)
        value = self.verdicts.get(key, self.verdicts.get(reverse, False))
        if isinstance(value, Adjudication):
            return value
        if isinstance(value, str):
            return Adjudication(True, value)
        return Adjudication(bool(value), "test verdict")


# Rows are already unit-length so the dot product equals cosine similarity.
SAMPLE_EMBEDDINGS = [
    [1.0, 0.0],  # m1 PERSON
    [0.8, 0.6],  # m2 PERSON
    [1.0, 0.0],  # m3 LOCATION
    [0.8, 0.6],  # m4 LOCATION
    [0.0, 1.0],  # m5 ORG
]


def test_resolve_mentions_clusters_same_type_pairs() -> None:
    fake = FakeClient(
        SAMPLE_EMBEDDINGS,
        verdicts={
            ("m1", "m2"): Adjudication(True, "Dr. A. Patel is Ananya Patel."),
            ("m3", "m4"): True,
        },
    )

    groups = resolve_mentions(
        SAMPLE_MENTIONS,
        top_k=2,
        embed_model="test/embed",
        chat_model="test/chat",
        batch_size=3,
        max_workers=1,
        temperature=0.25,
        client=fake,
    )

    assert [[m.mention_id for m in members] for members in groups.values()] == [
        ["m1", "m2"],
        ["m3", "m4"],
        ["m5"],
    ]
    assert len(fake.embed_calls) == 1
    assert fake.embed_calls[0]["model"] == "test/embed"
    assert fake.embed_calls[0]["batch_size"] == 3
    assert fake.embed_calls[0]["texts"][0] == (
        "[PERSON] Dr. A. Patel | Context: "
        "Dr. A. Patel led the site safety review in March."
    )
    assert fake.adjudicate_calls == [
        ("m1", "m2", "test/chat", 0.25),
        ("m3", "m4", "test/chat", 0.25),
    ]


def test_resolve_mentions_applies_transitive_union() -> None:
    mentions = [
        Mention("a", "A", "PERSON", "d1", "ctx"),
        Mention("b", "B", "PERSON", "d2", "ctx"),
        Mention("c", "C", "PERSON", "d3", "ctx"),
    ]
    # Orthogonal embeddings have similarity 0.0, which passes the >= 0 default.
    fake = FakeClient(
        np.eye(3, dtype=np.float32),
        verdicts={
            ("a", "b"): True,
            ("a", "c"): False,
            ("b", "c"): True,
        },
    )

    groups = resolve_mentions(mentions, top_k=2, max_workers=2, client=fake)

    assert len(groups) == 1
    assert [m.mention_id for m in next(iter(groups.values()))] == ["a", "b", "c"]
    called_pairs = {
        (first, second, model, temperature)
        for first, second, model, temperature in fake.adjudicate_calls
    }
    assert {pair[:2] for pair in called_pairs} == {
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
    }


def test_retrieve_candidates_is_typed_thresholded_and_deterministic() -> None:
    mentions = [
        Mention("m0", "x", "PERSON", "d", "c"),
        Mention("m1", "x", "person", "d", "c"),
        Mention("m2", "x", "PERSON", "d", "c"),
        Mention("m3", "x", "ORGANIZATION", "d", "c"),
    ]
    fake = FakeClient(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.8, 0.6],
            [-1.0, 0.0],
        ]
    )

    pairs = retrieve_candidates(
        mentions,
        "test/embed",
        top_k=1,
        min_similarity=0.5,
        batch_size=2,
        client=fake,
    )
    assert pairs == [(0, 1), (0, 2)]
    assert fake.embed_calls[0]["model"] == "test/embed"
    assert fake.embed_calls[0]["batch_size"] == 2

    stricter = retrieve_candidates(
        mentions,
        "test/embed",
        top_k=1,
        min_similarity=0.9,
        client=fake,
    )
    assert stricter == [(0, 1)]

    # top_k=0 short-circuits before embedding.
    assert retrieve_candidates(mentions, top_k=0, client=fake) == []
    assert len(fake.embed_calls) == 2


def test_empty_inputs_do_not_require_an_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert resolve_mentions([], client=None) == {}
    assert retrieve_candidates([], client=None) == []
    assert resolve_mentions(SAMPLE_MENTIONS, top_k=0, client=None) == {
        mention.mention_id: [mention] for mention in SAMPLE_MENTIONS
    }


def test_duplicate_mention_ids_and_bad_arguments_are_rejected() -> None:
    fake = FakeClient(SAMPLE_EMBEDDINGS)
    duplicate = Mention("m1", "Another", "PERSON", "doc_9", "ctx")

    with pytest.raises(ValueError, match="Duplicate mention_id"):
        resolve_mentions([SAMPLE_MENTIONS[0], duplicate], client=fake)
    with pytest.raises(ValueError, match="Duplicate mention_id"):
        retrieve_candidates([SAMPLE_MENTIONS[0], duplicate], client=fake)
    with pytest.raises(ValueError, match="top_k"):
        resolve_mentions(SAMPLE_MENTIONS, top_k=-1, client=fake)
    with pytest.raises(ValueError, match="max_workers"):
        resolve_mentions(SAMPLE_MENTIONS, max_workers=0, client=fake)
    with pytest.raises(ValueError, match="batch_size"):
        resolve_mentions(SAMPLE_MENTIONS, batch_size=0, client=fake)


def test_llm_adjudicate_and_adjudicate_pair_delegate_to_client() -> None:
    m1, m2 = SAMPLE_MENTIONS[:2]
    fake = FakeClient(
        SAMPLE_EMBEDDINGS,
        verdicts={("m1", "m2"): Adjudication(True, "Same doctor.")},
    )

    assert llm_adjudicate(m1, m2, "test/chat", temperature=None, client=fake) is True
    verdict = adjudicate_pair(m1, m2, "test/chat", client=fake)
    assert verdict == Adjudication(True, "Same doctor.")
    assert fake.adjudicate_calls == [
        ("m1", "m2", "test/chat", None),
        ("m1", "m2", "test/chat", 0.0),
    ]


def test_union_find_path_compression_and_validation() -> None:
    uf = UnionFind(["a", "b", "c"])
    assert uf.union("a", "b") is True
    assert uf.union("b", "a") is False
    assert uf.union("b", "c") is True
    assert uf.find("c") == uf.find("a")
    assert uf.parent["c"] == uf.find("a")

    with pytest.raises(ValueError, match="Duplicate id"):
        UnionFind(["a", "a"])
    with pytest.raises(KeyError, match="Unknown id"):
        uf.find("missing")


def test_mention_requires_non_empty_core_fields() -> None:
    with pytest.raises(ValueError, match="mention_id"):
        Mention("", "text", "PERSON", "doc", "ctx")
    with pytest.raises(ValueError, match="doc_id"):
        Mention("m1", "text", "PERSON", " ", "ctx")
    with pytest.raises(ValueError, match="context"):
        Mention("m1", "text", "PERSON", "doc", None)  # type: ignore[arg-type]


def test_source_entities_are_must_link_and_metadata_joins_embedding_text() -> None:
    mentions = [
        Mention(
            "a1",
            "written spill response procedure",
            "administrative_control",
            "doc",
            "A written spill response procedure should be developed.",
            source_entity_id="ent-1",
            canonical_name="written spill response procedure",
            aliases=("spill response procedure", "written operational procedures"),
        ),
        Mention(
            "a2",
            "written procedures",
            "administrative_control",
            "doc",
            "Written procedures should be established for handling operations.",
            source_entity_id="ent-1",
            canonical_name="written spill response procedure",
            aliases=("spill response procedure", "written operational procedures"),
        ),
        Mention(
            "b1",
            "written spill response procedure",
            "administrative_control",
            "doc",
            "Fifth, a written spill response procedure must be in place.",
            source_entity_id="ent-2",
            canonical_name="written spill response procedure",
        ),
    ]
    fake = FakeClient(
        np.ones((3, 2), dtype=np.float32),
        verdicts={("a1", "b1"): True},
    )

    groups = resolve_mentions(mentions, top_k=2, max_workers=1, client=fake)

    assert [[m.mention_id for m in members] for members in groups.values()] == [
        ["a1", "a2", "b1"]
    ]
    assert ("a1", "a2") not in {
        (first, second) for first, second, _, _ in fake.adjudicate_calls
    }
    assert "Entity: written spill response procedure" in fake.embed_calls[0]["texts"][1]
    assert "Aliases: spill response procedure, written operational procedures" in (
        fake.embed_calls[0]["texts"][1]
    )


def test_top_k_zero_still_honors_source_entity_must_link() -> None:
    mentions = [
        Mention("a1", "written procedures", "administrative_control", "doc", "c1",
                source_entity_id="ent-1"),
        Mention("a2", "written procedures", "administrative_control", "doc", "c2",
                source_entity_id="ent-1"),
        Mention("b1", "spill kit", "engineered_control", "doc", "c3",
                source_entity_id="ent-2"),
    ]

    groups = resolve_mentions(mentions, top_k=0, client=None)

    assert [[m.mention_id for m in members] for members in groups.values()] == [
        ["a1", "a2"],
        ["b1"],
    ]


def test_greediness_is_validated_and_forwarded_to_adjudication() -> None:
    fake = FakeClient(
        SAMPLE_EMBEDDINGS,
        verdicts={("m1", "m2"): True, ("m3", "m4"): False},
    )

    resolve_mentions(
        SAMPLE_MENTIONS,
        top_k=2,
        max_workers=1,
        greediness="aggressive",
        client=fake,
    )

    assert fake.greediness_calls
    assert set(fake.greediness_calls) == {"aggressive"}

    adjudicate_pair(
        SAMPLE_MENTIONS[0],
        SAMPLE_MENTIONS[1],
        greediness="strict",
        client=fake,
    )
    assert fake.greediness_calls[-1] == "strict"

    with pytest.raises(ValueError, match="greediness must be one of"):
        resolve_mentions(SAMPLE_MENTIONS, greediness="extreme", client=fake)
    with pytest.raises(ValueError, match="greediness must be one of"):
        adjudicate_pair(
            SAMPLE_MENTIONS[0],
            SAMPLE_MENTIONS[1],
            greediness="extreme",
            client=fake,
        )
