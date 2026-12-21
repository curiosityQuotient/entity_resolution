from __future__ import annotations

import io
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

import entity_resolution.cli as cli
from entity_resolution import Mention, OpenRouterConfigError
from entity_resolution.fileio import (
    InputError,
    load_mentions,
    parse_mentions,
)
from entity_resolution.samples import SAMPLE_MENTIONS


def _sample_rows() -> list[dict[str, Any]]:
    return [asdict(mention) for mention in SAMPLE_MENTIONS]


def test_parse_mentions_accepts_supported_shapes() -> None:
    rows = _sample_rows()
    expected = list(SAMPLE_MENTIONS)

    assert parse_mentions(json.dumps(rows)) == expected
    assert parse_mentions(json.dumps({"mentions": rows})) == expected
    assert parse_mentions(json.dumps(rows[0])) == [expected[0]]

    jsonl = "\n".join(json.dumps(row) for row in rows) + "\n\n"
    assert parse_mentions(jsonl) == expected
    assert parse_mentions("  \n") == []


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (json.dumps(asdict(SAMPLE_MENTIONS[0])) + "\nnot json\n", "Invalid JSON on line 2"),
        ('[{"mention_id": "m1"}]', "missing required field"),
        ("[1]", "must be a JSON object"),
        ('"hello"', "Input must be"),
        (
            json.dumps([{"mention_id": "m1", "text": "", "entity_type": "P",
                         "doc_id": "d", "context": "c"}]),
            "text must be a non-empty string",
        ),
        (
            json.dumps([{**asdict(SAMPLE_MENTIONS[0])},
                        {**asdict(SAMPLE_MENTIONS[0])}]),
            "Duplicate mention_id",
        ),
    ],
)
def test_parse_mentions_reports_clear_errors(text: str, match: str) -> None:
    with pytest.raises(InputError, match=match):
        parse_mentions(text)


def test_example_file_matches_builtin_sample() -> None:
    example = Path(__file__).resolve().parents[1] / "examples" / "sample_mentions.json"
    assert load_mentions(example) == SAMPLE_MENTIONS


def test_parse_entity_extraction_export() -> None:
    export = {
        "source": "input/report.pdf",
        "entities": [
            {
                "entity_type": "chemical_hazard",
                "mentions": [
                    {"id": "m1", "text": "oil", "passage": "Oil leaked."},
                    {"id": "m2", "text": "mineral oil", "passage": "Mineral oil was stored."},
                ],
            },
            {
                "entity_type": "location",
                "mentions": [
                    {"id": "m3", "text": "lake", "passage": "Near a lake."},
                ],
            },
        ],
    }

    assert parse_mentions(json.dumps(export)) == [
        Mention(
            "m1",
            "oil",
            "chemical_hazard",
            "input/report.pdf",
            "Oil leaked.",
            source_entity_id="entity_0",
        ),
        Mention(
            "m2",
            "mineral oil",
            "chemical_hazard",
            "input/report.pdf",
            "Mineral oil was stored.",
            source_entity_id="entity_0",
        ),
        Mention(
            "m3",
            "lake",
            "location",
            "input/report.pdf",
            "Near a lake.",
            source_entity_id="entity_1",
        ),
    ]


def test_parse_entity_export_keeps_metadata_and_drops_prefix_fragments() -> None:
    export = {
        "source": "input/report.pdf",
        "entities": [
            {
                "id": "ent-contractor",
                "canonical_name": "Oil Spill Response Contractor",
                "aliases": ["spill response provider"],
                "entity_type": "administrative_control",
                "mentions": [
                    {
                        "id": "m-long",
                        "text": "Oil Spill Response Contractor",
                        "passage": "Oil Spill Response Contractor: [To be completed]",
                    }
                ],
            },
            {
                "id": "ent-spill",
                "canonical_name": "Oil Spill",
                "aliases": [],
                "entity_type": "condition",
                "mentions": [
                    {
                        "id": "m-fragment",
                        "text": "Oil Spill",
                        "passage": "Oil Spill Response Contractor: [To be completed]",
                    }
                ],
            },
        ],
    }

    mentions = parse_mentions(json.dumps(export))

    assert len(mentions) == 1
    assert mentions[0] == Mention(
        "m-long",
        "Oil Spill Response Contractor",
        "administrative_control",
        "input/report.pdf",
        "Oil Spill Response Contractor: [To be completed]",
        source_entity_id="ent-contractor",
        canonical_name="Oil Spill Response Contractor",
        aliases=("spill response provider",),
    )


@pytest.mark.parametrize(
    ("export", "match"),
    [
        ({"source": "s", "entities": {}}, "'entities' must be a JSON array"),
        ({"entities": []}, "top-level field: source"),
        ({"source": "s", "entities": [1]}, "Entity at index 0 must be a JSON object"),
        (
            {"source": "s", "entities": [{"mentions": []}]},
            "Entity at index 0 is missing required field: entity_type",
        ),
        (
            {"source": "s", "entities": [{"entity_type": "T"}]},
            "Entity at index 0 is missing required field: mentions",
        ),
        (
            {"source": "s", "entities": [{"entity_type": "T", "mentions": [1]}]},
            "Entity at index 0, mention at index 0 must be a JSON object",
        ),
        (
            {
                "source": "s",
                "entities": [{"entity_type": "T", "mentions": [{"id": "m1"}]}],
            },
            "missing required field\\(s\\): text, passage",
        ),
        (
            {
                "source": "s",
                "entities": [
                    {
                        "entity_type": "T",
                        "mentions": [{"id": "m1", "text": " ", "passage": "p"}],
                    }
                ],
            },
            "text must be a non-empty string",
        ),
        (
            {
                "source": "s",
                "entities": [
                    {"entity_type": "T", "mentions": [{"id": "m1", "text": "a", "passage": "p"}]},
                    {"entity_type": "T", "mentions": [{"id": "m1", "text": "b", "passage": "q"}]},
                ],
            },
            "Duplicate mention_id",
        ),
    ],
)
def test_parse_entity_export_reports_clear_errors(
    export: dict[str, Any], match: str
) -> None:
    with pytest.raises(InputError, match=match):
        parse_mentions(json.dumps(export))


def test_environmental_safety_example_flattens_to_mentions() -> None:
    example = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "Environmental_Safety_Assessment_Oil_Storage.entities.json"
    )
    mentions = load_mentions(example)

    assert len(mentions) == 125
    assert len({mention.mention_id for mention in mentions}) == 125
    assert mentions[0] == Mention(
        mention_id="95167d3f-e339-4f26-ab3e-062e7bc1cb73",
        text="mineral oil",
        entity_type="chemical_hazard",
        doc_id="input/Environmental_Safety_Assessment_Oil_Storage.pdf",
        context=(
            "The enclosure houses ten standard 205-litre barrels containing mineral "
            "oil, positioned in an arrangement that permits inspection and access for "
            "handling operations."
        ),
        source_entity_id="c35b69ab-338d-449b-b8b8-128de6a7d271",
        canonical_name="mineral oil",
        aliases=("petroleum-derived product", "oil"),
    )
    assert "Oil Spill" not in {mention.text for mention in mentions}
    assert {mention.entity_type for mention in mentions} == {
        "administrative_control",
        "biological_hazard",
        "chemical_hazard",
        "condition",
        "ecological_receptor",
        "engineered_control",
        "environmental_media",
        "human_receptor",
        "infrastructure",
        "location",
        "physical_hazard",
        "process_hazard",
        "regulatory_reference",
        "timeframe",
        "transport_mechanism",
    }


def test_cli_sample_text_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: dict[str, Any] = {}

    def fake_resolve(mentions: list[Mention], **kwargs: Any):
        calls["mentions"] = mentions
        calls.update(kwargs)
        return {
            "m1": list(mentions[:2]),
            "m3": list(mentions[2:4]),
            "m5": [mentions[4]],
        }

    monkeypatch.setattr(cli, "resolve_mentions", fake_resolve)
    exit_code = cli.main([])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert captured.out == (
        "Cluster 1: ['m1:Dr. A. Patel', 'm2:Ananya Patel']\n"
        "Cluster 2: ['m3:North Basin', 'm4:north basin']\n"
        "Cluster 3: ['m5:Apex Works']\n"
    )
    assert [mention.mention_id for mention in calls["mentions"]] == [
        "m1",
        "m2",
        "m3",
        "m4",
        "m5",
    ]
    assert calls["top_k"] == 4
    assert calls["min_similarity"] == 0.0
    assert calls["embed_model"] is None
    assert calls["chat_model"] is None
    assert calls["max_workers"] == 4
    assert calls["batch_size"] == 64
    assert calls["temperature"] == 0.0
    assert calls["greediness"] == "balanced"


def test_cli_json_output_file_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "mentions.json"
    output_path = tmp_path / "clusters.json"
    input_path.write_text(json.dumps(_sample_rows()), encoding="utf-8")
    captured_calls: dict[str, Any] = {}

    def fake_resolve(mentions: list[Mention], **kwargs: Any):
        captured_calls.update(kwargs)
        return {
            "m1": list(mentions[:2]),
            "m3": list(mentions[2:]),
        }

    monkeypatch.setattr(cli, "resolve_mentions", fake_resolve)
    exit_code = cli.main(
        [
            str(input_path),
            "--top-k",
            "3",
            "--min-similarity",
            "0.2",
            "--embed-model",
            "test/embed",
            "--chat-model",
            "test/chat",
            "--max-workers",
            "2",
            "--batch-size",
            "5",
            "--no-temperature",
            "--greediness",
            "aggressive",
            "--format",
            "json",
            "--output",
            str(output_path),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == ""
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert [cluster["cluster_id"] for cluster in payload["clusters"]] == [
        "cluster_1",
        "cluster_2",
    ]
    assert [
        [mention["mention_id"] for mention in cluster["mentions"]]
        for cluster in payload["clusters"]
    ] == [["m1", "m2"], ["m3", "m4", "m5"]]
    assert captured_calls["top_k"] == 3
    assert captured_calls["min_similarity"] == 0.2
    assert captured_calls["embed_model"] == "test/embed"
    assert captured_calls["chat_model"] == "test/chat"
    assert captured_calls["max_workers"] == 2
    assert captured_calls["batch_size"] == 5
    assert captured_calls["temperature"] is None
    assert captured_calls["greediness"] == "aggressive"


def test_cli_reads_mentions_from_stdin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str] = []

    def fake_resolve(mentions: list[Mention], **kwargs: Any):
        seen.extend(mention.mention_id for mention in mentions)
        return {"all": list(mentions)}

    monkeypatch.setattr(cli, "resolve_mentions", fake_resolve)
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(json.dumps(_sample_rows())))

    assert cli.main(["-", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert seen == ["m1", "m2", "m3", "m4", "m5"]
    assert len(payload["clusters"]) == 1
    assert len(payload["clusters"][0]["mentions"]) == 5


def test_cli_returns_nonzero_on_config_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail_resolve(mentions: list[Mention], **kwargs: Any):
        raise OpenRouterConfigError("OPENROUTER_API_KEY is not set.")

    monkeypatch.setattr(cli, "resolve_mentions", fail_resolve)
    exit_code = cli.main([])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "error: OPENROUTER_API_KEY is not set." in captured.err


def test_cli_returns_nonzero_on_bad_input_file(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text('[{"mention_id": "m1"}]', encoding="utf-8")

    assert cli.main([str(bad_file)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error: Mention at index 0: Mention is missing required field(s)" in captured.err


def test_cli_rejects_out_of_range_temperature() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--temperature", "3"])
    assert exc_info.value.code == 2
