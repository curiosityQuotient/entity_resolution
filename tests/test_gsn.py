from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

import entity_resolution.cli as cli
from entity_resolution import Mention, clusters_to_gsn_dataset
from entity_resolution.fileio import clusters_to_payload

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "gsn-dataset.schema.json"
FIXED_TIME = "2026-12-18T12:00:00Z"


def _validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _assert_valid(dataset: dict[str, Any]) -> None:
    errors = sorted(_validator().iter_errors(dataset), key=lambda e: list(e.path))
    assert errors == [], "\n".join(error.message for error in errors)


def _clusters() -> dict[str, list[Mention]]:
    return {
        "hazard-root": [
            Mention(
                "m1",
                "mineral oil",
                "chemical_hazard",
                "input/Test_Report.pdf",
                "The barrels contain mineral oil.",
            ),
            Mention(
                "m2",
                "Mineral Oil",
                "chemical_hazard",
                "input/Test_Report.pdf",
                "Long-Term Storage of Mineral Oil in Barrels",
            ),
        ],
        "control-root": [
            Mention(
                "m3",
                "secondary containment",
                "engineered_control",
                "input/Test_Report.pdf",
                "Secondary containment is required around the barrels.",
            )
        ],
    }


def test_clusters_to_gsn_dataset_is_schema_valid_and_maps_nodes() -> None:
    dataset = clusters_to_gsn_dataset(
        _clusters(),
        created_at=FIXED_TIME,
        case_title="Oil Storage Review",
        case_id="sc-oil-storage",
    )

    _assert_valid(dataset)
    assert dataset["safetyCase"] == {
        "id": "sc-oil-storage",
        "title": "Oil Storage Review",
        "domain": "Entity resolution",
        "created_at": FIXED_TIME,
        "kind": "gsn",
        "source": "input/Test_Report.pdf",
        "variant": "entity-resolution",
    }
    user = dataset["users"]["u-entity-resolution"]
    assert user["role"] == "REVIEWER"
    assert user["initials"] == "ER"

    version = dataset["versions"]["v1.0"]
    nodes = {node["id"]: node for node in version["nodes"]}
    assert list(nodes) == ["G1", "E001", "E002"]
    assert nodes["G1"]["type"] == "GOAL"
    assert nodes["G1"]["parent_tree_id"] is None
    assert nodes["E001"]["type"] == "CONTEXT"
    assert nodes["E001"]["title"] == "mineral oil"
    assert nodes["E001"]["parent_tree_id"] == "G1"
    assert nodes["E001"]["metadata"]["entity_type"] == "chemical_hazard"
    assert nodes["E001"]["metadata"]["category"] == "hazard"
    assert nodes["E001"]["metadata"]["mention_ids"] == ["m1", "m2"]
    assert nodes["E002"]["type"] == "SOLUTION"
    assert nodes["E002"]["title"] == "secondary containment"
    assert nodes["E002"]["metadata"]["category"] == "control"

    edges = {edge["id"]: edge for edge in version["edges"]}
    assert edges["edge-g1-e001"]["type"] == "IN_CONTEXT_OF"
    assert edges["edge-g1-e002"]["type"] == "SUPPORTED_BY"
    assert all(edge["source_node_id"] == "G1" for edge in edges.values())

    artifacts = version["artifacts"]
    links = version["evidenceLinks"]
    assert len(artifacts) == 3
    assert len(links) == 3
    assert [artifact["artifact_type"] for artifact in artifacts] == ["PDF_REPORT"] * 3
    assert all(len(artifact["sha256_hash"]) == 64 for artifact in artifacts)
    assert all(
        artifact["preview"]["kind"] == "markdown"
        for artifact in artifacts
    )
    assert {link["solution_node_id"] for link in links} == {"E001", "E002"}
    assert {link["artifact_id"] for link in links} == {
        artifact["id"] for artifact in artifacts
    }
    assert links[0]["locator"] == {"excerpt_quote": "The barrels contain mineral oil."}


def test_clusters_to_gsn_dataset_accepts_cli_payload_shape() -> None:
    from_mapping = clusters_to_gsn_dataset(
        _clusters(), created_at=FIXED_TIME, case_title="Test Report"
    )
    from_payload = clusters_to_gsn_dataset(
        clusters_to_payload(_clusters()),
        created_at=FIXED_TIME,
        case_title="Test Report",
    )

    _assert_valid(from_payload)
    assert from_payload == from_mapping


def test_clusters_to_gsn_dataset_derives_case_metadata() -> None:
    dataset = clusters_to_gsn_dataset(
        _clusters(),
        created_at=FIXED_TIME,
    )

    _assert_valid(dataset)
    assert dataset["safetyCase"]["title"] == "Test Report"
    assert dataset["safetyCase"]["id"] == "sc-test-report"


def test_empty_clusters_produce_a_schema_valid_root_goal() -> None:
    dataset = clusters_to_gsn_dataset({}, created_at=FIXED_TIME)

    _assert_valid(dataset)
    version = dataset["versions"]["v1.0"]
    assert [node["id"] for node in version["nodes"]] == ["G1"]
    assert version["edges"] == []
    assert version["artifacts"] == []
    assert version["evidenceLinks"] == []


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"user_role": "OWNER"}, "user_role must be one of"),
        ({"user_initials": "TOOLONG"}, "user_initials"),
        ({"created_at": "not-a-date"}, "created_at"),
        ({"version_label": " "}, "version_label"),
        ({"version_id": ""}, "version_id"),
    ],
)
def test_clusters_to_gsn_dataset_rejects_invalid_options(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        clusters_to_gsn_dataset(_clusters(), **kwargs)


def test_clusters_to_gsn_dataset_rejects_duplicate_mentions_across_clusters() -> None:
    duplicate = Mention("m1", "other", "condition", "doc.pdf", "ctx")
    with pytest.raises(ValueError, match="Duplicate mention_id"):
        clusters_to_gsn_dataset(
            {"hazards": _clusters()["hazard-root"], "duplicates": [duplicate]},
            created_at=FIXED_TIME,
        )


def test_cli_writes_valid_gsn_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clusters = _clusters()

    def fake_resolve(mentions: list[Mention], **kwargs: Any):
        return clusters

    monkeypatch.setattr(cli, "resolve_mentions", fake_resolve)
    normal_path = tmp_path / "clusters.json"
    gsn_path = tmp_path / "dataset.json"

    exit_code = cli.main(
        [
            "--format",
            "json",
            "--output",
            str(normal_path),
            "--gsn-output",
            str(gsn_path),
            "--gsn-case-id",
            "sc-cli",
            "--gsn-case-title",
            "CLI Case",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert json.loads(normal_path.read_text(encoding="utf-8"))["clusters"]
    dataset = json.loads(gsn_path.read_text(encoding="utf-8"))
    _assert_valid(dataset)
    assert dataset["safetyCase"]["id"] == "sc-cli"
    assert dataset["safetyCase"]["title"] == "CLI Case"
