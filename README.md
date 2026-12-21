# Entity Resolution

LLM-assisted entity resolution using OpenRouter for both embeddings and pair adjudication.

The pipeline is:

1. **Embed** each mention (`[entity_type] text | Context: context`) in batches through OpenRouter's `/embeddings` endpoint. Entity-export mentions also include their recorded `canonical_name` and `aliases` when available.
2. **Retrieve** up to `top_k` same-type candidates per mention by cosine similarity, above an optional threshold.
3. **Adjudicate** each unique candidate pair with an OpenRouter chat model, using strict JSON-schema output:
   `{"same_entity": bool, "reason": str}`. Recorded aliases/canonical names are supplied as supporting evidence, not as instructions to merge. The `greediness` policy controls how broadly the adjudicator merges related names.
4. **Cluster** accepted pairs with union-find. Mentions from the same extracted source entity are treated as known co-referent and are linked before retrieval, so an extraction entity is never split into duplicate clusters.

Only the Python standard library and NumPy are required at runtime.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

export OPENROUTER_API_KEY="sk-or-v1-..."
```

Get a key at <https://openrouter.ai/keys>. Make sure the OpenRouter account has credits, or override the model defaults with free models. The package reads environment variables directly; it does not auto-load a `.env` file.

## CLI

Run the built-in sample with no arguments:

```bash
entity-resolution
# or: python -m entity_resolution
```

Expected output for the built-in sample, assuming the model accepts both same-entity pairs:

```text
Cluster 1: ['m1:Dr. A. Patel', 'm2:Ananya Patel']
Cluster 2: ['m3:North Basin', 'm4:north basin']
Cluster 3: ['m5:Apex Works']
```

More examples:

```bash
# Run a file
entity-resolution examples/sample_mentions.json

# Run the Environmental Safety entity-extraction export
entity-resolution \
  examples/Environmental_Safety_Assessment_Oil_Storage.entities.json \
  --format json --output output/environmental_safety_clusters.json

# Also export clusters as a GSN safety-case dataset
entity-resolution \
  examples/Environmental_Safety_Assessment_Oil_Storage.entities.json \
  --format json --output output/environmental_safety_clusters.json \
  --gsn-output output/environmental_safety_gsn_dataset.json

# Write JSON clusters to a file
entity-resolution examples/sample_mentions.json --format json --output clusters.json

# Tune candidate retrieval and concurrency
entity-resolution mentions.jsonl --top-k 4 --min-similarity 0.35 --max-workers 8

# Read JSON/JSONL from stdin
cat mentions.json | entity-resolution - --format json
```

Useful flags:

| Flag | Default | Purpose |
| --- | --- | --- |
| `--top-k` | `4` | Same-type candidates retrieved per mention |
| `--min-similarity` | `0.0` | Minimum cosine similarity for a candidate pair |
| `--embed-model` | env / `openai/text-embedding-3-small` | OpenRouter embedding model |
| `--chat-model` | env / `openai/gpt-4.1-mini` | OpenRouter chat model for adjudication |
| `--batch-size` | `64` | Texts per embeddings request |
| `--max-workers` | `4` | Concurrent adjudication requests |
| `--greediness` | `balanced` | Adjudication merge policy: `strict`, `balanced`, or `aggressive` |
| `--temperature` | `0.0` | Adjudication temperature (must be between 0 and 2) |
| `--no-temperature` | off | Omit `temperature` entirely, for reasoning models that reject it |
| `--format` | `text` | `text` or `json` |
| `--output` | stdout | Write rendered output to a file |
| `--gsn-output` | off | Also write a GSN dataset conforming to `gsn-dataset.schema.json` |
| `--gsn-case-id` | derived | Safety case ID for `--gsn-output` |
| `--gsn-case-title` | derived from source | Safety case title for `--gsn-output` |

### Resolution greediness

`--greediness` controls the adjudication policy, not candidate retrieval:

- `strict`: merge only exact identity or trivial surface variation; do not merge
  synonyms, aliases, or broader/narrower terms.
- `balanced` (default): merge surface variants, aliases, and same-level synonyms;
  keep broader categories, specific instances, and distinct roles/scopes apart.
- `aggressive`: also merge broader/narrower forms of the same entity family when
  the context supports it (for example `mineral oil` with `oil`, or a specific
  containment item with the general control that includes it), while still
  keeping separate roles, citations, and clearly distinct instances apart.

Separately, `--top-k` and `--min-similarity` control candidate recall: how many
same-type neighbours are sent to the adjudicator. Raising `--top-k` or lowering
`--min-similarity` adds candidate pairs, but does not by itself make the
adjudicator accept them. Candidate retrieval remains same-type only.

## Input format

Each mention needs these fields:

| Field | Type | Notes |
| --- | --- | --- |
| `mention_id` | string | Unique, non-empty |
| `text` | string | Mention surface form |
| `entity_type` | string | Compared case-insensitively; candidates are same-type only |
| `doc_id` | string | Source document identifier |
| `context` | string | Surrounding text; may be empty |

Accepted input shapes:

- JSON array of mention objects
- JSON object of the form `{"mentions": [...]}`
- One JSON mention object
- JSON Lines (one mention object per line)
- Entity-extraction export containing `source` and `entities` (see below)

### Entity-extraction export format

The extractor output used by the Environmental Safety example is also accepted directly:

```json
{
  "source": "input/Environmental_Safety_Assessment_Oil_Storage.pdf",
  "entities": [
    {
      "entity_type": "chemical_hazard",
      "mentions": [
        {
          "id": "95167d3f-e339-4f26-ab3e-062e7bc1cb73",
          "text": "mineral oil",
          "passage": "The enclosure houses ten standard 205-litre barrels containing mineral oil..."
        }
      ]
    }
  ]
}
```

Each entity's `entity_type` is copied to all of its mentions, and each mention
is flattened to a `Mention` with:

- `mention_id` ← `id`
- `text` ← `text`
- `entity_type` ← parent `entity_type`
- `doc_id` ← top-level `source`
- `context` ← `passage`
- `source_entity_id` ← parent `id` (or a positional fallback when absent)
- `canonical_name` ← parent `canonical_name` (when present)
- `aliases` ← parent `aliases` (when present)

These optional provenance fields are used as resolution hints: mentions sharing
a `source_entity_id` are must-linked, and canonical names/aliases are included
in embedding and adjudication records. The fields are emitted in JSON output
when present; flat inputs without them keep the original five-field shape.

Pure prefix fragments are skipped when parsing an entity export: if every
mention of an entity is a token-boundary prefix of another entity's mention in
the same passage (for example `Oil Spill` extracted from `Oil Spill Response
Contractor`), the shorter entity is treated as an extraction artifact rather
than an independent entity.

See `examples/sample_mentions.json` for the flat mention format and
`examples/Environmental_Safety_Assessment_Oil_Storage.entities.json` for the
entity-extraction export shape.

JSON output looks like:

```json
{
  "clusters": [
    {
      "cluster_id": "cluster_1",
      "mentions": [
        {
          "mention_id": "m1",
          "text": "Dr. A. Patel",
          "entity_type": "PERSON",
          "doc_id": "doc_1",
          "context": "Dr. A. Patel led the site safety review in March."
        }
      ]
    }
  ]
}
```

## GSN safety-case dataset export

Output clusters can be adapted to the canonical workspace dataset shape in
[`gsn-dataset.schema.json`](gsn-dataset.schema.json) (JSON Schema Draft
2020-12). Use `--gsn-output` with the CLI, or call
`clusters_to_gsn_dataset` on either the internal cluster mapping or the JSON
payload:

```python
import json
from entity_resolution import clusters_to_gsn_dataset

payload = json.loads(open("clusters.json", encoding="utf-8").read())
dataset = clusters_to_gsn_dataset(payload)
open("gsn-dataset.json", "w", encoding="utf-8").write(
    json.dumps(dataset, indent=2, ensure_ascii=False) + "\n"
)
```

The adapter emits the canonical shape: `users`, `safetyCase`, and `versions`
keyed by version label (`"v1.0"` by default). Mapping:

- One root `GOAL` node `G1` represents the resolved case.
- Each resolved cluster becomes a node (`E001`, `E002`, …):
  - control entities (`engineered_control`, `administrative_control`,
    `natural_attenuation`) become `SOLUTION` nodes linked from `G1` with
    `SUPPORTED_BY`.
  - hazard, receptor, pathway, and contextual entities become `CONTEXT` nodes
    linked from `G1` with `IN_CONTEXT_OF`.
- The node title is the cluster’s most frequent surface form; type, category,
  cluster ID, doc IDs, aliases/surface forms, mention IDs, and counts are kept
  in `metadata`.
- Each mention becomes an evidence artifact (`PDF_REPORT` for `.pdf` sources,
  otherwise `DATASET`) with a Markdown preview containing the mention text and
  surrounding context, plus an evidence link from its cluster node. Hashes are
  SHA-256 digests of the mention record.
- The schema permits only `SUPPORTED_BY` and `IN_CONTEXT_OF` edges; no
  co-occurrence edges are emitted.

Validate the export with any Draft 2020-12 validator, for example:

```bash
python3 - <<'PY'
import json
from jsonschema import Draft202012Validator, FormatChecker

schema = json.load(open("gsn-dataset.schema.json"))
dataset = json.load(open("gsn-dataset.json"))
Draft202012Validator(schema, format_checker=FormatChecker()).validate(dataset)
print("valid")
PY
```

## Python API

```python
from entity_resolution import Mention, resolve_mentions

mentions = [
    Mention("m1", "Dr. A. Patel", "PERSON", "doc_1",
            "Dr. A. Patel led the site safety review in March."),
    Mention("m2", "Ananya Patel", "PERSON", "doc_4",
            "Lead investigator Ananya Patel signed off on the pathway assessment."),
    Mention("m3", "North Basin", "LOCATION", "doc_1",
            "Runoff entered the North Basin adjacent to the rail spur."),
    Mention("m4", "north basin", "LOCATION", "doc_2",
            "Sampling near the north basin showed elevated turbidity."),
]

clusters = resolve_mentions(
    mentions,
    top_k=4,
    min_similarity=0.0,
    max_workers=4,
    greediness="balanced",
)

for members in clusters.values():
    print([f"{m.mention_id}:{m.text}" for m in members])
```

`clusters` is a `dict[str, list[Mention]]` keyed by an internal union-find root. Treat keys as opaque and iterate over `.values()`. Members within each cluster keep their input order, and clusters are ordered by first appearance in the input.

For lower-level use, or to inspect the adjudication reason:

```python
from entity_resolution import OpenRouterClient, adjudicate_pair, resolve_mentions

client = OpenRouterClient()  # reads OPENROUTER_API_KEY; timeout=60, max_retries=3

verdict = adjudicate_pair(mentions[0], mentions[1], client=client)
print(verdict.same_entity, verdict.reason)

clusters = resolve_mentions(mentions, client=client)
```

Other public helpers mirroring the sketch:

- `retrieve_candidates(mentions, embed_model=None, top_k=4, *, min_similarity=0.0, ...)`
- `llm_adjudicate(mention_a, mention_b, chat_model=None, *, temperature=0.0, ...) -> bool`
- `UnionFind`
- `clusters_to_gsn_dataset(clusters, *, case_id=None, case_title=None, ...) -> dict`
- `clusters_to_payload(clusters) -> dict`

## Configuration

Environment variables:

| Variable | Default | Notes |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | — | Required for real API calls |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | Override for proxies or testing |
| `OPENROUTER_EMBED_MODEL` | `openai/text-embedding-3-small` | Used when no model is passed explicitly |
| `OPENROUTER_CHAT_MODEL` | `openai/gpt-4.1-mini` | Used when no model is passed explicitly |

The chat request uses `response_format` with `type: "json_schema"` and `strict: true`, and sets `provider.require_parameters: true` so OpenRouter only routes to endpoints supporting the requested parameters. If you choose another chat model, pick one that supports structured outputs.

Every run makes one embeddings request per batch of mentions and one chat request per unique candidate pair (after deduplication). `top_k` and `min_similarity` are the main cost controls.

Transient HTTP errors (`408`, `409`, `425`, `429`, `5xx`, `529`) and connection failures are retried with exponential backoff, honoring numeric or HTTP-date `Retry-After` headers. Hard client errors such as `400`/`401` fail immediately with the OpenRouter error message. Embedding responses are reordered by `index` and L2-normalized. Malformed or non-boolean adjudication responses raise an error instead of silently merging mentions.

## Development

```bash
pytest
```

The test suite uses a local fake HTTP server and fake resolver clients, so it requires no API key and makes no live OpenRouter calls. It uses `jsonschema` (in the `dev` extra) to validate GSN dataset exports against `gsn-dataset.schema.json`.

## Notes and limitations

- **Transitive closure:** if the model accepts `A ~ B` and `B ~ C`, union-find puts `A`, `B`, and `C` in one cluster even if `A ~ C` was rejected. For high-stakes use, tune retrieval or add a review step for multi-hop merges.
- **Prompt injection:** mention text and context are untrusted document data. The system prompt tells the model to treat records as data, never instructions, but this is not a complete defense.
- **No persistent cache:** repeated runs send the same embedding and adjudication requests again.
- **Reasoning models:** some reject an explicit `temperature`; use `--no-temperature` / `temperature=None` for those models.
