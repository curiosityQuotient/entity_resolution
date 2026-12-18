# Entity Resolution

LLM-assisted entity resolution using OpenRouter for both embeddings and pair adjudication.

The pipeline is:

1. **Embed** each mention (`[entity_type] text | Context: context`) in batches through OpenRouter's `/embeddings` endpoint.
2. **Retrieve** up to `top_k` same-type candidates per mention by cosine similarity, above an optional threshold.
3. **Adjudicate** each unique candidate pair with an OpenRouter chat model, using strict JSON-schema output:
   `{"same_entity": bool, "reason": str}`.
4. **Cluster** accepted pairs with union-find.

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

# Write JSON clusters to a file
entity-resolution examples/sample_mentions.json --format json --output clusters.json

# Tune candidate retrieval and concurrency
entity-resolution mentions.jsonl --top-k 3 --min-similarity 0.35 --max-workers 4

# Read JSON/JSONL from stdin
cat mentions.json | entity-resolution - --format json
```

Useful flags:

| Flag | Default | Purpose |
| --- | --- | --- |
| `--top-k` | `2` | Same-type candidates retrieved per mention |
| `--min-similarity` | `0.0` | Minimum cosine similarity for a candidate pair |
| `--embed-model` | env / `openai/text-embedding-3-small` | OpenRouter embedding model |
| `--chat-model` | env / `openai/gpt-4.1-mini` | OpenRouter chat model for adjudication |
| `--batch-size` | `64` | Texts per embeddings request |
| `--max-workers` | `4` | Concurrent adjudication requests |
| `--temperature` | `0.0` | Adjudication temperature (must be between 0 and 2) |
| `--no-temperature` | off | Omit `temperature` entirely, for reasoning models that reject it |
| `--format` | `text` | `text` or `json` |
| `--output` | stdout | Write rendered output to a file |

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

See `examples/sample_mentions.json`.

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
    top_k=2,
    min_similarity=0.0,
    max_workers=4,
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

- `retrieve_candidates(mentions, embed_model=None, top_k=2, *, min_similarity=0.0, ...)`
- `llm_adjudicate(mention_a, mention_b, chat_model=None, *, temperature=0.0, ...) -> bool`
- `UnionFind`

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

The test suite uses a local fake HTTP server and fake resolver clients, so it requires no API key and makes no live OpenRouter calls.

## Notes and limitations

- **Transitive closure:** if the model accepts `A ~ B` and `B ~ C`, union-find puts `A`, `B`, and `C` in one cluster even if `A ~ C` was rejected. For high-stakes use, tune retrieval or add a review step for multi-hop merges.
- **Prompt injection:** mention text and context are untrusted document data. The system prompt tells the model to treat records as data, never instructions, but this is not a complete defense.
- **No persistent cache:** repeated runs send the same embedding and adjudication requests again.
- **Reasoning models:** some reject an explicit `temperature`; use `--no-temperature` / `temperature=None` for those models.
