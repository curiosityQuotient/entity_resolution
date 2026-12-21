from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest

from entity_resolution import (
    Adjudication,
    OpenRouterAPIError,
    OpenRouterClient,
    OpenRouterConfigError,
    OpenRouterError,
    OpenRouterResponseError,
    resolve_mentions,
)
from entity_resolution.samples import SAMPLE_MENTIONS

Responder = Callable[[str, dict[str, Any], int], dict[str, Any]]


class _TestServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, responder: Responder) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        super().__init__(("127.0.0.1", 0), _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: _TestServer

    def do_POST(self) -> None:  # noqa: N802 (stdlib naming)
        length = int(self.headers.get("Content-Length", "0"))
        raw_request = self.rfile.read(length)
        payload = json.loads(raw_request.decode("utf-8"))
        self.server.requests.append(
            {
                "path": self.path,
                "headers": {key.lower(): value for key, value in self.headers.items()},
                "body": payload,
            }
        )

        response = self.server.responder(
            self.path, payload, len(self.server.requests)
        )
        status = int(response.get("status", 200))
        body = response.get("body", {})
        raw_body = (
            body.encode("utf-8")
            if isinstance(body, str)
            else json.dumps(body).encode("utf-8")
        )

        self.send_response(status)
        for name, value in response.get("headers", {}).items():
            self.send_header(name, value)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw_body)))
        self.end_headers()
        self.wfile.write(raw_body)

    def log_message(self, format: str, *args: Any) -> None:
        return


@contextlib.contextmanager
def fake_openrouter(responder: Responder) -> Iterator[tuple[_TestServer, str]]:
    server = _TestServer(responder)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield server, f"http://{host}:{port}/api/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _chat_response(content: Any, **extra: Any) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    message.update(extra)
    return {"choices": [{"finish_reason": "stop", "message": message}]}


def test_embed_batches_normalizes_and_restores_index_order() -> None:
    def responder(path: str, body: dict[str, Any], attempt: int) -> dict[str, Any]:
        assert path == "/api/v1/embeddings"
        inputs = body["input"]
        items = [
            {"index": index, "embedding": [float(index + 1), 1.0]}
            for index in range(len(inputs))
        ]
        items.reverse()
        return {"body": {"data": items}}

    with fake_openrouter(responder) as (server, base_url):
        sleeps: list[float] = []
        client = OpenRouterClient(
            api_key="sk-test", base_url=base_url, sleep=sleeps.append
        )
        vectors = client.embed(
            ["alpha", "beta", "gamma"], model="test/embed", batch_size=2
        )

    assert vectors.shape == (3, 2)
    expected = np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(vectors, expected, rtol=1e-6, atol=1e-6)

    assert [request["body"]["input"] for request in server.requests] == [
        ["alpha", "beta"],
        ["gamma"],
    ]
    assert all(request["body"]["model"] == "test/embed" for request in server.requests)
    assert all(
        request["body"]["encoding_format"] == "float" for request in server.requests
    )
    headers = server.requests[0]["headers"]
    assert headers["authorization"] == "Bearer sk-test"
    assert headers["x-title"] == "entity-resolution"
    assert sleeps == []


def test_adjudicate_sends_schema_and_parses_verdict() -> None:
    def responder(path: str, body: dict[str, Any], attempt: int) -> dict[str, Any]:
        assert path == "/api/v1/chat/completions"
        return {
            "body": _chat_response(
                json.dumps({"same_entity": False, "reason": "Different people."})
            )
        }

    mention_a, mention_b = SAMPLE_MENTIONS[:2]
    with fake_openrouter(responder) as (server, base_url):
        client = OpenRouterClient(
            api_key="sk-test", base_url=base_url, max_retries=0
        )
        verdict = client.adjudicate(
            mention_a, mention_b, model="test/chat", temperature=0.0
        )
        verdict_without_temperature = client.adjudicate(
            mention_a, mention_b, model="test/chat", temperature=None
        )

    assert verdict == Adjudication(False, "Different people.")
    assert verdict_without_temperature == verdict
    assert len(server.requests) == 2

    request = server.requests[0]["body"]
    assert request["model"] == "test/chat"
    assert request["temperature"] == 0.0
    assert request["provider"] == {"require_parameters": True}
    response_format = request["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "entity_resolution_verdict"
    assert response_format["json_schema"]["strict"] is True
    schema = response_format["json_schema"]["schema"]
    assert schema["required"] == ["same_entity", "reason"]
    assert schema["additionalProperties"] is False

    system_message, user_message = request["messages"]
    assert system_message["role"] == "system"
    assert "untrusted data" in system_message["content"]
    assert user_message["role"] == "user"
    prefix, raw_records = user_message["content"].split("\n", 1)
    assert prefix == "Adjudicate this pair:"
    records = json.loads(raw_records)
    assert records["entity_type"] == "PERSON"
    assert records["mention_a"]["mention_id"] == "m1"
    assert records["mention_a"]["text"] == "Dr. A. Patel"
    assert records["mention_b"]["doc_id"] == "doc_4"
    assert records["mention_b"]["context"].startswith("Lead investigator")

    assert "temperature" not in server.requests[1]["body"]


@pytest.mark.parametrize(
    "content",
    [
        '```json\n{"same_entity": true, "reason": "Same."}\n```',
        [{"type": "text", "text": '{"same_entity": true, "reason": "Same."}'}],
    ],
)
def test_adjudicate_tolerates_fences_and_content_parts(content: Any) -> None:
    def responder(path: str, body: dict[str, Any], attempt: int) -> dict[str, Any]:
        return {"body": _chat_response(content)}

    with fake_openrouter(responder) as (server, base_url):
        client = OpenRouterClient(api_key="sk-test", base_url=base_url)
        verdict = client.adjudicate(
            SAMPLE_MENTIONS[0], SAMPLE_MENTIONS[1], model="test/chat"
        )

    assert verdict == Adjudication(True, "Same.")


@pytest.mark.parametrize(
    "content",
    [
        '{"same_entity": "true", "reason": "x"}',
        '{"same_entity": true}',
        '{"same_entity": true, "reason": 3}',
        "not json",
        "[]",
    ],
)
def test_adjudicate_rejects_malformed_verdicts(content: str) -> None:
    def responder(path: str, body: dict[str, Any], attempt: int) -> dict[str, Any]:
        return {"body": _chat_response(content)}

    with fake_openrouter(responder) as (server, base_url):
        client = OpenRouterClient(api_key="sk-test", base_url=base_url)
        with pytest.raises(OpenRouterResponseError):
            client.adjudicate(
                SAMPLE_MENTIONS[0], SAMPLE_MENTIONS[1], model="test/chat"
            )


@pytest.mark.parametrize(
    ("response_body", "match"),
    [
        ({"choices": []}, "choices"),
        (
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": None},
                    }
                ]
            },
            "no adjudication content",
        ),
        (
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "refusal": "I cannot help with that.",
                        }
                    }
                ]
            },
            "refused",
        ),
    ],
)
def test_adjudicate_rejects_bad_envelopes(
    response_body: dict[str, Any], match: str
) -> None:
    def responder(path: str, body: dict[str, Any], attempt: int) -> dict[str, Any]:
        return {"body": response_body}

    with fake_openrouter(responder) as (server, base_url):
        client = OpenRouterClient(api_key="sk-test", base_url=base_url)
        with pytest.raises(OpenRouterResponseError, match=match):
            client.adjudicate(
                SAMPLE_MENTIONS[0], SAMPLE_MENTIONS[1], model="test/chat"
            )


def test_embed_rejects_mismatched_embedding_count() -> None:
    def responder(path: str, body: dict[str, Any], attempt: int) -> dict[str, Any]:
        return {"body": {"data": [{"index": 0, "embedding": [1.0, 2.0]}]}}

    with fake_openrouter(responder) as (server, base_url):
        client = OpenRouterClient(api_key="sk-test", base_url=base_url)
        with pytest.raises(OpenRouterResponseError, match="Expected 2 embeddings"):
            client.embed(["a", "b"], model="test/embed")


def test_retries_transient_errors_and_honors_retry_after() -> None:
    def responder(path: str, body: dict[str, Any], attempt: int) -> dict[str, Any]:
        if attempt == 1:
            return {
                "status": 429,
                "headers": {"Retry-After": "0"},
                "body": {"error": {"message": "rate limited"}},
            }
        if attempt == 2:
            return {
                "status": 503,
                "body": {"error": {"message": "provider overloaded"}},
            }
        return {
            "body": _chat_response(
                json.dumps({"same_entity": True, "reason": "Same entity."})
            )
        }

    with fake_openrouter(responder) as (server, base_url):
        sleeps: list[float] = []
        client = OpenRouterClient(
            api_key="sk-test",
            base_url=base_url,
            max_retries=2,
            backoff_factor=0.5,
            sleep=sleeps.append,
        )
        verdict = client.adjudicate(
            SAMPLE_MENTIONS[0], SAMPLE_MENTIONS[1], model="test/chat"
        )

    assert verdict.same_entity is True
    assert len(server.requests) == 3
    assert sleeps == [0.0, 1.0]


def test_non_retryable_api_error_fails_fast() -> None:
    def responder(path: str, body: dict[str, Any], attempt: int) -> dict[str, Any]:
        return {
            "status": 400,
            "body": {"error": {"message": "Invalid model"}},
        }

    with fake_openrouter(responder) as (server, base_url):
        sleeps: list[float] = []
        client = OpenRouterClient(
            api_key="sk-test",
            base_url=base_url,
            max_retries=3,
            sleep=sleeps.append,
        )
        with pytest.raises(OpenRouterAPIError) as exc_info:
            client.adjudicate(
                SAMPLE_MENTIONS[0], SAMPLE_MENTIONS[1], model="test/chat"
            )

    assert exc_info.value.status_code == 400
    assert "Invalid model" in str(exc_info.value)
    assert len(server.requests) == 1
    assert sleeps == []


def test_retry_exhaustion_raises_api_error() -> None:
    def responder(path: str, body: dict[str, Any], attempt: int) -> dict[str, Any]:
        return {
            "status": 500,
            "body": {"error": {"message": "upstream exploded"}},
        }

    with fake_openrouter(responder) as (server, base_url):
        sleeps: list[float] = []
        client = OpenRouterClient(
            api_key="sk-test",
            base_url=base_url,
            max_retries=2,
            backoff_factor=0.0,
            sleep=sleeps.append,
        )
        with pytest.raises(OpenRouterAPIError, match="upstream exploded"):
            client.adjudicate(
                SAMPLE_MENTIONS[0], SAMPLE_MENTIONS[1], model="test/chat"
            )

    assert len(server.requests) == 3
    assert sleeps == [0.0, 0.0]


def test_missing_api_key_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(OpenRouterConfigError, match="OPENROUTER_API_KEY"):
        OpenRouterClient()


def test_client_reads_key_and_base_url_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-from-env")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://example.test/api/v1/")
    client = OpenRouterClient()
    assert client.base_url == "https://example.test/api/v1"


def test_unreachable_server_becomes_openrouter_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.error
    import urllib.request

    def fail_urlopen(*args: Any, **kwargs: Any):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", fail_urlopen)
    sleeps: list[float] = []
    client = OpenRouterClient(
        api_key="sk-test",
        base_url="http://127.0.0.1:9/api/v1",
        max_retries=1,
        backoff_factor=0.0,
        sleep=sleeps.append,
    )
    with pytest.raises(OpenRouterError, match="Could not reach OpenRouter"):
        client.embed(["hello"], model="test/embed")
    assert sleeps == [0.0]


def test_resolve_mentions_end_to_end_over_http() -> None:
    embeddings = [
        [1.0, 0.0],
        [0.8, 0.6],
        [1.0, 0.0],
        [0.8, 0.6],
        [0.0, 1.0],
    ]

    def responder(path: str, body: dict[str, Any], attempt: int) -> dict[str, Any]:
        if path == "/api/v1/embeddings":
            assert len(body["input"]) == len(embeddings)
            return {
                "body": {
                    "data": [
                        {"index": index, "embedding": embedding}
                        for index, embedding in enumerate(embeddings)
                    ]
                }
            }
        if path == "/api/v1/chat/completions":
            raw_records = body["messages"][1]["content"].split("\n", 1)[1]
            records = json.loads(raw_records)
            ids = {
                records["mention_a"]["mention_id"],
                records["mention_b"]["mention_id"],
            }
            same = ids in ({"m1", "m2"}, {"m3", "m4"})
            return {
                "body": _chat_response(
                    json.dumps(
                        {
                            "same_entity": same,
                            "reason": "Same entity." if same else "Different.",
                        }
                    )
                )
            }
        raise AssertionError(f"unexpected path: {path}")

    with fake_openrouter(responder) as (server, base_url):
        client = OpenRouterClient(api_key="sk-test", base_url=base_url)
        groups = resolve_mentions(
            SAMPLE_MENTIONS,
            top_k=2,
            embed_model="test/embed",
            chat_model="test/chat",
            max_workers=2,
            client=client,
        )

    assert [[m.mention_id for m in members] for members in groups.values()] == [
        ["m1", "m2"],
        ["m3", "m4"],
        ["m5"],
    ]
    paths = [request["path"] for request in server.requests]
    assert paths.count("/api/v1/embeddings") == 1
    assert paths.count("/api/v1/chat/completions") == 2


def test_adjudicate_greediness_selects_policy_prompt() -> None:
    requests: list[dict[str, Any]] = []

    def responder(path: str, body: dict[str, Any], attempt: int) -> dict[str, Any]:
        requests.append(body)
        return {
            "body": _chat_response(
                json.dumps({"same_entity": False, "reason": "Different."})
            )
        }

    mention_a, mention_b = SAMPLE_MENTIONS[:2]
    with fake_openrouter(responder) as (_, base_url):
        client = OpenRouterClient(api_key="sk-test", base_url=base_url)
        client.adjudicate(
            mention_a, mention_b, model="test/chat", greediness="strict"
        )
        client.adjudicate(
            mention_a, mention_b, model="test/chat", greediness="AGGRESSIVE"
        )

        with pytest.raises(ValueError, match="greediness must be one of"):
            client.adjudicate(
                mention_a, mention_b, model="test/chat", greediness="extreme"
            )

    strict_system = requests[0]["messages"][0]["content"]
    aggressive_system = requests[1]["messages"][0]["content"]
    assert "exact identity or trivial surface variation" in strict_system
    assert "broader/narrower forms of the same entity family" in aggressive_system
    assert strict_system != aggressive_system
