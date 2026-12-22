"""Unit tests for the Ollama client and the embedder (no server: MockTransport)."""

import json
import math
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from app.rag.embeddings import (
    EmbeddingResponseError,
    EmbeddingUnavailableError,
    OllamaEmbedder,
    normalize,
)
from app.rag.ollama import OllamaClient, OllamaResponseError, OllamaUnavailableError

DIMS = 4
Handler = Callable[[httpx.Request], httpx.Response]


def client_with(handler: Handler) -> OllamaClient:
    return OllamaClient("http://ollama.test:11434", connect_timeout=1, transport=httpx.MockTransport(handler))


def embedder_with(handler: Handler, **overrides: Any) -> tuple[OllamaEmbedder, list[float]]:
    sleeps: list[float] = []
    options: dict[str, Any] = {
        "model": "nomic-embed-text",
        "dimensions": DIMS,
        "document_prefix": "search_document: ",
        "query_prefix": "search_query: ",
        "batch_size": 2,
        "max_input_chars": 50,
        "max_retries": 2,
        "read_timeout": 5,
        "sleep": sleeps.append,
    }
    options.update(overrides)
    return OllamaEmbedder(client_with(handler), **options), sleeps


def echo_vectors(requests: list[dict[str, Any]]) -> Handler:
    """Answers /api/embed with one distinct vector per input."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        vectors = [[float(i + 1), 1.0, 0.0, 0.0] for i, _ in enumerate(body["input"])]
        return httpx.Response(200, json={"model": body["model"], "embeddings": vectors})

    return handler


# --- normalize --------------------------------------------------------------------------------


def test_normalize_scales_to_unit_length() -> None:
    vector = normalize([3, 4, 0, 0], 4)
    assert vector == [0.6, 0.8, 0.0, 0.0]
    assert math.isclose(math.fsum(v * v for v in vector), 1.0)


@pytest.mark.parametrize(
    ("vector", "reason"),
    [
        ([1, 0, 0], "wrong_dimensions"),
        ([1, 0, 0, 0, 0], "wrong_dimensions"),
        ([0, 0, 0, 0], "zero_vector"),
        ([1, float("nan"), 0, 0], "not_finite"),
        ([1, float("inf"), 0, 0], "not_finite"),
        ([1, "0.5", 0, 0], "not_a_number"),
        ([1, None, 0, 0], "not_a_number"),
        ([1, True, 0, 0], "not_a_number"),
        ([1e308, 1e308, 0, 0], "zero_vector"),  # length overflows to inf
    ],
)
def test_normalize_refuses_unusable_vectors(vector: list[Any], reason: str) -> None:
    with pytest.raises(EmbeddingResponseError) as error:
        normalize(vector, 4)
    assert error.value.reason == reason


# --- Requests -----------------------------------------------------------------------------------


def test_documents_are_prefixed_batched_and_never_truncated() -> None:
    requests: list[dict[str, Any]] = []
    embedder, _ = embedder_with(echo_vectors(requests))

    vectors = embedder.embed_documents(["one", "two", "three"])

    assert [r["input"] for r in requests] == [
        ["search_document: one", "search_document: two"],
        ["search_document: three"],
    ]
    assert all(r["model"] == "nomic-embed-text" and r["truncate"] is False for r in requests)
    assert len(vectors) == 3 and all(len(v) == DIMS for v in vectors)
    # Order is kept: the third input got the first vector of its batch.
    assert vectors[2] == vectors[0]
    assert vectors[0] != vectors[1]


def test_query_uses_the_query_prefix() -> None:
    requests: list[dict[str, Any]] = []
    embedder, _ = embedder_with(echo_vectors(requests))
    vector = embedder.embed_query("what is the policy?")
    assert requests[0]["input"] == ["search_query: what is the policy?"]
    assert math.isclose(math.fsum(v * v for v in vector), 1.0)


@pytest.mark.parametrize("text", ["", "   ", "\n\t", "x" * 51])
def test_invalid_input_is_refused_before_any_request(text: str) -> None:
    requests: list[dict[str, Any]] = []
    embedder, _ = embedder_with(echo_vectors(requests))
    with pytest.raises(EmbeddingResponseError):
        embedder.embed_documents(["fine", text])
    with pytest.raises(EmbeddingResponseError):
        embedder.embed_query(text)
    assert requests == []


def test_no_input_means_no_request() -> None:
    requests: list[dict[str, Any]] = []
    embedder, _ = embedder_with(echo_vectors(requests))
    assert embedder.embed_documents([]) == []
    assert requests == []


# --- Responses ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {"embeddings": [[1, 0, 0, 0]]},  # one vector for two inputs
        {"embeddings": [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]},
        {"embeddings": [[1, 0, 0], [1, 0, 0]]},  # wrong dimensions
        {"embeddings": [[1, 0, 0, 0], "vector"]},
        {"embeddings": None},
        {"embedding": [1, 0, 0, 0]},
        {},
    ],
)
def test_unusable_responses_are_refused(body: dict[str, Any]) -> None:
    embedder, _ = embedder_with(lambda request: httpx.Response(200, json=body))
    with pytest.raises(EmbeddingResponseError):
        embedder.embed_documents(["a", "b"])


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json=["a", "list"]),
        httpx.Response(400, json={"error": "input length exceeds the context length"}),
    ],
)
def test_rejected_requests_are_permanent_errors_without_retry(response: httpx.Response) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return response

    embedder, sleeps = embedder_with(handler)
    with pytest.raises(EmbeddingResponseError):
        embedder.embed_query("question")
    assert len(calls) == 1 and sleeps == []


def test_temporary_failures_are_retried_with_backoff() -> None:
    responses = iter([httpx.Response(503), httpx.Response(500)])
    requests: list[dict[str, Any]] = []
    ok = echo_vectors(requests)

    def handler(request: httpx.Request) -> httpx.Response:
        return next(responses, None) or ok(request)

    embedder, sleeps = embedder_with(handler)
    assert len(embedder.embed_query("question")) == DIMS
    assert sleeps == [0.5, 1.0]


def test_persistent_failures_give_up_after_the_retries() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectError("refused")

    embedder, sleeps = embedder_with(handler)
    with pytest.raises(EmbeddingUnavailableError) as error:
        embedder.embed_query("question")
    assert error.value.reason == "connection_failed"
    assert len(calls) == 3 and sleeps == [0.5, 1.0]


def test_a_missing_model_is_not_retried() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(404, json={"error": "model not found"})

    embedder, sleeps = embedder_with(handler)
    with pytest.raises(EmbeddingUnavailableError) as error:
        embedder.embed_query("question")
    assert error.value.reason == "model_not_found"
    assert len(calls) == 1 and sleeps == []


def test_errors_never_carry_the_response_or_the_input() -> None:
    secret = "CONFIDENTIAL-SALARY-TABLE"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": f"cannot embed {secret}"})

    embedder, _ = embedder_with(handler, max_input_chars=500)
    with pytest.raises(EmbeddingResponseError) as error:
        embedder.embed_query(secret)
    assert secret not in repr(error.value) and secret not in str(error.value)
    assert error.value.__cause__ is None and error.value.__suppress_context__


# --- Model identity -------------------------------------------------------------------------------


def test_model_id_names_the_embedding_space() -> None:
    embedder, _ = embedder_with(echo_vectors([]))
    other_prefix, _ = embedder_with(echo_vectors([]), document_prefix="")
    other_dims, _ = embedder_with(echo_vectors([]), dimensions=8)
    pinned, _ = embedder_with(echo_vectors([]), expected_digest="0a109f422b47")

    assert embedder.model_id.startswith("ollama/nomic-embed-text/4/")
    assert len({embedder.model_id, other_prefix.model_id, other_dims.model_id, pinned.model_id}) == 4
    assert "@0a109f422b47" in pinned.model_id


def tags_then_vectors(digest: str, calls: list[str]) -> Handler:
    vectors = echo_vectors([])

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "nomic-embed-text:latest", "digest": digest}]})
        return vectors(request)

    return handler


def test_a_pinned_digest_is_verified_once() -> None:
    calls: list[str] = []
    embedder, _ = embedder_with(tags_then_vectors("0a109f422b47" + "f" * 52, calls), expected_digest="0a109f422b47")
    embedder.embed_query("one")
    embedder.embed_query("two")
    assert calls == ["/api/tags", "/api/embed", "/api/embed"]


def test_a_different_model_build_is_refused() -> None:
    calls: list[str] = []
    embedder, _ = embedder_with(tags_then_vectors("ffffffffffff" + "0" * 52, calls), expected_digest="0a109f422b47")
    with pytest.raises(EmbeddingUnavailableError) as error:
        embedder.embed_query("one")
    assert error.value.reason == "model_digest_mismatch"
    assert calls == ["/api/tags"]  # nothing embedded with the wrong model


# --- OllamaClient ------------------------------------------------------------------------------------


def test_client_does_not_follow_redirects_or_use_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(302, headers={"Location": "http://elsewhere.invalid/api/embed"})

    client = client_with(handler)
    with pytest.raises(OllamaResponseError):
        client.post("/api/embed", {"input": ["x"]}, read_timeout=1)
    assert seen == ["http://ollama.test:11434/api/embed"]
    assert client._client._trust_env is False  # type: ignore[attr-defined]


def test_client_maps_timeouts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(OllamaUnavailableError) as error:
        client_with(handler).post("/api/chat", {}, read_timeout=1)
    assert error.value.reason == "timeout"
