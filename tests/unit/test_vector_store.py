"""Unit tests for the Chroma vector store client (no server: MockTransport)."""

import json
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from app.rag.vector_store import (
    ChromaVectorStore,
    IncompatibleCollectionError,
    VectorRecord,
    VectorStoreResponseError,
    VectorStoreUnavailableError,
    collection_name,
)

MODEL = "ollama/test-model/3/abcd1234"
COLLECTIONS = "/api/v2/tenants/default_tenant/databases/default_database/collections"


class FakeChroma:
    """Records requests; answers collection creation and operations."""

    def __init__(self, *, metadata: dict[str, Any] | None = None, space: str = "cosine") -> None:
        self.requests: list[tuple[str, str, Any]] = []
        self.metadata = metadata
        self.space = space
        self.responses: dict[str, Callable[[dict[str, Any]], httpx.Response]] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body))
        if request.url.path == COLLECTIONS and request.method == "POST":
            metadata = self.metadata if self.metadata is not None else body["metadata"]
            return httpx.Response(
                200,
                json={"id": "col-1", "name": body["name"], "metadata": metadata,
                      "configuration_json": {"hnsw": {"space": self.space}}},
            )
        operation = request.url.path.rsplit("/", 1)[-1]
        if operation in self.responses:
            return self.responses[operation](body)
        return httpx.Response(200, json={})

    def operations(self) -> list[tuple[str, Any]]:
        return [(path.rsplit("/", 1)[-1], body) for _, path, body in self.requests if path != COLLECTIONS]


def store_with(handler: Callable[[httpx.Request], httpx.Response], **overrides: Any) -> ChromaVectorStore:
    options: dict[str, Any] = {"model_id": MODEL, "dimensions": 3, "collection_prefix": "aegistest"}
    options.update(overrides)
    return ChromaVectorStore("http://chroma.test:8000", transport=httpx.MockTransport(handler), **options)


def record(document_id: uuid.UUID, index: int, pages: tuple[int, int] | None = None) -> VectorRecord:
    return VectorRecord(
        chunk_id=uuid.uuid4(), document_id=document_id, chunk_index=index,
        page_start=pages[0] if pages else None, page_end=pages[1] if pages else None,
        content_sha256="ab" * 32, embedding=[1.0, 0.0, 0.0],
    )


def query_response(ids: list[str], distances: list[Any], metadatas: list[Any] | None = None) -> Callable[[dict[str, Any]], httpx.Response]:
    def respond(body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(200, json={"ids": [ids], "distances": [distances],
                                         "metadatas": [metadatas or [{}] * len(ids)]})
    return respond


# --- Collections --------------------------------------------------------------------------------


def test_collection_name_depends_on_the_model() -> None:
    assert collection_name("aegistest", MODEL) == collection_name("aegistest", MODEL)
    assert collection_name("aegistest", MODEL) != collection_name("aegistest", MODEL + "x")
    assert collection_name("aegistest", MODEL).startswith("aegistest_")


def test_collection_is_created_once_with_its_embedding_space() -> None:
    chroma = FakeChroma()
    store = store_with(chroma)
    store.delete_document(uuid.uuid4())
    store.delete_document(uuid.uuid4())

    creations = [body for method, path, body in chroma.requests if path == COLLECTIONS]
    assert len(creations) == 1
    assert creations[0]["get_or_create"] is True
    assert creations[0]["metadata"] == {
        "hnsw:space": "cosine", "aegisrag_model_id": MODEL, "aegisrag_dimensions": 3, "aegisrag_schema": 1,
    }


@pytest.mark.parametrize(
    ("metadata", "space"),
    [
        ({"aegisrag_model_id": "ollama/other/3/x", "aegisrag_dimensions": 3}, "cosine"),
        ({"aegisrag_model_id": MODEL, "aegisrag_dimensions": 768}, "cosine"),
        ({"aegisrag_model_id": MODEL, "aegisrag_dimensions": 3}, "l2"),
        ({}, "cosine"),  # created by something else
    ],
)
def test_incompatible_collections_are_refused(metadata: dict[str, Any], space: str) -> None:
    chroma = FakeChroma(metadata=metadata, space=space)
    store = store_with(chroma)
    with pytest.raises(IncompatibleCollectionError):
        store.upsert([record(uuid.uuid4(), 0)])
    assert chroma.operations() == []  # nothing written into it


def test_check_does_not_create_the_collection() -> None:
    chroma = FakeChroma()
    store_with(chroma).check()
    assert [path for _, path, _ in chroma.requests] == ["/api/v2/heartbeat"]


# --- Writing ------------------------------------------------------------------------------------


def test_upsert_sends_ids_vectors_and_metadata_but_never_text() -> None:
    chroma = FakeChroma()
    document_id = uuid.uuid4()
    records = [record(document_id, 0, (1, 2)), record(document_id, 1)]
    store_with(chroma).upsert(records)

    [(operation, body)] = chroma.operations()
    assert operation == "upsert"
    assert set(body) == {"ids", "embeddings", "metadatas"}  # no "documents"
    assert body["ids"] == [str(r.chunk_id) for r in records]
    assert body["metadatas"][0] == {
        "document_id": str(document_id), "chunk_index": 0, "content_sha256": "ab" * 32,
        "schema": 1, "page_start": 1, "page_end": 2,
    }
    assert "page_start" not in body["metadatas"][1]


def test_upsert_is_batched() -> None:
    chroma = FakeChroma()
    document_id = uuid.uuid4()
    store_with(chroma).upsert([record(document_id, i) for i in range(600)])
    assert [len(body["ids"]) for _, body in chroma.operations()] == [256, 256, 88]


@pytest.mark.parametrize("embedding", [[1.0, 0.0], [1.0, float("nan"), 0.0], [float("inf"), 0, 0]])
def test_invalid_vectors_are_never_sent(embedding: list[float]) -> None:
    chroma = FakeChroma()
    bad = VectorRecord(uuid.uuid4(), uuid.uuid4(), 0, None, None, "ab" * 32, embedding)
    with pytest.raises(VectorStoreResponseError):
        store_with(chroma).upsert([record(uuid.uuid4(), 0), bad])
    assert chroma.operations() == []


def test_delete_document_filters_by_document_id() -> None:
    chroma = FakeChroma()
    document_id = uuid.uuid4()
    store_with(chroma).delete_document(document_id)
    assert chroma.operations() == [("delete", {"where": {"document_id": str(document_id)}})]


# --- Querying -----------------------------------------------------------------------------------


def test_query_without_document_ids_never_reaches_the_server() -> None:
    chroma = FakeChroma()
    assert store_with(chroma).query([1.0, 0.0, 0.0], [], 5) == []
    assert chroma.requests == []


def test_query_filters_by_the_given_document_ids() -> None:
    chroma = FakeChroma()
    chroma.responses["query"] = query_response(["c1"], [0.1], [{"document_id": "x"}])
    ids = [uuid.uuid4(), uuid.uuid4()]

    hits = store_with(chroma).query([1.0, 0.0, 0.0], ids + [ids[0]], 4)

    [(operation, body)] = chroma.operations()
    assert body["where"] == {"document_id": {"$in": [str(i) for i in ids]}}  # duplicates removed
    assert body["n_results"] == 4 and body["include"] == ["metadatas", "distances"]
    assert [(h.vector_id, h.distance, h.metadata) for h in hits] == [("c1", 0.1, {"document_id": "x"})]


def test_large_filters_are_split_and_merged_by_distance() -> None:
    chroma = FakeChroma()
    answers = iter([query_response(["a", "b"], [0.3, 0.6]), query_response(["c", "d"], [0.1, 0.5])])
    chroma.responses["query"] = lambda body: next(answers)(body)

    hits = store_with(chroma, filter_batch_size=2).query([1.0, 0.0, 0.0], [uuid.uuid4() for _ in range(3)], 3)

    assert [len(body["where"]["document_id"]["$in"]) for _, body in chroma.operations()] == [2, 1]
    assert [h.vector_id for h in hits] == ["c", "a", "d"]


@pytest.mark.parametrize(
    "body",
    [
        {"ids": [["a"]], "distances": [[0.1, 0.2]]},
        {"ids": [["a"]], "distances": [["near"]]},
        {"ids": [["a"]], "distances": [[float("nan")]]},
        {"ids": [[1]], "distances": [[0.1]]},
        {"ids": [["a"], ["b"]], "distances": [[0.1], [0.2]]},
        {"ids": "a", "distances": [[0.1]]},
        {"distances": [[0.1]]},
        {"ids": [["a"]], "distances": [[0.1]], "metadatas": [[{}, {}]]},
    ],
)
def test_malformed_query_responses_are_refused(body: dict[str, Any]) -> None:
    chroma = FakeChroma()
    chroma.responses["query"] = lambda request: httpx.Response(200, content=json.dumps(body, allow_nan=True))
    with pytest.raises(VectorStoreResponseError):
        store_with(chroma).query([1.0, 0.0, 0.0], [uuid.uuid4()], 3)


def test_query_vector_dimensions_are_checked() -> None:
    with pytest.raises(VectorStoreResponseError):
        store_with(FakeChroma()).query([1.0, 0.0], [uuid.uuid4()], 3)


# --- Failures -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(500), VectorStoreUnavailableError),
        (httpx.Response(503), VectorStoreUnavailableError),
        (httpx.Response(400, json={"message": "Collection expecting dimension 3"}), VectorStoreResponseError),
        (httpx.Response(200, content=b"<html>"), VectorStoreResponseError),
    ],
)
def test_server_failures_are_mapped(response: httpx.Response, error: type[Exception]) -> None:
    chroma = FakeChroma()
    chroma.responses["delete"] = lambda body: response
    with pytest.raises(error):
        store_with(chroma).delete_document(uuid.uuid4())


def test_connection_failures_are_temporary() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(VectorStoreUnavailableError):
        store_with(handler).check()


def test_a_collection_deleted_outside_is_recreated_on_next_use() -> None:
    chroma = FakeChroma()
    responses = iter([httpx.Response(404, json={"error": "NotFoundError"})])
    chroma.responses["delete"] = lambda body: next(responses, httpx.Response(200, json={}))
    store = store_with(chroma)

    with pytest.raises(VectorStoreUnavailableError):
        store.delete_document(uuid.uuid4())
    store.delete_document(uuid.uuid4())

    assert sum(1 for _, path, _ in chroma.requests if path == COLLECTIONS) == 2


def test_listing_pages_through_the_collection() -> None:
    chroma = FakeChroma()
    pages = iter([
        {"ids": [f"v{i}" for i in range(1000)], "metadatas": [{"document_id": "d"}] * 1000},
        {"ids": ["last"], "metadatas": [None]},
    ])
    chroma.responses["get"] = lambda body: httpx.Response(200, json=next(pages))

    listed = store_with(chroma).iter_vector_ids()

    assert len(listed) == 1001 and listed[-1] == ("last", {})
    assert [body["offset"] for _, body in chroma.operations()] == [0, 1000]
