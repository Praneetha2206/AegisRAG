"""ChromaVectorStore against a real Chroma server (docker compose chroma-test).

Each test uses its own collection (unique prefix under ``aegistest``) and
drops it afterwards.
"""

import math
import uuid
from collections.abc import Iterator

import pytest

from app.rag.vector_store import (
    ChromaVectorStore,
    IncompatibleCollectionError,
    VectorRecord,
    VectorStoreResponseError,
    VectorStoreUnavailableError,
)
from tests.conftest import TEST_CHROMA_URL
from tests.support import TEST_COLLECTION_PREFIX

pytestmark = pytest.mark.chroma

DIMS = 3


def make_store(model_id: str, prefix: str, dimensions: int = DIMS) -> ChromaVectorStore:
    assert TEST_CHROMA_URL is not None
    return ChromaVectorStore(TEST_CHROMA_URL, model_id=model_id, dimensions=dimensions, collection_prefix=prefix)


@pytest.fixture
def prefix() -> str:
    return f"{TEST_COLLECTION_PREFIX}_{uuid.uuid4().hex[:10]}"


@pytest.fixture
def store(prefix: str) -> Iterator[ChromaVectorStore]:
    store = make_store("test/model-a/3", prefix)
    try:
        yield store
    finally:
        store.drop_collection()
        store.close()


def unit(*values: float) -> list[float]:
    length = math.sqrt(sum(v * v for v in values))
    return [v / length for v in values]


def records(document_id: uuid.UUID, vectors: list[list[float]]) -> list[VectorRecord]:
    return [
        VectorRecord(uuid.uuid5(document_id, str(i)), document_id, i, None, None, f"{i:064x}", vector)
        for i, vector in enumerate(vectors)
    ]


def test_upsert_query_and_filter(store: ChromaVectorStore) -> None:
    mine, other = uuid.uuid4(), uuid.uuid4()
    store.upsert(records(mine, [unit(1, 0, 0), unit(0, 1, 0)]))
    store.upsert(records(other, [unit(1, 0.01, 0)]))

    hits = store.query(unit(1, 0, 0), [mine], 10)

    assert [h.vector_id for h in hits] == [str(uuid.uuid5(mine, "0")), str(uuid.uuid5(mine, "1"))]
    assert hits[0].distance == pytest.approx(0, abs=1e-6)  # cosine distance
    assert hits[1].distance == pytest.approx(1, abs=1e-6)
    assert {h.metadata["document_id"] for h in hits} == {str(mine)}  # filter honoured
    assert hits[0].metadata["chunk_index"] == 0 and "page_start" not in hits[0].metadata


def test_no_text_is_stored(store: ChromaVectorStore) -> None:
    document_id = uuid.uuid4()
    store.upsert(records(document_id, [unit(1, 0, 0)]))
    body = store._collection_call("get", {"include": ["documents", "metadatas"]})
    assert body["documents"] == [None]
    assert set(body["metadatas"][0]) == {"document_id", "chunk_index", "content_sha256", "schema"}


def test_upsert_is_idempotent_and_replaces(store: ChromaVectorStore) -> None:
    document_id = uuid.uuid4()
    store.upsert(records(document_id, [unit(1, 0, 0), unit(0, 1, 0)]))
    store.upsert(records(document_id, [unit(0, 0, 1), unit(0, 1, 0)]))

    assert store.count() == 2
    [hit] = store.query(unit(0, 0, 1), [document_id], 1)
    assert hit.vector_id == str(uuid.uuid5(document_id, "0")) and hit.distance == pytest.approx(0, abs=1e-6)


def test_delete_document_removes_only_its_vectors(store: ChromaVectorStore) -> None:
    gone, kept = uuid.uuid4(), uuid.uuid4()
    store.upsert(records(gone, [unit(1, 0, 0), unit(0, 1, 0)]))
    store.upsert(records(kept, [unit(1, 0, 0)]))

    store.delete_document(gone)
    store.delete_document(uuid.uuid4())  # nothing to delete: no error

    assert store.vector_ids_of(gone) == set()
    assert store.vector_ids_of(kept) == {str(uuid.uuid5(kept, "0"))}
    assert [vid for vid, _ in store.iter_vector_ids()] == [str(uuid.uuid5(kept, "0"))]


def test_delete_vectors_by_id(store: ChromaVectorStore) -> None:
    document_id = uuid.uuid4()
    store.upsert(records(document_id, [unit(1, 0, 0), unit(0, 1, 0)]))
    store.delete_vectors([str(uuid.uuid5(document_id, "0")), "not-there"])
    assert store.vector_ids_of(document_id) == {str(uuid.uuid5(document_id, "1"))}


def test_large_filters_are_split(prefix: str) -> None:
    store = ChromaVectorStore(
        TEST_CHROMA_URL or "", model_id="test/model-a/3", dimensions=DIMS, collection_prefix=prefix, filter_batch_size=2
    )
    try:
        documents = [uuid.uuid4() for _ in range(5)]
        for i, document_id in enumerate(documents):
            store.upsert(records(document_id, [unit(1, i / 10, 0)]))
        hits = store.query(unit(1, 0, 0), documents, 3)
        assert [h.metadata["document_id"] for h in hits] == [str(d) for d in documents[:3]]
    finally:
        store.drop_collection()
        store.close()


def test_another_model_gets_another_collection(store: ChromaVectorStore, prefix: str) -> None:
    document_id = uuid.uuid4()
    store.upsert(records(document_id, [unit(1, 0, 0)]))
    other = make_store("test/model-b/3", prefix)
    try:
        assert other.collection_name != store.collection_name
        assert other.query(unit(1, 0, 0), [document_id], 5) == []
    finally:
        other.drop_collection()
        other.close()


def test_a_collection_of_another_embedding_space_is_refused(store: ChromaVectorStore) -> None:
    store.upsert(records(uuid.uuid4(), [unit(1, 0, 0)]))
    # Same name, different dimensions (as after a configuration mistake).
    impostor = ChromaVectorStore(
        TEST_CHROMA_URL or "", model_id="test/model-a/3", dimensions=4, collection_prefix="unused"
    )
    impostor.collection_name = store.collection_name
    try:
        with pytest.raises(IncompatibleCollectionError):
            impostor.upsert(records(uuid.uuid4(), [unit(1, 0, 0, 0)]))
    finally:
        impostor.close()


def test_wrong_dimensions_are_refused_by_the_server(store: ChromaVectorStore) -> None:
    store.upsert(records(uuid.uuid4(), [unit(1, 0, 0)]))
    store._dimensions = 2  # bypass the client-side check
    with pytest.raises(VectorStoreResponseError):
        store.upsert(records(uuid.uuid4(), [unit(1, 0)]))


def test_dropped_collection_is_recreated(store: ChromaVectorStore) -> None:
    document_id = uuid.uuid4()
    store.upsert(records(document_id, [unit(1, 0, 0)]))
    collection_id = store._collection_id
    store._request("DELETE", f"{store._collections_path}/{store.collection_name}")  # outside deletion

    with pytest.raises(VectorStoreUnavailableError):
        store.query(unit(1, 0, 0), [document_id], 1)
    assert store.query(unit(1, 0, 0), [document_id], 1) == []
    assert store._collection_id not in (None, collection_id)


def test_check_and_unreachable_server() -> None:
    up = make_store("test/model-a/3", "unused")
    down = ChromaVectorStore("http://127.0.0.1:9", model_id="m", dimensions=3, collection_prefix="unused", timeout=1)
    try:
        up.check()
        with pytest.raises(VectorStoreUnavailableError):
            down.check()
    finally:
        up.close()
        down.close()
