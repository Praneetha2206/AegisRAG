"""Vector storage for chunk embeddings.

``VectorStore`` is the interface; ``ChromaVectorStore`` implements it with
ChromaDB's v2 REST API over ``httpx`` (the official client imports gRPC,
which the development machine's application control policy blocks).

What is stored, per chunk (the vector ID is the ``document_chunks.id``):

* the embedding;
* ``document_id``, ``chunk_index``, ``page_start`` / ``page_end`` (when the
  format has pages) and ``content_sha256`` of the chunk text.

What is **not** stored: chunk text, titles, filenames, owners or any access
information. The vector store is a search index, never a source of content
or of authorisation. Everything it returns is treated as untrusted hints:
callers resolve chunk IDs in PostgreSQL, take the document ID from there,
compare the content hash, and check access before using anything.

Collections: one per embedding space. The name is the configured prefix
plus a hash of the embedder's ``model_id``, and the collection's metadata
records the model ID and dimensions. An existing collection whose metadata
or distance function does not match is refused
(``IncompatibleCollectionError``), so vectors of different models are
never mixed or compared. Changing the model therefore selects a new, empty
collection; documents are re-indexed into it.

Chroma 1.x has no authentication of its own. The server must only be
reachable on a private network (see the deployment documentation).
"""

import hashlib
import logging
import math
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.core.config import Settings

log = logging.getLogger("aegisrag.vector_store")

SCHEMA_VERSION = 1
DISTANCE_FUNCTION = "cosine"
UPSERT_BATCH_SIZE = 256
LIST_PAGE_SIZE = 1_000


class VectorStoreError(Exception):
    """Base class; ``reason`` is a fixed code, safe to log."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class VectorStoreUnavailableError(VectorStoreError):
    """Temporary: the server cannot be reached or failed. Retry later."""


class VectorStoreResponseError(VectorStoreError):
    """The server refused the request or answered something unusable."""


class IncompatibleCollectionError(VectorStoreError):
    """The collection exists but belongs to another embedding space."""


@dataclass(frozen=True, slots=True)
class VectorRecord:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    page_start: int | None
    page_end: int | None
    content_sha256: str
    embedding: Sequence[float]

    def metadata(self) -> dict[str, str | int]:
        values: dict[str, str | int] = {
            "document_id": str(self.document_id),
            "chunk_index": self.chunk_index,
            "content_sha256": self.content_sha256,
            "schema": SCHEMA_VERSION,
        }
        # Chroma metadata has no null; absent means "no pages".
        if self.page_start is not None and self.page_end is not None:
            values["page_start"] = self.page_start
            values["page_end"] = self.page_end
        return values


@dataclass(frozen=True, slots=True)
class VectorHit:
    """One search result, exactly as the store returned it: untrusted."""

    vector_id: str
    distance: float
    metadata: dict[str, Any]


class VectorStore(Protocol):
    @property
    def model_id(self) -> str: ...

    def upsert(self, records: Sequence[VectorRecord]) -> None: ...

    def delete_document(self, document_id: uuid.UUID) -> None: ...

    def delete_vectors(self, vector_ids: Sequence[str]) -> None: ...

    def query(
        self, embedding: Sequence[float], document_ids: Sequence[uuid.UUID], n_results: int
    ) -> list[VectorHit]: ...

    def vector_ids_of(self, document_id: uuid.UUID) -> set[str]: ...

    def iter_vector_ids(self) -> list[tuple[str, dict[str, Any]]]: ...

    def check(self) -> None: ...

    def close(self) -> None: ...


def collection_name(prefix: str, model_id: str) -> str:
    return f"{prefix}_{hashlib.sha256(model_id.encode('utf-8')).hexdigest()[:16]}"


class ChromaVectorStore:
    def __init__(
        self,
        base_url: str,
        *,
        model_id: str,
        dimensions: int,
        collection_prefix: str,
        tenant: str = "default_tenant",
        database: str = "default_database",
        timeout: float = 15,
        filter_batch_size: int = 500,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._model_id = model_id
        self._dimensions = dimensions
        self.collection_name = collection_name(collection_prefix, model_id)
        self._collections_path = f"/api/v2/tenants/{tenant}/databases/{database}/collections"
        self._filter_batch_size = filter_batch_size
        self._client = httpx.Client(
            base_url=base_url,
            transport=transport,
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
            headers={"Accept": "application/json"},
        )
        self._collection_id: str | None = None
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings, *, model_id: str) -> "ChromaVectorStore":
        if settings.chroma_url is None:
            raise ValueError("chroma_url is not configured")
        return cls(
            settings.chroma_url,
            model_id=model_id,
            dimensions=settings.embedding_dimensions,
            collection_prefix=settings.chroma_collection_prefix,
            tenant=settings.chroma_tenant,
            database=settings.chroma_database,
            timeout=settings.chroma_timeout_seconds,
            filter_batch_size=settings.retrieval_filter_batch_size,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    # --- Writing ---------------------------------------------------------------------------

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        """Insert or replace vectors by chunk ID (idempotent)."""
        for record in records:
            if len(record.embedding) != self._dimensions:
                raise VectorStoreResponseError("wrong_dimensions")
            if not all(math.isfinite(value) for value in record.embedding):
                raise VectorStoreResponseError("not_finite")
        for start in range(0, len(records), UPSERT_BATCH_SIZE):
            batch = records[start : start + UPSERT_BATCH_SIZE]
            self._collection_call(
                "upsert",
                {
                    "ids": [str(record.chunk_id) for record in batch],
                    "embeddings": [list(record.embedding) for record in batch],
                    "metadatas": [record.metadata() for record in batch],
                },
            )

    def delete_document(self, document_id: uuid.UUID) -> None:
        """Remove every vector of a document (no error if there are none)."""
        self._collection_call("delete", {"where": {"document_id": str(document_id)}})

    def delete_vectors(self, vector_ids: Sequence[str]) -> None:
        for start in range(0, len(vector_ids), UPSERT_BATCH_SIZE):
            self._collection_call("delete", {"ids": list(vector_ids[start : start + UPSERT_BATCH_SIZE])})

    # --- Reading ---------------------------------------------------------------------------

    def query(
        self, embedding: Sequence[float], document_ids: Sequence[uuid.UUID], n_results: int
    ) -> list[VectorHit]:
        """Nearest vectors among ``document_ids`` only, closest first.

        The filter narrows the search; it is not an access check (callers
        re-check every hit in PostgreSQL). No IDs means no search at all.
        Large ID sets are split into several queries and merged.
        """
        ids = [str(document_id) for document_id in dict.fromkeys(document_ids)]
        if not ids or n_results < 1:
            return []
        if len(embedding) != self._dimensions:
            raise VectorStoreResponseError("wrong_dimensions")
        hits: list[VectorHit] = []
        for start in range(0, len(ids), self._filter_batch_size):
            batch = ids[start : start + self._filter_batch_size]
            body = self._collection_call(
                "query",
                {
                    "query_embeddings": [list(embedding)],
                    "n_results": n_results,
                    "where": {"document_id": {"$in": batch}},
                    "include": ["metadatas", "distances"],
                },
            )
            hits.extend(_parse_query(body))
        hits.sort(key=lambda hit: hit.distance)
        return hits[:n_results]

    def vector_ids_of(self, document_id: uuid.UUID) -> set[str]:
        body = self._collection_call(
            "get", {"where": {"document_id": str(document_id)}, "include": []}
        )
        return set(_string_list(body.get("ids")))

    def iter_vector_ids(self) -> list[tuple[str, dict[str, Any]]]:
        """Every (vector ID, metadata) in the collection (for consistency checks)."""
        found: list[tuple[str, dict[str, Any]]] = []
        offset = 0
        while True:
            body = self._collection_call(
                "get", {"limit": LIST_PAGE_SIZE, "offset": offset, "include": ["metadatas"]}
            )
            ids = _string_list(body.get("ids"))
            metadatas = body.get("metadatas") or [None] * len(ids)
            if not isinstance(metadatas, list) or len(metadatas) != len(ids):
                raise VectorStoreResponseError("invalid_response")
            found.extend((vid, meta if isinstance(meta, dict) else {}) for vid, meta in zip(ids, metadatas))
            if len(ids) < LIST_PAGE_SIZE:
                return found
            offset += LIST_PAGE_SIZE

    def count(self) -> int:
        body = self._request("GET", f"{self._collections_path}/{self._resolve()}/count")
        if isinstance(body, bool) or not isinstance(body, int):
            raise VectorStoreResponseError("invalid_response")
        return body

    def check(self) -> None:
        """Readiness: the server answers. Does not create the collection."""
        self._request("GET", "/api/v2/heartbeat")

    def drop_collection(self) -> None:
        """Delete this model's collection (tests and full re-index only)."""
        with self._lock:
            self._collection_id = None
        try:
            self._request("DELETE", f"{self._collections_path}/{self.collection_name}")
        except VectorStoreResponseError as error:
            if error.reason != "not_found":
                raise

    def close(self) -> None:
        self._client.close()

    # --- Internals -------------------------------------------------------------------------

    def _resolve(self) -> str:
        """The collection's ID, created on first use, checked for compatibility."""
        if self._collection_id is not None:
            return self._collection_id
        with self._lock:
            if self._collection_id is None:
                body = self._request(
                    "POST",
                    self._collections_path,
                    {
                        "name": self.collection_name,
                        "get_or_create": True,
                        "metadata": {
                            "hnsw:space": DISTANCE_FUNCTION,
                            "aegisrag_model_id": self._model_id,
                            "aegisrag_dimensions": self._dimensions,
                            "aegisrag_schema": SCHEMA_VERSION,
                        },
                    },
                )
                self._collection_id = self._check_compatible(body)
            return self._collection_id

    def _check_compatible(self, body: Any) -> str:
        if not isinstance(body, dict) or not isinstance(body.get("id"), str):
            raise VectorStoreResponseError("invalid_response")
        metadata = body.get("metadata") or {}
        space = ((body.get("configuration_json") or {}).get("hnsw") or {}).get("space")
        if (
            metadata.get("aegisrag_model_id") != self._model_id
            or metadata.get("aegisrag_dimensions") != self._dimensions
            or space != DISTANCE_FUNCTION
        ):
            log.error("vector_collection_incompatible", extra={"collection": self.collection_name})
            raise IncompatibleCollectionError("collection_incompatible")
        return body["id"]

    def _collection_call(self, operation: str, payload: dict[str, Any]) -> dict[str, Any]:
        collection_id = self._resolve()
        try:
            body = self._request("POST", f"{self._collections_path}/{collection_id}/{operation}", payload)
        except VectorStoreResponseError as error:
            if error.reason == "not_found":
                # Deleted outside the application: resolve (recreate) next time.
                with self._lock:
                    self._collection_id = None
                raise VectorStoreUnavailableError("collection_missing") from None
            raise
        if not isinstance(body, dict):
            raise VectorStoreResponseError("invalid_response")
        return body

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        try:
            response = self._client.request(method, path, json=payload)
        except httpx.TimeoutException:
            raise VectorStoreUnavailableError("timeout") from None
        except httpx.TransportError:
            raise VectorStoreUnavailableError("connection_failed") from None
        status = response.status_code
        if status >= 500 or status == 429:
            raise VectorStoreUnavailableError("server_error")
        if status == 404:
            raise VectorStoreResponseError("not_found")
        if status != 200:
            # The body may name values from the request; only the status is kept.
            log.warning("vector_store_request_rejected", extra={"status_code": status})
            raise VectorStoreResponseError("request_rejected")
        try:
            return response.json()
        except ValueError:
            raise VectorStoreResponseError("invalid_response") from None


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise VectorStoreResponseError("invalid_response")
    return value


def _parse_query(body: dict[str, Any]) -> list[VectorHit]:
    """Shape-check a query response (one query embedding)."""
    try:
        ids, distances = body["ids"], body["distances"]
        metadatas = body.get("metadatas")
        if not (isinstance(ids, list) and len(ids) == 1 and isinstance(distances, list) and len(distances) == 1):
            raise VectorStoreResponseError("invalid_response")
        row_ids, row_distances = _string_list(ids[0]), distances[0]
        row_metadatas = metadatas[0] if isinstance(metadatas, list) and metadatas else [None] * len(row_ids)
        if not (isinstance(row_distances, list) and len(row_distances) == len(row_ids) == len(row_metadatas)):
            raise VectorStoreResponseError("invalid_response")
    except (KeyError, TypeError):
        raise VectorStoreResponseError("invalid_response") from None
    hits = []
    for vector_id, distance, metadata in zip(row_ids, row_distances, row_metadatas):
        if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not math.isfinite(distance):
            raise VectorStoreResponseError("invalid_response")
        hits.append(VectorHit(vector_id, float(distance), metadata if isinstance(metadata, dict) else {}))
    return hits
