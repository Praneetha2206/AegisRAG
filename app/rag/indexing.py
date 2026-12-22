"""Indexing: chunks -> embeddings -> vector store.

``Indexer.index`` makes the vector store hold exactly the given chunks of a
document, or raises:

1. Embed every chunk first. If that fails nothing in the store changes.
2. Delete the document's existing vectors (chunk IDs can change when the
   text or the chunk settings change, so upserting alone could leave stale
   vectors behind), then upsert the new ones. Vector IDs are the
   ``document_chunks`` IDs, so repeating the call is harmless (idempotent).
3. Read back the document's vector IDs and compare them with the expected
   set. Only if they match does the caller mark the document ready.

The document is not searchable while this runs, because only ``ready``
documents are, and it is in ``processing``.
"""

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from app.rag.embeddings import Embedder
from app.rag.vector_store import VectorRecord, VectorStore, VectorStoreUnavailableError

log = logging.getLogger("aegisrag.indexing")


@dataclass(frozen=True, slots=True)
class IndexableChunk:
    chunk_id: uuid.UUID
    chunk_index: int
    text: str
    page_start: int | None
    page_end: int | None
    content_sha256: str


class Indexer:
    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        if embedder.model_id != store.model_id:
            raise ValueError("the vector store belongs to another embedding model")
        self.embedder = embedder
        self.store = store

    @property
    def model_id(self) -> str:
        return self.embedder.model_id

    def index(self, document_id: uuid.UUID, chunks: Sequence[IndexableChunk]) -> None:
        vectors = self.embedder.embed_documents([chunk.text for chunk in chunks])
        records = [
            VectorRecord(
                chunk_id=chunk.chunk_id,
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                content_sha256=chunk.content_sha256,
                embedding=vector,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self.store.delete_document(document_id)
        self.store.upsert(records)
        stored = self.store.vector_ids_of(document_id)
        expected = {str(chunk.chunk_id) for chunk in chunks}
        if stored != expected:
            log.error(
                "index_verification_failed",
                extra={"document_id": str(document_id), "expected": len(expected), "found": len(stored)},
            )
            raise VectorStoreUnavailableError("verification_failed")

    def remove(self, document_id: uuid.UUID) -> None:
        self.store.delete_document(document_id)

    def close(self) -> None:
        self.embedder.close()
        self.store.close()
