"""Consistency between PostgreSQL (authoritative) and the vector store.

Retrieval never depends on the two agreeing: every vector hit is resolved
in PostgreSQL and dropped unless it matches a chunk of a ready document of
the current model. Disagreements cost recall, not security. This module
finds and repairs them (``python -m scripts.ingestion check-index``):

* **Missing**: a chunk of a ready, current document without its vector
  (a vector deletion outside the application, a lost Chroma volume). The
  document is queued again and re-indexed.
* **Mismatched**: a vector whose metadata names another document or
  another content hash than PostgreSQL. Deleted; its document re-indexed.
* **Orphaned**: a vector for no current chunk (document deleted while its
  vector deletion failed, a crash between storing vectors and finishing).
  Deleted.
* **Outdated**: ready documents indexed with another embedding model.
  Queued again (``IngestionService.requeue_outdated``).

Vectors of documents that are queued or being processed, or whose failure
will be retried, are left alone: their worker replaces all of a document's
vectors when it runs. The document states are read again just before
anything is deleted, so a document a worker claimed in the meantime is not
touched.
"""

import logging
import uuid
from dataclasses import dataclass, field

from sqlalchemy import and_, func, select

from app.db.models import TRANSIENT_ERROR_CODES, DocumentChunk, DocumentSource, IngestionStatus
from app.db.session import Database
from app.services.ingestion import IngestionService

log = logging.getLogger("aegisrag.indexing")


@dataclass
class IndexReport:
    model_id: str
    current_chunks: int = 0
    stored_vectors: int = 0
    missing_vectors: int = 0
    mismatched_vectors: int = 0
    orphaned_vectors: int = 0
    outdated_documents: int = 0
    documents_to_reindex: set[uuid.UUID] = field(default_factory=set)
    vectors_deleted: int = 0
    documents_requeued: int = 0
    repaired: bool = False

    @property
    def consistent(self) -> bool:
        return not (self.missing_vectors or self.mismatched_vectors or self.orphaned_vectors or self.outdated_documents)


def check_index(database: Database, ingestion: IngestionService, *, repair: bool) -> IndexReport:
    indexer = ingestion.indexer
    if indexer is None:
        raise ValueError("indexing is not configured (AEGIS_OLLAMA_BASE_URL and AEGIS_CHROMA_URL)")
    model_id = indexer.model_id
    report = IndexReport(model_id=model_id)

    # Vector store first: anything written after this snapshot is not judged.
    stored = indexer.store.iter_vector_ids()
    report.stored_vectors = len(stored)

    with database.session() as session, session.begin():
        expected = {
            str(chunk_id): (document_id, sha256)
            for chunk_id, document_id, sha256 in session.execute(
                select(DocumentChunk.id, DocumentChunk.document_id, DocumentChunk.content_sha256)
                .join(DocumentSource, DocumentSource.document_id == DocumentChunk.document_id)
                .where(DocumentSource.status == IngestionStatus.READY, DocumentSource.embedding_model == model_id)
            )
        }
        report.outdated_documents = session.scalar(
            select(func.count()).where(
                DocumentSource.status == IngestionStatus.READY,
                DocumentSource.embedding_model.is_distinct_from(model_id),
            )
        ) or 0
    report.current_chunks = len(expected)

    seen: set[str] = set()
    to_delete: dict[str, uuid.UUID | None] = {}  # vector ID -> document it claims to belong to
    for vector_id, metadata in stored:
        seen.add(vector_id)
        claimed = _uuid_or_none(metadata.get("document_id"))
        if vector_id in expected:
            document_id, sha256 = expected[vector_id]
            if claimed != document_id or metadata.get("content_sha256") != sha256:
                report.mismatched_vectors += 1
                report.documents_to_reindex.add(document_id)
                to_delete[vector_id] = claimed
        else:
            report.orphaned_vectors += 1
            to_delete[vector_id] = claimed
    for vector_id, (document_id, _) in expected.items():
        if vector_id not in seen:
            report.missing_vectors += 1
            report.documents_to_reindex.add(document_id)

    if repair:
        deletable = _safe_to_delete(database, ingestion, to_delete)
        indexer.store.delete_vectors(deletable)
        report.vectors_deleted = len(deletable)
        report.documents_requeued = ingestion.requeue_documents(database, report.documents_to_reindex)
        report.documents_requeued += ingestion.requeue_outdated(database)
        report.repaired = True

    log.info(
        "index_check_completed",
        extra={
            "current_chunks": report.current_chunks,
            "stored_vectors": report.stored_vectors,
            "missing_vectors": report.missing_vectors,
            "mismatched_vectors": report.mismatched_vectors,
            "orphaned_vectors": report.orphaned_vectors,
            "outdated_documents": report.outdated_documents,
            "vectors_deleted": report.vectors_deleted,
            "documents_requeued": report.documents_requeued,
        },
    )
    return report


def _safe_to_delete(
    database: Database, ingestion: IngestionService, candidates: dict[str, uuid.UUID | None]
) -> list[str]:
    """Drop candidates whose document a worker will (re)index anyway."""
    claimed = {document_id for document_id in candidates.values() if document_id is not None}
    if not claimed:
        return list(candidates)
    with database.session() as session, session.begin():
        busy = set(
            session.scalars(
                select(DocumentSource.document_id).where(
                    DocumentSource.document_id.in_(sorted(claimed)),
                    DocumentSource.status.in_([IngestionStatus.PENDING, IngestionStatus.PROCESSING])
                    | and_(
                        DocumentSource.status == IngestionStatus.FAILED,
                        DocumentSource.error_code.in_(sorted(TRANSIENT_ERROR_CODES)),
                        DocumentSource.attempts < ingestion.max_attempts,
                    ),
                )
            )
        )
    return [vector_id for vector_id, document_id in candidates.items() if document_id not in busy]


def _uuid_or_none(value: object) -> uuid.UUID | None:
    if not isinstance(value, str):
        return None
    try:
        return uuid.UUID(value)
    except ValueError:
        return None
