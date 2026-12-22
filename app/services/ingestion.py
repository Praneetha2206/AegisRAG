"""Document ingestion: upload, processing lifecycle, content access, clean-up.

Upload (``IngestionService.upload``)
    1. The caller needs ``documents:create``; the uploader becomes the
       owner. Owner and permissions never come from the request.
    2. The file is validated before anything is stored
       (``app.rag.formats``): filename, extension, media type, signature,
       structure, size; its SHA-256 is computed.
    3. In one transaction, holding a lock on (owner, content hash): refuse a
       duplicate of one of the owner's own uploads, store the file, insert
       the document and its ``document_sources`` row (status ``pending``).
       If anything fails, the stored file is removed again, so a failed
       upload leaves neither a row nor a file. PostgreSQL ends the
       transaction if it stays open longer than
       ``upload_transaction_timeout_seconds``: a stored file older than that
       is either referenced by a committed row or can never be, which is
       what makes the orphan clean-up safe.

Processing (``process``), run by the worker (``scripts/worker.py``) or, in
development, as a background task after the upload:
    1. **Claim**: one atomic ``UPDATE`` moves a document to ``processing``
       with a new random token: a ``pending`` one, one whose claim has
       outlived the lease, or a ``failed`` one whose failure was temporary
       (embedding or vector store unavailable), after a delay and up to
       ``indexing_max_attempts``. Concurrent callers cannot both claim it.
    2. **Work**, without holding locks: read the file, extract, preprocess,
       chunk (``app.rag``) and, when an indexer is configured, embed the
       chunks and store their vectors (``app.rag.indexing``), verified by
       reading the stored IDs back.
    3. **Finish**: in one transaction, and only if the token still matches,
       replace the chunks and set ``ready`` with the embedding model, or set
       ``failed`` with an error code. A worker whose claim was taken over, or
       whose document was deleted meanwhile, changes nothing in PostgreSQL;
       vectors it wrote for a deleted document are removed.

Source of truth: PostgreSQL. Vectors are derived data. Every disagreement
between the two (a crash after storing vectors, a failed vector deletion)
leaves vectors that retrieval ignores, because it resolves every hit in
PostgreSQL; ``app.services.index_maintenance`` finds and repairs them.

Content and chunks are only read after the PostgreSQL access check of
``app.services.document_access``.
"""

import hashlib
import logging
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import timedelta
from typing import BinaryIO

from sqlalchemy import and_, delete, func, insert, or_, select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, attributes

from app.core.config import Settings
from app.core.storage import DocumentStorage, ObjectNotFoundError, StorageError, check_storage_key
from app.db.models import (
    TRANSIENT_ERROR_CODES,
    Document,
    DocumentChunk,
    DocumentSource,
    FileFormat,
    IngestionErrorCode,
    IngestionStatus,
)
from app.db.session import Database
from app.rag.chunking import chunk_id, chunk_text
from app.rag.embeddings import EmbeddingResponseError, EmbeddingUnavailableError
from app.rag.extraction import ExtractionError, ExtractionLimits, extract_text
from app.rag.formats import (
    MEDIA_TYPES,
    FileTooLargeError,
    UnsupportedFileTypeError,
    UploadValidationError,
    validate_upload,
)
from app.rag.indexing import IndexableChunk, Indexer
from app.rag.preprocessing import has_meaningful_text, prepare
from app.rag.vector_store import VectorStoreError
from app.security.permissions import AccessLevel, Permission
from app.security.principal import Principal
from app.services import documents as document_service
from app.services.document_access import require_level
from app.services.documents import DocumentView
from app.services.exceptions import (
    ConflictError,
    InvalidRequestError,
    NotFoundError,
    PayloadTooLargeError,
    PermissionDeniedError,
    ServiceError,
    ServiceUnavailableError,
    UnsupportedMediaTypeError,
)

security_log = logging.getLogger("aegisrag.security")
ingestion_log = logging.getLogger("aegisrag.ingestion")

DEFAULT_TITLE = "Untitled document"
# PostgreSQL: transaction_timeout ended the transaction.
TRANSACTION_TIMEOUT_SQLSTATE = "25P04"
MAX_TITLE_LENGTH = 255

# Public explanations of processing failures, shown to users with access.
ERROR_MESSAGES: dict[IngestionErrorCode, str] = {
    IngestionErrorCode.CONTENT_MISSING: "The stored file could not be found.",
    IngestionErrorCode.CORRUPTED: "The file is damaged or not a valid document.",
    IngestionErrorCode.ENCRYPTED: "Password-protected documents are not supported.",
    IngestionErrorCode.NO_TEXT: "No text could be extracted (for example, a scanned document).",
    IngestionErrorCode.TOO_MANY_PAGES: "The document has more pages than allowed.",
    IngestionErrorCode.TEXT_TOO_LONG: "The document contains more text than allowed.",
    IngestionErrorCode.RESOURCE_LIMIT: "The document exceeds processing resource limits.",
    IngestionErrorCode.INVALID_ENCODING: "The text is not valid UTF-8.",
    IngestionErrorCode.INTERNAL_ERROR: "Processing failed unexpectedly; it can be retried.",
    IngestionErrorCode.EMBEDDING_UNAVAILABLE: "The embedding service was unavailable; it is retried automatically.",
    IngestionErrorCode.EMBEDDING_FAILED: "The text could not be embedded for search.",
    IngestionErrorCode.INDEX_UNAVAILABLE: "The search index was unavailable; it is retried automatically.",
}


# --- Errors ----------------------------------------------------------------------------------


class DuplicateDocumentError(ConflictError):
    code = "duplicate_document"

    def __init__(self) -> None:
        super().__init__("You have already uploaded this file.")


class DocumentHasNoFileError(NotFoundError):
    code = "document_file_not_found"

    def __init__(self) -> None:
        super().__init__("This document has no uploaded file.")


class DocumentNotReadyError(ConflictError):
    code = "document_not_ready"

    def __init__(self) -> None:
        super().__init__("The document has not been processed successfully.")


class UploadTimedOutError(ServiceUnavailableError):
    code = "upload_timed_out"

    def __init__(self) -> None:
        super().__init__("The upload took too long to complete; please try again.")


class StorageUnavailableError(ServiceUnavailableError):
    code = "storage_unavailable"

    def __init__(self) -> None:
        super().__init__("File storage is temporarily unavailable.")


# --- Results -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StoredContent:
    stream: BinaryIO
    filename: str
    media_type: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ChunkPage:
    items: list[DocumentChunk]
    total: int


@dataclass(frozen=True, slots=True)
class ProcessingOutcome:
    document_id: uuid.UUID
    status: IngestionStatus | None  # None: the claim was lost (superseded)
    error_code: IngestionErrorCode | None = None


@dataclass(frozen=True, slots=True)
class _Prepared:
    rows: list[dict[str, object]]
    page_count: int | None
    character_count: int


# --- Service ---------------------------------------------------------------------------------


class IngestionService:
    def __init__(self, storage: DocumentStorage, settings: Settings, indexer: Indexer | None = None) -> None:
        self.storage = storage
        # None: text-only mode (no vectors; documents are never searchable).
        self.indexer = indexer
        self.max_attempts = settings.indexing_max_attempts
        self.retry_delay = timedelta(seconds=settings.indexing_retry_delay_seconds)
        self.max_upload_bytes = settings.max_upload_bytes
        self.lease = timedelta(seconds=settings.ingestion_lease_seconds)
        self.upload_transaction_timeout_ms = settings.upload_transaction_timeout_seconds * 1000
        self.limits = ExtractionLimits(
            max_pages=settings.pdf_max_pages,
            max_chars=settings.extracted_text_max_chars,
            docx_max_uncompressed_bytes=settings.docx_max_uncompressed_bytes,
            time_limit_seconds=settings.extraction_timeout_seconds,
        )
        self.chunk_size = settings.chunk_size_chars
        self.chunk_overlap = settings.chunk_overlap_chars

    # --- Upload --------------------------------------------------------------------------

    def upload(
        self,
        session: Session,
        actor: Principal,
        source: BinaryIO,
        *,
        filename: str | None,
        media_type: str | None,
        title: str | None,
    ) -> DocumentView:
        if not actor.has(Permission.DOCUMENTS_CREATE):
            raise PermissionDeniedError("You do not have permission to perform this action.")
        try:
            validated = validate_upload(
                source,
                filename=filename,
                media_type=media_type,
                max_bytes=self.max_upload_bytes,
                docx_max_uncompressed_bytes=self.limits.docx_max_uncompressed_bytes,
            )
        except UploadValidationError as error:
            _log_rejected(actor, error.code)
            raise _service_error(error) from None
        document_title = _title_for(title, validated.filename)

        stored_key: str | None = None
        try:
            with session.begin():
                # Server-side limit on this transaction (PostgreSQL 17+); see
                # remove_orphaned_files. SET LOCAL takes no parameters.
                session.execute(
                    text("SELECT set_config('transaction_timeout', :value, true)"),
                    {"value": f"{self.upload_transaction_timeout_ms}ms"},
                )
                session.execute(
                    text("SELECT pg_advisory_xact_lock(:key)"),
                    {"key": _upload_lock_key(actor.user_id, validated.sha256)},
                )
                if self._owner_has_content(session, actor.user_id, validated.sha256):
                    _log_rejected(actor, DuplicateDocumentError.code)
                    raise DuplicateDocumentError()
                stored = self._store(source)
                stored_key = stored.key
                if stored.sha256 != validated.sha256 or stored.size_bytes != validated.size_bytes:
                    # The file changed between validation and storage.
                    raise InvalidRequestError("The upload changed while it was stored.", code="upload_changed")
                document = Document(owner_id=actor.user_id, title=document_title)
                session.add(document)
                session.flush()
                record = DocumentSource(
                    document_id=document.id,
                    storage_key=stored.key,
                    original_filename=validated.filename,
                    file_format=validated.file_format,
                    size_bytes=stored.size_bytes,
                    content_sha256=stored.sha256,
                    uploaded_by_id=actor.user_id,
                    status=IngestionStatus.PENDING,
                    attempts=0,
                )
                session.add(record)
                session.flush()
                attributes.set_committed_value(document, "source", record)
        except BaseException as error:
            if stored_key is not None:
                self._delete_quietly(stored_key, reason="upload_failed")
            if isinstance(error, DBAPIError) and getattr(error.orig, "sqlstate", None) == TRANSACTION_TIMEOUT_SQLSTATE:
                ingestion_log.warning("upload_transaction_timed_out", extra={"actor_id": str(actor.user_id)})
                raise UploadTimedOutError() from None
            raise

        security_log.info(
            "document_uploaded",
            extra={
                "actor_id": str(actor.user_id),
                "document_id": str(document.id),
                "file_format": validated.file_format.value,
                "size_bytes": validated.size_bytes,
            },
        )
        return DocumentView(document, AccessLevel.ADMIN, can_manage=True)

    def _store(self, source: BinaryIO):  # -> StoredObject
        source.seek(0)
        try:
            return self.storage.save(source, max_bytes=self.max_upload_bytes)
        except StorageError as error:
            ingestion_log.error("storage_write_failed", extra={"error_type": type(error).__name__})
            raise StorageUnavailableError() from None

    @staticmethod
    def _owner_has_content(session: Session, owner_id: uuid.UUID, sha256: str) -> bool:
        return (
            session.scalar(
                select(DocumentSource.document_id)
                .join(Document, Document.id == DocumentSource.document_id)
                .where(Document.owner_id == owner_id, DocumentSource.content_sha256 == sha256)
                .limit(1)
            )
            is not None
        )

    # --- Processing ----------------------------------------------------------------------------

    def process(self, database: Database, document_id: uuid.UUID) -> ProcessingOutcome | None:
        """Process one document if it can be claimed. None when it cannot
        (already processing, ready, failed, deleted or without a file)."""
        token = uuid.uuid4()
        claim = self._claim(database, document_id, token)
        if claim is None:
            return None
        storage_key, file_format, attempt = claim
        ingestion_log.info(
            "document_processing_started", extra={"document_id": str(document_id), "attempt": attempt}
        )
        started = time.perf_counter()
        prepared: _Prepared | None = None
        error_code: IngestionErrorCode | None = None
        try:
            candidate = self._prepare_chunks(document_id, storage_key, file_format)
            self._index(document_id, candidate)
            prepared = candidate
        except ExtractionError as error:
            error_code = error.code
        except ObjectNotFoundError:
            error_code = IngestionErrorCode.CONTENT_MISSING
        except EmbeddingUnavailableError as error:
            error_code = IngestionErrorCode.EMBEDDING_UNAVAILABLE
            self._log_index_error(document_id, error_code, error.reason)
        except EmbeddingResponseError as error:
            error_code = IngestionErrorCode.EMBEDDING_FAILED
            self._log_index_error(document_id, error_code, error.reason)
        except VectorStoreError as error:
            error_code = IngestionErrorCode.INDEX_UNAVAILABLE
            self._log_index_error(document_id, error_code, error.reason)
        except Exception as error:  # never let one document stop a worker
            error_code = IngestionErrorCode.INTERNAL_ERROR
            # The type only: messages of parser errors may quote content.
            ingestion_log.error(
                "document_processing_error",
                extra={"document_id": str(document_id), "error_type": type(error).__name__},
            )
        return self._finish(database, document_id, token, prepared, error_code, started)

    def _claim(
        self, database: Database, document_id: uuid.UUID, token: uuid.UUID
    ) -> tuple[str, FileFormat, int] | None:
        with database.session() as session, session.begin():
            row = session.execute(
                update(DocumentSource)
                .where(DocumentSource.document_id == document_id, self._claimable())
                .values(
                    status=IngestionStatus.PROCESSING,
                    processing_token=token,
                    processing_started_at=func.now(),
                    attempts=DocumentSource.attempts + 1,
                    error_code=None,
                    embedding_model=None,
                    indexed_at=None,
                    updated_at=func.now(),
                )
                .returning(DocumentSource.storage_key, DocumentSource.file_format, DocumentSource.attempts)
            ).first()
        return None if row is None else (row[0], row[1], row[2])

    def _claimable(self):  # -> ColumnElement[bool]
        return or_(
            DocumentSource.status == IngestionStatus.PENDING,
            and_(
                DocumentSource.status == IngestionStatus.PROCESSING,
                DocumentSource.processing_started_at < func.now() - self.lease,
            ),
            # Temporary indexing failures: retried after a delay, a few times.
            and_(
                DocumentSource.status == IngestionStatus.FAILED,
                DocumentSource.error_code.in_(sorted(TRANSIENT_ERROR_CODES)),
                DocumentSource.attempts < self.max_attempts,
                DocumentSource.processed_at < func.now() - self.retry_delay,
            ),
        )

    def _prepare_chunks(
        self, document_id: uuid.UUID, storage_key: str, file_format: FileFormat
    ) -> _Prepared:
        with self.storage.open(storage_key) as stream:
            extracted = extract_text(stream, file_format, self.limits)
        prepared = prepare(extracted)
        if not any(has_meaningful_text(segment.text) for segment in prepared.segments):
            raise ExtractionError(IngestionErrorCode.NO_TEXT)
        chunks = chunk_text(prepared, size=self.chunk_size, overlap=self.chunk_overlap)
        rows: list[dict[str, object]] = [
            {
                "id": chunk_id(document_id, chunk),
                "document_id": document_id,
                "chunk_index": chunk.index,
                "text": chunk.text,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "content_sha256": chunk.sha256,
            }
            for chunk in chunks
        ]
        if not rows:
            raise ExtractionError(IngestionErrorCode.NO_TEXT)
        return _Prepared(rows, prepared.page_count, prepared.character_count)

    def _index(self, document_id: uuid.UUID, prepared: _Prepared) -> None:
        if self.indexer is None:
            return
        self.indexer.index(
            document_id,
            [
                IndexableChunk(
                    chunk_id=row["id"],  # type: ignore[arg-type]
                    chunk_index=row["chunk_index"],  # type: ignore[arg-type]
                    text=row["text"],  # type: ignore[arg-type]
                    page_start=row["page_start"],  # type: ignore[arg-type]
                    page_end=row["page_end"],  # type: ignore[arg-type]
                    content_sha256=row["content_sha256"],  # type: ignore[arg-type]
                )
                for row in prepared.rows
            ],
        )

    @staticmethod
    def _log_index_error(document_id: uuid.UUID, code: IngestionErrorCode, reason: str) -> None:
        ingestion_log.warning(
            "document_indexing_failed",
            extra={"document_id": str(document_id), "error_code": code.value, "reason": reason},
        )
    def _finish(
        self,
        database: Database,
        document_id: uuid.UUID,
        token: uuid.UUID,
        prepared: _Prepared | None,
        error_code: IngestionErrorCode | None,
        started: float,
    ) -> ProcessingOutcome:
        with database.session() as session, session.begin():
            record = session.scalars(
                select(DocumentSource)
                .where(
                    DocumentSource.document_id == document_id,
                    DocumentSource.status == IngestionStatus.PROCESSING,
                    DocumentSource.processing_token == token,
                )
                .with_for_update()
            ).first()
            deleted = False
            if record is None:
                deleted = session.get(DocumentSource, document_id) is None
                ingestion_log.warning(
                    "document_processing_superseded",
                    extra={"document_id": str(document_id), "document_deleted": deleted},
                )
            else:
                # Chunks exist only for ready documents: always start from none.
                # Chunk statements run before the row is changed, so autoflush
                # never writes a half-updated row (the CHECKs would refuse it).
                session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))
                if prepared is not None:
                    session.execute(insert(DocumentChunk), prepared.rows)
                record.processing_token = None
                record.processing_started_at = None
                record.processed_at = func.now()
                if prepared is not None:
                    record.status = IngestionStatus.READY
                    record.error_code = None
                    record.page_count = prepared.page_count
                    record.character_count = prepared.character_count
                    record.chunk_count = len(prepared.rows)
                    record.chunk_size_chars = self.chunk_size
                    record.chunk_overlap_chars = self.chunk_overlap
                    if self.indexer is not None:
                        record.embedding_model = self.indexer.model_id
                        record.indexed_at = func.now()
                else:
                    record.status = IngestionStatus.FAILED
                    record.error_code = error_code or IngestionErrorCode.INTERNAL_ERROR
                    record.page_count = record.character_count = record.chunk_count = None
                    record.chunk_size_chars = record.chunk_overlap_chars = None
                    record.embedding_model = record.indexed_at = None
                status, final_code = record.status, record.error_code
        if record is None:
            # Vectors written for a document deleted meanwhile would be
            # orphans. (If another worker took the claim over, its vectors
            # use the same IDs and must stay.)
            if deleted and prepared is not None:
                self._remove_vectors(document_id)
            return ProcessingOutcome(document_id, None)

        duration_ms = round((time.perf_counter() - started) * 1000)
        if status is IngestionStatus.READY:
            ingestion_log.info(
                "document_processing_succeeded",
                extra={
                    "document_id": str(document_id),
                    "page_count": prepared.page_count if prepared else None,
                    "character_count": prepared.character_count if prepared else None,
                    "chunk_count": len(prepared.rows) if prepared else None,
                    "duration_ms": duration_ms,
                },
            )
        else:
            ingestion_log.warning(
                "document_processing_failed",
                extra={
                    "document_id": str(document_id),
                    "error_code": final_code.value if final_code else None,
                    "duration_ms": duration_ms,
                },
            )
        return ProcessingOutcome(document_id, status, final_code)

    def request_processing(self, session: Session, actor: Principal, document_id: uuid.UUID) -> DocumentView:
        """Queue a failed document (or one whose claim expired) again.

        Needs ``write`` access. Ready documents and documents being processed
        are refused, so repeating the request cannot start parallel runs.
        """
        with session.begin():
            access = require_level(session, actor, document_id, AccessLevel.WRITE, for_update=True)
            record = session.scalars(
                select(DocumentSource).where(DocumentSource.document_id == document_id).with_for_update()
            ).first()
            if record is None:
                raise DocumentHasNoFileError()
            stale = record.status is IngestionStatus.PROCESSING and session.scalar(
                select(DocumentSource.processing_started_at < func.now() - self.lease).where(
                    DocumentSource.document_id == document_id
                )
            )
            if record.status is IngestionStatus.READY:
                raise ConflictError("The document is already processed.", code="already_processed")
            if record.status is IngestionStatus.PENDING or (
                record.status is IngestionStatus.PROCESSING and not stale
            ):
                raise ConflictError("The document is already being processed.", code="processing_in_progress")
            record.status = IngestionStatus.PENDING
            record.error_code = None
            record.processing_token = None
            record.processing_started_at = None
            session.flush()
            attributes.set_committed_value(access.document, "source", record)
        security_log.info(
            "document_processing_requested",
            extra={"actor_id": str(actor.user_id), "document_id": str(document_id)},
        )
        return DocumentView(access.document, access.level, access.can_manage)

    def claimable_document_ids(self, session: Session, *, limit: int) -> list[uuid.UUID]:
        """Oldest documents waiting for processing (for a worker)."""
        with session.begin():
            return list(
                session.scalars(
                    select(DocumentSource.document_id)
                    .where(self._claimable())
                    .order_by(DocumentSource.created_at)
                    .limit(limit)
                )
            )

    def process_pending(self, database: Database, *, limit: int) -> list[ProcessingOutcome]:
        with database.session() as session:
            ids = self.claimable_document_ids(session, limit=limit)
        outcomes = []
        for document_id in ids:
            outcome = self.process(database, document_id)
            if outcome is not None:
                outcomes.append(outcome)
        return outcomes

    # --- Reading ---------------------------------------------------------------------------------

    def open_content(self, session: Session, actor: Principal, document_id: uuid.UUID) -> StoredContent:
        """The original file, for a caller with ``read`` access."""
        with session.begin():
            require_level(session, actor, document_id, AccessLevel.READ)
            record = session.get(DocumentSource, document_id)
            if record is None:
                raise DocumentHasNoFileError()
            key, filename, file_format, size = (
                record.storage_key,
                record.original_filename,
                record.file_format,
                record.size_bytes,
            )
        try:
            stream = self.storage.open(key)
        except ObjectNotFoundError:
            ingestion_log.error("stored_file_missing", extra={"document_id": str(document_id)})
            raise DocumentHasNoFileError() from None
        except StorageError:
            raise StorageUnavailableError() from None
        security_log.info(
            "document_content_read",
            extra={"actor_id": str(actor.user_id), "document_id": str(document_id)},
        )
        return StoredContent(stream, filename, MEDIA_TYPES[file_format], size)

    def list_chunks(
        self, session: Session, actor: Principal, document_id: uuid.UUID, *, limit: int, offset: int
    ) -> ChunkPage:
        """Chunks of a ready document, in order, for a caller with ``read`` access."""
        with session.begin():
            require_level(session, actor, document_id, AccessLevel.READ)
            record = session.get(DocumentSource, document_id)
            if record is None:
                raise DocumentHasNoFileError()
            if record.status is not IngestionStatus.READY:
                raise DocumentNotReadyError()
            items = list(
                session.scalars(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == document_id)
                    .order_by(DocumentChunk.chunk_index)
                    .limit(limit)
                    .offset(offset)
                )
            )
            total = record.chunk_count or 0
        return ChunkPage(items, total)

    # --- Deletion and maintenance -------------------------------------------------------------

    def delete_document(self, session: Session, actor: Principal, document_id: uuid.UUID) -> None:
        """Delete the document (``delete`` access), then its stored file."""
        storage_key = document_service.delete_document(session, actor, document_id)
        if storage_key is not None:
            self._delete_quietly(storage_key, reason="document_deleted")
            self._remove_vectors(document_id)

    def _remove_vectors(self, document_id: uuid.UUID) -> bool:
        """Best effort: vectors left behind are ignored by retrieval (their
        chunks no longer exist in PostgreSQL) and removed by the index
        consistency check."""
        if self.indexer is None:
            return True
        try:
            self.indexer.remove(document_id)
        except VectorStoreError as error:
            ingestion_log.error(
                "vector_delete_failed", extra={"document_id": str(document_id), "reason": error.reason}
            )
            return False
        return True

    def requeue_outdated(self, database: Database) -> int:
        """Queue every ready document indexed with another embedding model
        (or not indexed at all) for processing again. After a model change
        this re-indexes everything into the new model's collection."""
        if self.indexer is None:
            return 0
        model_id = self.indexer.model_id
        with database.session() as session, session.begin():
            outdated = and_(
                DocumentSource.status == IngestionStatus.READY,
                DocumentSource.embedding_model.is_distinct_from(model_id),
            )
            return self._requeue(session, outdated)

    @staticmethod
    def _requeue(session: Session, condition) -> int:  # condition: ColumnElement[bool]
        ids = list(session.scalars(select(DocumentSource.document_id).where(condition).with_for_update()))
        if not ids:
            return 0
        # Chunks exist only for ready documents; delete them first so no
        # flush writes a half-updated row.
        session.execute(delete(DocumentChunk).where(DocumentChunk.document_id.in_(ids)))
        session.execute(
            update(DocumentSource)
            .where(DocumentSource.document_id.in_(ids))
            .values(
                status=IngestionStatus.PENDING,
                embedding_model=None,
                indexed_at=None,
                error_code=None,
                processing_token=None,
                processing_started_at=None,
                updated_at=func.now(),
            )
        )
        ingestion_log.info("documents_requeued", extra={"count": len(ids)})
        return len(ids)

    def requeue_documents(self, database: Database, document_ids: set[uuid.UUID]) -> int:
        """Queue specific ready documents again (index repair)."""
        if not document_ids:
            return 0
        with database.session() as session, session.begin():
            return self._requeue(
                session,
                and_(
                    DocumentSource.document_id.in_(sorted(document_ids)),
                    DocumentSource.status == IngestionStatus.READY,
                ),
            )

    @property
    def min_orphan_age_seconds(self) -> float:
        """The youngest file the orphan clean-up may consider.

        A file is written inside its upload transaction, and PostgreSQL ends
        that transaction after ``upload_transaction_timeout_seconds``. A file
        older than that timeout therefore belongs to a transaction that has
        either committed (its row is visible to the clean-up's query) or can
        never commit. The extra minute covers clock granularity and the time
        between writing the file and the transaction's start.
        """
        return self.upload_transaction_timeout_ms / 1000 + 60

    def remove_orphaned_files(self, database: Database, *, older_than_seconds: float) -> int:
        """Delete stored files no ``document_sources`` row refers to.

        Only files older than ``older_than_seconds`` are considered, which
        must be at least ``min_orphan_age_seconds``: files of uploads still
        in progress are never touched. Also removes stale temporary files of
        interrupted saves (same age rule; a save in progress keeps updating
        its temporary file).
        """
        if older_than_seconds < self.min_orphan_age_seconds:
            raise ValueError(
                f"older_than_seconds must be at least {self.min_orphan_age_seconds:.0f} "
                "(the upload transaction timeout plus a margin)"
            )
        cutoff = time.time() - older_than_seconds
        candidates = [item.key for item in self.storage.list_keys() if item.modified_at < cutoff]
        removed = 0
        with database.session() as session, session.begin():
            known = set()
            for batch in _batches(candidates, 1000):
                known.update(
                    session.scalars(
                        select(DocumentSource.storage_key).where(DocumentSource.storage_key.in_(batch))
                    )
                )
        for key in candidates:
            if key not in known and self._delete_quietly(check_storage_key(key), reason="orphaned"):
                removed += 1
        removed_temporary = self.storage.remove_stale_temporary_files(older_than_seconds=older_than_seconds)
        ingestion_log.info(
            "storage_cleanup_completed",
            extra={"orphaned_files_removed": removed, "temporary_files_removed": removed_temporary},
        )
        return removed

    def _delete_quietly(self, key: str, *, reason: str) -> bool:
        try:
            return self.storage.delete(key)
        except StorageError:
            # Becomes an orphan, removed later by remove_orphaned_files.
            ingestion_log.error("stored_file_delete_failed", extra={"reason": reason})
            return False


# --- Helpers -----------------------------------------------------------------------------------


def _title_for(title: str | None, filename: str) -> str:
    if title is not None:
        title = title.strip()
        if not title:
            raise InvalidRequestError("The title cannot be blank.", code="invalid_title")
        if len(title) > MAX_TITLE_LENGTH:
            raise InvalidRequestError("The title is too long.", code="invalid_title")
        return title
    stem = filename.rsplit(".", 1)[0].strip()
    return (stem or DEFAULT_TITLE)[:MAX_TITLE_LENGTH]


def _upload_lock_key(owner_id: uuid.UUID, sha256: str) -> int:
    digest = hashlib.sha256(b"aegisrag-upload:" + owner_id.bytes + sha256.encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def _service_error(error: UploadValidationError) -> ServiceError:
    if isinstance(error, FileTooLargeError):
        return PayloadTooLargeError(error.message, code=error.code)
    if isinstance(error, UnsupportedFileTypeError):
        return UnsupportedMediaTypeError(error.message, code=error.code)
    return InvalidRequestError(error.message, code=error.code)


def _log_rejected(actor: Principal, code: str) -> None:
    security_log.warning(
        "document_upload_rejected", extra={"actor_id": str(actor.user_id), "code": code}
    )


def _batches(items: list[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
