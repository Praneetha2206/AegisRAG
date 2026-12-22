"""Uploaded document files and their chunks (document ingestion).

A document (``documents``) may have one uploaded file, described by a
``document_sources`` row. Documents created without a file (metadata only)
have none. The file itself lives in the configured storage under
``storage_key``, a random identifier; the original filename is kept for
display and downloads only and is never used as a path.

Processing lifecycle (``status``)::

    pending ──> processing ──> ready
                    │  ^
                    v  │ retry
                  failed

* ``pending``: stored, waiting to be processed.
* ``processing``: claimed by one worker, identified by ``processing_token``.
  A claim older than the lease (``Settings.ingestion_lease_seconds``) may be
  taken over, for example after a crash.
* ``ready``: text extracted and chunked and, when indexing is configured,
  every chunk embedded and stored in the vector store (checked before the
  status changes). Set in the same transaction that stores the chunks, so a
  ready document always has its complete chunk set. ``embedding_model``
  records the embedding space of its vectors (NULL: not indexed, text-only
  mode); only ready documents of the current model are searchable.
* ``failed``: ``error_code`` says why; the document can be retried.

Check constraints keep these states consistent even for SQL written outside
the application. Chunks reference ``document_sources``, so they can only
exist for an uploaded document and are deleted with it (and with the
document). Access to files and chunks is always decided through
``app.services.document_access``, from PostgreSQL.
"""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Enum,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, TimestampMixin, UUIDPrimaryKeyMixin


class FileFormat(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


class IngestionStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class IngestionErrorCode(StrEnum):
    """Why processing failed. Codes only: never exception text or content."""

    CONTENT_MISSING = "content_missing"
    CORRUPTED = "corrupted"
    ENCRYPTED = "encrypted"
    NO_TEXT = "no_text"
    TOO_MANY_PAGES = "too_many_pages"
    TEXT_TOO_LONG = "text_too_long"
    RESOURCE_LIMIT = "resource_limit"
    INVALID_ENCODING = "invalid_encoding"
    INTERNAL_ERROR = "internal_error"
    # Indexing (embeddings and vector store). The two "unavailable" codes are
    # temporary and retried automatically (see TRANSIENT_ERROR_CODES).
    EMBEDDING_UNAVAILABLE = "embedding_unavailable"
    EMBEDDING_FAILED = "embedding_failed"
    INDEX_UNAVAILABLE = "index_unavailable"


# Failures caused by a service being down, not by the document: a worker
# retries them automatically (bounded by Settings.indexing_max_attempts).
TRANSIENT_ERROR_CODES = frozenset(
    {IngestionErrorCode.EMBEDDING_UNAVAILABLE, IngestionErrorCode.INDEX_UNAVAILABLE}
)


def _string_enum(enum: type[StrEnum], name: str, length: int) -> Enum:
    return Enum(
        enum,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=length,
        values_callable=lambda members: [member.value for member in members],
    )


class DocumentSource(TimestampMixin, Base):
    """The uploaded file of a document and its processing state."""

    __tablename__ = "document_sources"
    __table_args__ = (
        CheckConstraint("storage_key ~ '^[0-9a-f]{32}$'", name="storage_key_format"),
        CheckConstraint("content_sha256 ~ '^[0-9a-f]{64}$'", name="content_sha256_format"),
        CheckConstraint("size_bytes > 0", name="size_positive"),
        CheckConstraint("btrim(original_filename) <> ''", name="filename_not_blank"),
        CheckConstraint("attempts >= 0", name="attempts_not_negative"),
        CheckConstraint(
            "(status = 'processing') = (processing_token IS NOT NULL) AND (processing_token IS NULL) = (processing_started_at IS NULL)",
            name="processing_claimed",
        ),
        CheckConstraint("(status = 'failed') = (error_code IS NOT NULL)", name="failure_has_code"),
        CheckConstraint(
            "status <> 'ready' OR (chunk_count > 0 AND character_count > 0 AND processed_at IS NOT NULL)",
            name="ready_is_complete",
        ),
        CheckConstraint(
            "(embedding_model IS NULL) = (indexed_at IS NULL) AND (embedding_model IS NULL OR status = 'ready')",
            name="indexed_only_when_ready",
        ),
        # For the duplicate-upload check of one owner (joined via documents).
        Index("ix_document_sources_content_sha256", "content_sha256"),
        # Work queue for a worker: only unfinished documents.
        Index(
            "ix_document_sources_unfinished",
            "created_at",
            postgresql_where=text("status IN ('pending', 'processing')"),
        ),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    # Random identifier of the file in storage; never derived from user input.
    storage_key: Mapped[str] = mapped_column(String(32), unique=True)
    # Display and download name only, already sanitised (no path parts).
    original_filename: Mapped[str] = mapped_column(String(255))
    file_format: Mapped[FileFormat] = mapped_column(_string_enum(FileFormat, "file_format", 10))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    content_sha256: Mapped[str] = mapped_column(String(64))
    # Who uploaded it (the owner may change later through a transfer).
    uploaded_by_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )

    status: Mapped[IngestionStatus] = mapped_column(
        _string_enum(IngestionStatus, "ingestion_status", 20),
        default=IngestionStatus.PENDING,
        server_default=IngestionStatus.PENDING.value,
    )
    error_code: Mapped[IngestionErrorCode | None] = mapped_column(
        _string_enum(IngestionErrorCode, "ingestion_error_code", 30)
    )
    attempts: Mapped[int] = mapped_column(SmallInteger, default=0, server_default=text("0"))
    processing_token: Mapped[uuid.UUID | None]
    processing_started_at: Mapped[datetime | None]
    processed_at: Mapped[datetime | None]

    # Results of the last successful processing.
    page_count: Mapped[int | None] = mapped_column(Integer)
    character_count: Mapped[int | None] = mapped_column(Integer)
    chunk_count: Mapped[int | None] = mapped_column(Integer)
    chunk_size_chars: Mapped[int | None] = mapped_column(Integer)
    chunk_overlap_chars: Mapped[int | None] = mapped_column(Integer)
    # Embedding space of the document's vectors (Embedder.model_id), set
    # with ``ready`` once indexing succeeded; NULL when not indexed.
    embedding_model: Mapped[str | None] = mapped_column(String(200))
    indexed_at: Mapped[datetime | None]

    def __repr__(self) -> str:
        # Never include the filename: it may be sensitive.
        return f"<DocumentSource document={self.document_id} status={self.status}>"


class DocumentChunk(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """One piece of a document's extracted text, in document order."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index"),
        CheckConstraint("chunk_index >= 0", name="chunk_index_not_negative"),
        CheckConstraint("char_start >= 0 AND char_end > char_start", name="char_range"),
        CheckConstraint("length(text) > 0", name="text_not_empty"),
        CheckConstraint("content_sha256 ~ '^[0-9a-f]{64}$'", name="content_sha256_format"),
        CheckConstraint(
            "(page_start IS NULL AND page_end IS NULL)"
            " OR (page_start >= 1 AND page_end >= page_start)",
            name="page_range",
        ),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("document_sources.document_id", ondelete="CASCADE")
    )
    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    # Offsets in the document's preprocessed text.
    char_start: Mapped[int] = mapped_column(Integer)
    char_end: Mapped[int] = mapped_column(Integer)
    # Pages the chunk spans (PDF); NULL when the format has no pages.
    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)
    content_sha256: Mapped[str] = mapped_column(String(64))

    def __repr__(self) -> str:
        # Never include the text.
        return f"<DocumentChunk document={self.document_id} index={self.chunk_index}>"
