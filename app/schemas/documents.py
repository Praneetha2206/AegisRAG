"""Schemas for documents and their permissions.

Access levels appear in the API by name (``read``, ``write``, ``delete``,
``admin``) rather than as numbers. Uploaded-file details (``ingestion``)
never include the storage key or any filesystem path.
"""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

from app.schemas.auth import StrictRequest
from app.security.permissions import AccessLevel

AccessLevelName = Literal["read", "write", "delete", "admin"]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]


def level_from_name(name: AccessLevelName) -> AccessLevel:
    return AccessLevel[name.upper()]


def level_name(level: AccessLevel | None) -> AccessLevelName | None:
    return None if level is None else level.name.lower()  # type: ignore[return-value]


class DocumentCreateRequest(StrictRequest):
    title: Title


class DocumentUpdateRequest(StrictRequest):
    title: Title


IngestionStatusName = Literal["pending", "processing", "ready", "failed"]
FileFormatName = Literal["pdf", "docx", "txt"]


class IngestionResponse(BaseModel):
    """The uploaded file of a document and its processing state."""

    status: IngestionStatusName
    file_format: FileFormatName
    media_type: str
    original_filename: str
    size_bytes: int
    content_sha256: str
    attempts: int
    error_code: str | None
    error_message: str | None
    page_count: int | None
    character_count: int | None
    chunk_count: int | None
    uploaded_at: datetime
    processed_at: datetime | None
    # When the chunks were stored in the vector store (searchable); null
    # when not indexed, for example without a configured vector store.
    indexed_at: datetime | None


class DocumentResponse(BaseModel):
    id: uuid.UUID
    title: str
    owner_id: uuid.UUID
    access_level: AccessLevelName | None
    can_manage: bool
    created_at: datetime
    updated_at: datetime
    # None for documents created without a file.
    ingestion: IngestionResponse | None = None


class ChunkResponse(BaseModel):
    id: uuid.UUID
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    content_sha256: str


class ChunkPageResponse(BaseModel):
    items: list[ChunkResponse]
    total: int
    limit: int
    offset: int


class DocumentPageResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class GrantRequest(StrictRequest):
    access_level: AccessLevelName


class GrantResponse(BaseModel):
    grantee_type: Literal["user", "role"]
    user_id: uuid.UUID | None
    user_display_name: str | None
    role_name: str | None
    access_level: AccessLevelName
    granted_by_id: uuid.UUID | None
    updated_at: datetime


class AclResponse(BaseModel):
    document_id: uuid.UUID
    owner_id: uuid.UUID
    grants: list[GrantResponse]


class OwnershipTransferRequest(StrictRequest):
    new_owner_id: uuid.UUID
    # Optionally keep the previous owner on the document at this level.
    previous_owner_access: AccessLevelName | None = None
