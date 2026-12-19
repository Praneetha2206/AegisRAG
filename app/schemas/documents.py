"""Schemas for documents and their permissions.

Access levels appear in the API by name (``read``, ``write``, ``delete``,
``admin``) rather than as numbers.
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


class DocumentResponse(BaseModel):
    id: uuid.UUID
    title: str
    owner_id: uuid.UUID
    access_level: AccessLevelName | None
    can_manage: bool
    created_at: datetime
    updated_at: datetime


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
