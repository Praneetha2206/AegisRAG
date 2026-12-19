"""Document-level access control: the single place that decides who may do
what with a document.

Effective access level of a user on a document
----------------------------------------------
* The owner: ``admin`` (everything, including managing permissions).
* Otherwise the highest of: the user's own grant, and the grants of every
  role the user currently holds (read from ``user_roles``, so role changes
  apply at once).
* ``documents:read_any`` adds ``read`` on every document. No role has it by
  default.
* ``documents:manage_any`` does **not** give any content access. It allows
  managing permissions and ownership of every document (``can_manage``), so
  administrators can fix access without reading what they protect.

Responses
---------
* No access at all (and no ``documents:manage_any``): **404**, exactly as
  for a document that does not exist, so IDs cannot be probed.
* Some access, but less than required: **403**.

Retrieval (later milestone)
---------------------------
``accessible_document_ids`` returns a SQL subquery of the documents a user
may read. Retrieval will use it to pre-filter candidates, and
``authorized_subset`` to re-check every retrieved chunk's document in
PostgreSQL immediately before generation, so unauthorised content never
reaches the model even if the vector store's metadata is wrong or stale.
"""

import logging
import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import ColumnElement, Select, func, or_, select, union
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentPermission, UserRole
from app.security.permissions import AccessLevel, Permission
from app.security.principal import Principal
from app.services.exceptions import NotFoundError, PermissionDeniedError

security_log = logging.getLogger("aegisrag.security")


class DocumentNotFoundError(NotFoundError):
    code = "document_not_found"

    def __init__(self) -> None:
        super().__init__("Document not found.")


class DocumentAccessDeniedError(PermissionDeniedError):
    code = "document_access_denied"
    logged_at_source = True

    def __init__(self) -> None:
        super().__init__("You do not have sufficient access to this document.")


@dataclass(frozen=True, slots=True)
class DocumentAccess:
    document: Document
    level: AccessLevel | None
    can_manage: bool
    """May manage permissions and ownership: owner, ``admin`` grant, or
    ``documents:manage_any``."""

    @property
    def manages_only_by_permission(self) -> bool:
        """Can manage, but only through ``documents:manage_any``."""
        return self.can_manage and self.level is not AccessLevel.ADMIN


def _role_ids_of(user_id: uuid.UUID) -> Select[tuple[uuid.UUID]]:
    return select(UserRole.role_id).where(UserRole.user_id == user_id)


def _grantee_condition(user_id: uuid.UUID) -> ColumnElement[bool]:
    return or_(
        DocumentPermission.user_id == user_id,
        DocumentPermission.role_id.in_(_role_ids_of(user_id)),
    )


def accessible_document_ids(principal: Principal, min_level: AccessLevel) -> Select[tuple[uuid.UUID]]:
    """A subquery of the IDs of all documents the principal has at least ``min_level`` on."""
    if min_level is AccessLevel.READ and principal.has(Permission.DOCUMENTS_READ_ANY):
        return select(Document.id)
    owned = select(Document.id).where(Document.owner_id == principal.user_id)
    granted = select(DocumentPermission.document_id).where(
        DocumentPermission.access_level >= int(min_level),
        _grantee_condition(principal.user_id),
    )
    combined = union(owned, granted).subquery()
    return select(combined.c[0])


def authorized_subset(
    session: Session,
    principal: Principal,
    document_ids: Iterable[uuid.UUID],
    min_level: AccessLevel = AccessLevel.READ,
) -> set[uuid.UUID]:
    """The IDs from ``document_ids`` that the principal may access at ``min_level``.

    The re-check to run on retrieval results before they are used.
    """
    candidates = set(document_ids)
    if not candidates:
        return set()
    allowed = accessible_document_ids(principal, min_level).subquery()
    return set(
        session.scalars(select(allowed.c[0]).where(allowed.c[0].in_(candidates)))
    )


def access_level(session: Session, principal: Principal, document: Document) -> AccessLevel | None:
    """The principal's effective level on ``document``, or None for no access."""
    if document.owner_id == principal.user_id:
        return AccessLevel.ADMIN
    granted = session.scalar(
        select(func.max(DocumentPermission.access_level)).where(
            DocumentPermission.document_id == document.id,
            _grantee_condition(principal.user_id),
        )
    )
    level = AccessLevel(granted) if granted is not None else None
    if principal.has(Permission.DOCUMENTS_READ_ANY) and (level is None or level < AccessLevel.READ):
        level = AccessLevel.READ
    return level


def get_access(
    session: Session, principal: Principal, document_id: uuid.UUID, *, for_update: bool = False
) -> DocumentAccess:
    """Load a document with the principal's access to it.

    Raises DocumentNotFoundError when the document does not exist *or* the
    principal has no access and cannot manage it (indistinguishable).
    """
    query = select(Document).where(Document.id == document_id)
    if for_update:
        query = query.with_for_update()
    document = session.scalars(query).one_or_none()
    if document is None:
        raise DocumentNotFoundError()
    level = access_level(session, principal, document)
    can_manage = level is AccessLevel.ADMIN or principal.has(Permission.DOCUMENTS_MANAGE_ANY)
    if level is None and not can_manage:
        _log_denied(principal, document_id, "none")
        raise DocumentNotFoundError()
    return DocumentAccess(document=document, level=level, can_manage=can_manage)


def require_level(
    session: Session,
    principal: Principal,
    document_id: uuid.UUID,
    required: AccessLevel,
    *,
    for_update: bool = False,
) -> DocumentAccess:
    access = get_access(session, principal, document_id, for_update=for_update)
    if access.level is None or access.level < required:
        _log_denied(principal, document_id, required.name.lower())
        raise DocumentAccessDeniedError()
    return access


def require_management(
    session: Session, principal: Principal, document_id: uuid.UUID, *, for_update: bool = False
) -> DocumentAccess:
    access = get_access(session, principal, document_id, for_update=for_update)
    if not access.can_manage:
        _log_denied(principal, document_id, "manage")
        raise DocumentAccessDeniedError()
    return access


def _log_denied(principal: Principal, document_id: uuid.UUID, required: str) -> None:
    security_log.warning(
        "document_access_denied",
        extra={
            "actor_id": str(principal.user_id),
            "document_id": str(document_id),
            "required": required,
        },
    )
