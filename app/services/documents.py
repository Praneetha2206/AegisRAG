"""Documents: metadata, sharing (grants) and ownership.

All access decisions go through ``app.services.document_access``.

Escalation rules for sharing
----------------------------
* Only managers (owner, ``admin`` grant, or ``documents:manage_any``) can
  view or change a document's permissions.
* Nobody grants or raises access for themselves. (Revoking your own grant,
  that is leaving a shared document, is allowed.)
* Someone who manages a document *only* through ``documents:manage_any``
  (an administrator without content access) also cannot grant access to a
  role they hold, nor transfer ownership to themselves. Otherwise "manage
  permissions" would quietly become "read everything" (decision D3).
  Collusion between two administrators is not prevented by this; it is
  visible in the security log.
* Ownership can be transferred only by the owner or a holder of
  ``documents:manage_any``, and only to an active account.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import ColumnElement, delete, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, attributes

from app.db.models import Document, DocumentPermission, DocumentSource, Role, User, UserRole
from app.security.permissions import AccessLevel, Permission
from app.security.principal import AccountStatus, Principal
from app.services.document_access import (
    DocumentAccess,
    accessible_document_ids,
    require_level,
    require_management,
)
from app.services.exceptions import (
    InvalidRequestError,
    RoleNotFoundError,
    UserNotFoundError,
)
from app.services.rbac import InsufficientPrivilegesError, SelfModificationError

security_log = logging.getLogger("aegisrag.security")


class GranteeIsOwnerError(InvalidRequestError):
    code = "grantee_is_owner"

    def __init__(self) -> None:
        super().__init__("The owner always has full access; no grant is needed.")


@dataclass(frozen=True, slots=True)
class DocumentView:
    document: Document
    access_level: AccessLevel | None
    can_manage: bool


@dataclass(frozen=True, slots=True)
class DocumentPage:
    items: list[DocumentView]
    total: int


@dataclass(frozen=True, slots=True)
class GrantView:
    grantee_type: str  # "user" or "role"
    user_id: uuid.UUID | None
    user_display_name: str | None
    role_name: str | None
    access_level: AccessLevel
    granted_by_id: uuid.UUID | None
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class AclView:
    document_id: uuid.UUID
    owner_id: uuid.UUID
    grants: list[GrantView]


# --- Documents -------------------------------------------------------------------------


def create_document(session: Session, actor: Principal, *, title: str) -> DocumentView:
    with session.begin():
        document = Document(owner_id=actor.user_id, title=title)
        session.add(document)
        session.flush()
        # Created without a file; known without loading it.
        attributes.set_committed_value(document, "source", None)
    security_log.info(
        "document_created", extra={"actor_id": str(actor.user_id), "document_id": str(document.id)}
    )
    return DocumentView(document, AccessLevel.ADMIN, can_manage=True)


def list_documents(session: Session, actor: Principal, *, limit: int, offset: int) -> DocumentPage:
    """Documents the actor can read, newest first, with their access level."""
    readable = accessible_document_ids(actor, AccessLevel.READ).subquery()
    with session.begin():
        total = session.scalar(select(func.count()).select_from(readable)) or 0
        documents = session.scalars(
            select(Document)
            .where(Document.id.in_(select(readable.c[0])))
            .order_by(Document.created_at.desc(), Document.id)
            .limit(limit)
            .offset(offset)
        ).all()
        levels = _levels(session, actor, documents)
    manage_any = actor.has(Permission.DOCUMENTS_MANAGE_ANY)
    items = [
        DocumentView(doc, levels[doc.id], levels[doc.id] is AccessLevel.ADMIN or manage_any)
        for doc in documents
    ]
    return DocumentPage(items=items, total=total)


def get_document(session: Session, actor: Principal, document_id: uuid.UUID) -> DocumentView:
    with session.begin():
        access = require_level(session, actor, document_id, AccessLevel.READ)
    return _view(access)


def update_document(
    session: Session, actor: Principal, document_id: uuid.UUID, *, title: str
) -> DocumentView:
    with session.begin():
        access = require_level(session, actor, document_id, AccessLevel.WRITE, for_update=True)
        access.document.title = title
        session.flush()
    return _view(access)


def delete_document(session: Session, actor: Principal, document_id: uuid.UUID) -> str | None:
    """Delete a document with its grants, uploaded-file record and chunks.

    Returns the storage key of its uploaded file, if it had one, for the
    caller to remove from storage *after* this commit: a file without a
    database row is harmless (an orphan, removed by maintenance), whereas a
    row pointing at a deleted file is not.
    """
    with session.begin():
        access = require_level(session, actor, document_id, AccessLevel.DELETE, for_update=True)
        storage_key = session.scalar(
            select(DocumentSource.storage_key).where(DocumentSource.document_id == document_id)
        )
        session.delete(access.document)
    security_log.warning(
        "document_deleted", extra={"actor_id": str(actor.user_id), "document_id": str(document_id)}
    )
    return storage_key


# --- Permissions (ACL) ---------------------------------------------------------------------


def get_acl(session: Session, actor: Principal, document_id: uuid.UUID) -> AclView:
    with session.begin():
        access = require_management(session, actor, document_id)
        rows = session.execute(
            select(DocumentPermission, User.display_name, Role.name)
            .outerjoin(User, User.id == DocumentPermission.user_id)
            .outerjoin(Role, Role.id == DocumentPermission.role_id)
            .where(DocumentPermission.document_id == document_id)
            .order_by(Role.name.nulls_last(), DocumentPermission.created_at)
        ).all()
    grants = [
        GrantView(
            grantee_type="user" if grant.user_id is not None else "role",
            user_id=grant.user_id,
            user_display_name=display_name,
            role_name=role_name,
            access_level=AccessLevel(grant.access_level),
            granted_by_id=grant.granted_by_id,
            updated_at=grant.updated_at,
        )
        for grant, display_name, role_name in rows
    ]
    return AclView(document_id=document_id, owner_id=access.document.owner_id, grants=grants)


def grant_user(
    session: Session,
    actor: Principal,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
    level: AccessLevel,
) -> None:
    """Give a user access (or change their level)."""
    with session.begin():
        access = require_management(session, actor, document_id, for_update=True)
        if user_id == access.document.owner_id:
            raise GranteeIsOwnerError()
        if user_id == actor.user_id:
            raise SelfModificationError("You cannot grant or change access for yourself.")
        if session.get(User, user_id) is None:
            raise UserNotFoundError()
        _upsert_grant(session, document_id, actor, level, user_id=user_id)
    _log_grant("document_access_granted", actor, document_id, level, user_id=user_id)


def grant_role(
    session: Session,
    actor: Principal,
    document_id: uuid.UUID,
    role_name: str,
    level: AccessLevel,
) -> None:
    """Give every holder of a role access (or change the role's level)."""
    with session.begin():
        access = require_management(session, actor, document_id, for_update=True)
        role = session.scalars(select(Role).where(Role.name == role_name)).one_or_none()
        if role is None:
            raise RoleNotFoundError()
        if access.manages_only_by_permission and _holds_role(session, actor, role):
            raise InsufficientPrivilegesError(
                "You cannot grant document access to a role you hold."
            )
        _upsert_grant(session, document_id, actor, level, role_id=role.id)
    _log_grant("document_access_granted", actor, document_id, level, role=role_name)


def revoke_user(
    session: Session, actor: Principal, document_id: uuid.UUID, user_id: uuid.UUID
) -> bool:
    with session.begin():
        require_management(session, actor, document_id, for_update=True)
        removed = _delete_grant(session, document_id, DocumentPermission.user_id == user_id)
    if removed:
        _log_grant("document_access_revoked", actor, document_id, None, user_id=user_id)
    return removed


def revoke_role(session: Session, actor: Principal, document_id: uuid.UUID, role_name: str) -> bool:
    with session.begin():
        require_management(session, actor, document_id, for_update=True)
        role_id = session.scalar(select(Role.id).where(Role.name == role_name))
        if role_id is None:
            raise RoleNotFoundError()
        removed = _delete_grant(session, document_id, DocumentPermission.role_id == role_id)
    if removed:
        _log_grant("document_access_revoked", actor, document_id, None, role=role_name)
    return removed


def leave(session: Session, actor: Principal, document_id: uuid.UUID) -> None:
    """Remove the actor's own user grant on a document shared with them."""
    with session.begin():
        removed = _delete_grant(
            session, document_id, DocumentPermission.user_id == actor.user_id
        )
    if removed:
        _log_grant("document_access_revoked", actor, document_id, None, user_id=actor.user_id)


def transfer_ownership(
    session: Session,
    actor: Principal,
    document_id: uuid.UUID,
    new_owner_id: uuid.UUID,
    *,
    previous_owner_access: AccessLevel | None = None,
) -> None:
    with session.begin():
        access = require_management(session, actor, document_id, for_update=True)
        document = access.document
        is_owner = document.owner_id == actor.user_id
        if not (is_owner or actor.has(Permission.DOCUMENTS_MANAGE_ANY)):
            raise InsufficientPrivilegesError(
                "Only the owner or a document administrator can transfer ownership."
            )
        if not is_owner and new_owner_id == actor.user_id:
            raise InsufficientPrivilegesError("You cannot transfer ownership to yourself.")
        new_owner = session.get(User, new_owner_id)
        if new_owner is None or new_owner.status is not AccountStatus.ACTIVE:
            raise UserNotFoundError()
        previous_owner_id = document.owner_id
        if previous_owner_id == new_owner_id:
            return
        # The new owner's grant is now redundant.
        _delete_grant(session, document_id, DocumentPermission.user_id == new_owner_id)
        document.owner_id = new_owner_id
        session.flush()
        if previous_owner_access is not None:
            _upsert_grant(
                session, document_id, actor, previous_owner_access, user_id=previous_owner_id
            )
    security_log.warning(
        "document_owner_changed",
        extra={
            "actor_id": str(actor.user_id),
            "document_id": str(document_id),
            "previous_owner_id": str(previous_owner_id),
            "new_owner_id": str(new_owner_id),
        },
    )


# --- Helpers -------------------------------------------------------------------------------


def _view(access: DocumentAccess) -> DocumentView:
    return DocumentView(access.document, access.level, access.can_manage)


def _levels(
    session: Session, actor: Principal, documents: list[Document] | tuple[Document, ...]
) -> dict[uuid.UUID, AccessLevel | None]:
    """Effective levels for many documents in one query."""
    ids = [doc.id for doc in documents]
    granted = dict(
        session.execute(
            select(DocumentPermission.document_id, func.max(DocumentPermission.access_level))
            .where(
                DocumentPermission.document_id.in_(ids),
                (DocumentPermission.user_id == actor.user_id)
                | DocumentPermission.role_id.in_(
                    select(UserRole.role_id).where(UserRole.user_id == actor.user_id)
                ),
            )
            .group_by(DocumentPermission.document_id)
        ).all()
    )
    read_any = actor.has(Permission.DOCUMENTS_READ_ANY)
    levels: dict[uuid.UUID, AccessLevel | None] = {}
    for doc in documents:
        if doc.owner_id == actor.user_id:
            levels[doc.id] = AccessLevel.ADMIN
        elif doc.id in granted:
            levels[doc.id] = AccessLevel(granted[doc.id])
        else:
            levels[doc.id] = AccessLevel.READ if read_any else None
    return levels


def _holds_role(session: Session, actor: Principal, role: Role) -> bool:
    return session.get(UserRole, (actor.user_id, role.id)) is not None


def _upsert_grant(
    session: Session,
    document_id: uuid.UUID,
    actor: Principal,
    level: AccessLevel,
    *,
    user_id: uuid.UUID | None = None,
    role_id: uuid.UUID | None = None,
) -> None:
    column = "user_id" if user_id is not None else "role_id"
    statement = insert(DocumentPermission).values(
        document_id=document_id,
        user_id=user_id,
        role_id=role_id,
        access_level=int(level),
        granted_by_id=actor.user_id,
    )
    session.execute(
        statement.on_conflict_do_update(
            index_elements=["document_id", column],
            index_where=text(f"{column} IS NOT NULL"),
            set_={
                "access_level": statement.excluded.access_level,
                "granted_by_id": statement.excluded.granted_by_id,
                "updated_at": func.now(),
            },
        )
    )


def _delete_grant(
    session: Session, document_id: uuid.UUID, condition: ColumnElement[bool]
) -> bool:
    result = session.execute(
        delete(DocumentPermission)
        .where(DocumentPermission.document_id == document_id, condition)
        .returning(DocumentPermission.id)
    )
    return result.first() is not None


def _log_grant(
    event: str,
    actor: Principal,
    document_id: uuid.UUID,
    level: AccessLevel | None,
    *,
    user_id: uuid.UUID | None = None,
    role: str | None = None,
) -> None:
    extra: dict[str, object] = {"actor_id": str(actor.user_id), "document_id": str(document_id)}
    if level is not None:
        extra["access_level"] = level.name.lower()
    if user_id is not None:
        extra["grantee_user_id"] = str(user_id)
    if role is not None:
        extra["grantee_role"] = role
    security_log.warning(event, extra=extra)
