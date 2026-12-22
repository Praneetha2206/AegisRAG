"""Documents and their access-control list (ACL).

A document has exactly one owner, who always has full access. Further
access is granted per document to a single user or to a role, at one of
four ordered levels (``app.security.permissions.AccessLevel``):

    read (1) < write (2) < delete (3) < admin (4)

A higher level includes the lower ones; ``admin`` also allows managing the
document's permissions.

A document may have an uploaded file and its chunks
(``app.db.models.ingestion``), which reference ``documents.id``. Retrieval
filters by the IDs that ``app.services.document_access`` allows, and
PostgreSQL stays the authority for every access decision.
"""

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, ForeignKey, Index, SmallInteger, String, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.db.models.ingestion import DocumentSource


class Document(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "documents"
    __table_args__ = (CheckConstraint("btrim(title) <> ''", name="title_not_blank"),)

    # RESTRICT: accounts are deactivated, not deleted, so documents are
    # never left without an owner.
    owner_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), index=True
    )
    title: Mapped[str] = mapped_column(String(255))

    # The uploaded file, if any. Read-only here (written by the ingestion
    # service) and loaded together with documents, so listings need no
    # extra query per document. The database deletes it with the document.
    source: Mapped["DocumentSource | None"] = relationship(
        lazy="selectin", viewonly=True, uselist=False
    )

    def __repr__(self) -> str:
        # Never include the title: it may be sensitive.
        return f"<Document id={self.id}>"


class DocumentPermission(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Access to one document for one user or one role (never both)."""

    __tablename__ = "document_permissions"
    __table_args__ = (
        CheckConstraint("num_nonnulls(user_id, role_id) = 1", name="one_grantee"),
        CheckConstraint("access_level BETWEEN 1 AND 4", name="access_level_range"),
        # At most one grant per document and grantee.
        Index(
            "uq_document_permissions_document_user",
            "document_id",
            "user_id",
            unique=True,
            postgresql_where=text("user_id IS NOT NULL"),
        ),
        Index(
            "uq_document_permissions_document_role",
            "document_id",
            "role_id",
            unique=True,
            postgresql_where=text("role_id IS NOT NULL"),
        ),
        # Lookups by grantee, for "which documents can this user read".
        Index("ix_document_permissions_user_id", "user_id", postgresql_where=text("user_id IS NOT NULL")),
        Index("ix_document_permissions_role_id", "role_id", postgresql_where=text("role_id IS NOT NULL")),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE")
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    # Deleting a role removes the access it granted.
    role_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("roles.id", ondelete="CASCADE"))
    access_level: Mapped[int] = mapped_column(SmallInteger)
    granted_by_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
