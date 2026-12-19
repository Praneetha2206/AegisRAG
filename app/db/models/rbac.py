"""Role-based access control: roles, permissions and their assignments.

users ──< user_roles >── roles ──< role_permissions >── permissions

The permission catalogue is defined in ``app.security.permissions`` and
seeded by migration. Role names and assignments are data, so new roles
(for example manager, employee, viewer) need no code changes.
"""

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.db.models.user import User


class Role(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A named set of permissions. System roles cannot be renamed or deleted."""

    __tablename__ = "roles"
    __table_args__ = (
        CheckConstraint("name ~ '^[a-z][a-z0-9_]{1,49}$'", name="name_format"),
    )

    name: Mapped[str] = mapped_column(String(50), unique=True)
    description: Mapped[str | None] = mapped_column(String(255))
    is_system: Mapped[bool] = mapped_column(default=False, server_default="false")

    permissions: Mapped[list["PermissionRecord"]] = relationship(
        secondary="role_permissions",
        viewonly=True,
        lazy="raise",
        order_by="PermissionRecord.code",
    )

    def __repr__(self) -> str:
        return f"<Role {self.name}>"


class PermissionRecord(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """One entry of the permission catalogue (``app.security.permissions``).

    Named ``PermissionRecord`` to keep it apart from the ``Permission``
    enum that endpoints and services check against.
    """

    __tablename__ = "permissions"
    __table_args__ = (
        CheckConstraint("code ~ '^[a-z_]+:[a-z_]+$'", name="code_format"),
    )

    code: Mapped[str] = mapped_column(String(64), unique=True)
    description: Mapped[str | None] = mapped_column(String(255))

    def __repr__(self) -> str:
        return f"<PermissionRecord {self.code}>"


class UserRole(Base):
    """A role assigned to a user, with who assigned it and when."""

    __tablename__ = "user_roles"

    # Deleting a user removes their assignments.
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    # A role that is still assigned cannot be deleted.
    role_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("roles.id", ondelete="RESTRICT"), primary_key=True, index=True
    )
    assigned_at: Mapped[datetime] = mapped_column(server_default=func.now())
    # Null for assignments made by migrations, scripts or a deleted user.
    assigned_by_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )

    user: Mapped["User"] = relationship(foreign_keys=[user_id], lazy="raise")
    role: Mapped["Role"] = relationship(lazy="raise")


class RolePermission(Base):
    """A permission granted to a role."""

    __tablename__ = "role_permissions"

    role_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("roles.id", ondelete="CASCADE"), primary_key=True
    )
    # Catalogue entries still granted to a role cannot be deleted.
    permission_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("permissions.id", ondelete="RESTRICT"), primary_key=True, index=True
    )
    granted_at: Mapped[datetime] = mapped_column(server_default=func.now())
