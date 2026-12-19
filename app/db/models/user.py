"""User accounts."""

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, Enum, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.security.principal import AccountStatus

if TYPE_CHECKING:
    from app.db.models.rbac import Role


class User(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A person who can sign in.

    Accounts are deactivated, never deleted, so ownership and history stay
    intact. The password is stored only as an Argon2id hash.
    """

    __tablename__ = "users"
    __table_args__ = (
        # E-mail addresses are normalised to lower case before storage, so
        # the unique constraint also prevents case-variant duplicates.
        CheckConstraint("email = lower(email)", name="email_lowercase"),
        CheckConstraint("failed_login_count >= 0", name="failed_login_count_non_negative"),
    )

    email: Mapped[str] = mapped_column(String(254), unique=True)
    display_name: Mapped[str | None] = mapped_column(String(100))
    password_hash: Mapped[str] = mapped_column(String(255))
    status: Mapped[AccountStatus] = mapped_column(
        Enum(
            AccountStatus,
            name="account_status",
            native_enum=False,
            create_constraint=True,
            length=20,
            values_callable=lambda statuses: [status.value for status in statuses],
        ),
        default=AccountStatus.ACTIVE,
        server_default=AccountStatus.ACTIVE.value,
    )

    # Brute-force protection.
    failed_login_count: Mapped[int] = mapped_column(default=0, server_default="0")
    locked_until: Mapped[datetime | None]

    last_login_at: Mapped[datetime | None]
    password_changed_at: Mapped[datetime | None]
    # Access tokens issued before this moment are rejected (set on logout
    # from all devices, password change and deactivation).
    tokens_valid_after: Mapped[datetime | None]

    # Read-only view; role assignments are written through UserRole, which
    # records who assigned them. lazy="raise": load explicitly when needed.
    roles: Mapped[list["Role"]] = relationship(
        secondary="user_roles",
        primaryjoin="User.id == UserRole.user_id",
        secondaryjoin="Role.id == UserRole.role_id",
        viewonly=True,
        lazy="raise",
        order_by="Role.name",
    )

    def __repr__(self) -> str:
        # Never include the e-mail or the password hash.
        return f"<User id={self.id} status={self.status}>"
