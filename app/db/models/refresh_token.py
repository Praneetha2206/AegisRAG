"""Refresh tokens: long-lived, single-use credentials for new access tokens.

Only a SHA-256 hash of each token is stored, so a database leak does not
reveal usable tokens. (A fast hash is enough: the token is 256 random bits,
so it cannot be guessed the way a password can.)

Tokens form *families*: logging in starts a family (one session on one
device), and every refresh replaces the presented token with a new one in
the same family. A token can be used once. If a used token is presented
again, someone copied it, so the whole family is revoked.
"""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import CheckConstraint, Enum, ForeignKey, Index, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, UUIDPrimaryKeyMixin


class RevocationReason(StrEnum):
    LOGOUT = "logout"
    LOGOUT_ALL = "logout_all"
    REUSE_DETECTED = "reuse_detected"
    PASSWORD_CHANGED = "password_changed"
    ACCOUNT_DISABLED = "account_disabled"


class RefreshToken(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "refresh_tokens"
    __table_args__ = (
        CheckConstraint("token_hash ~ '^[0-9a-f]{64}$'", name="token_hash_format"),
        CheckConstraint("expires_at <= family_expires_at", name="within_family_lifetime"),
        CheckConstraint(
            "(revoked_at IS NULL) = (revoked_reason IS NULL)", name="revocation_complete"
        ),
        # Active tokens of a user, for "log out everywhere".
        Index(
            "ix_refresh_tokens_user_id_active",
            "user_id",
            postgresql_where="revoked_at IS NULL",
        ),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    family_id: Mapped[uuid.UUID] = mapped_column(index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    expires_at: Mapped[datetime]
    # Absolute session limit: refreshing never extends a family beyond this.
    family_expires_at: Mapped[datetime]
    # Set when this token is exchanged for its successor.
    used_at: Mapped[datetime | None]
    revoked_at: Mapped[datetime | None]
    revoked_reason: Mapped[RevocationReason | None] = mapped_column(
        Enum(
            RevocationReason,
            name="revocation_reason",
            native_enum=False,
            create_constraint=True,
            length=20,
            values_callable=lambda reasons: [reason.value for reason in reasons],
        )
    )

    def __repr__(self) -> str:
        # Never include the token hash.
        return f"<RefreshToken id={self.id} family={self.family_id}>"
