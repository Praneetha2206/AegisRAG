"""Refresh-token sessions: issue, rotate, detect reuse and revoke.

Functions take an open session and run inside the caller's transaction, so
issuing a session can be combined atomically with, for example, a password
change. ``rotate`` is the exception: it manages its own transaction,
because a detected reuse must be committed even though the request fails.

Rotation and concurrency
------------------------
``rotate`` locks the presented token's row (``SELECT ... FOR UPDATE``)
before checking it. Two requests presenting the same token are therefore
processed one after the other: the first marks it used and receives a new
token; the second then finds it already used, which is treated as reuse
and revokes the whole family, including the token the first request just
received. So at most one rotation of a token ever succeeds.

This is deliberately strict. A client that retries a refresh after a
network failure (sending the same token twice) is signed out of that
session and must log in again; the alternative, accepting a used token
for a short grace period, would also accept it from an attacker.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import ColumnElement, delete, select, update
from sqlalchemy.orm import Session

from app.db.models import RefreshToken, RevocationReason, User
from app.security.principal import AccountStatus
from app.security.tokens import generate_refresh_token, hash_refresh_token
from app.services.exceptions import ServiceError

security_log = logging.getLogger("aegisrag.security")

MAX_REFRESH_TOKEN_LENGTH = 128


class InvalidRefreshTokenError(ServiceError):
    code = "invalid_refresh_token"

    def __init__(self) -> None:
        super().__init__("The refresh token is invalid or has expired. Sign in again.")


@dataclass(frozen=True, slots=True)
class IssuedRefreshToken:
    token: str
    expires_at: datetime
    user_id: uuid.UUID


@dataclass(frozen=True, slots=True)
class SessionPolicy:
    ttl: timedelta
    max_session: timedelta


def start_session(
    session: Session, user_id: uuid.UUID, policy: SessionPolicy, now: datetime
) -> IssuedRefreshToken:
    """Begin a new family (one signed-in session) for ``user_id``."""
    return _issue(
        session,
        user_id=user_id,
        family_id=uuid.uuid4(),
        family_expires_at=now + policy.max_session,
        policy=policy,
        now=now,
    )


def rotate(
    session: Session, token: str, policy: SessionPolicy, now: datetime
) -> IssuedRefreshToken:
    """Exchange a refresh token for a new one in the same family.

    Raises InvalidRefreshTokenError for unknown, expired, revoked or reused
    tokens, and for accounts that are no longer active. Reuse revokes the
    family before the error is raised.
    """
    if not token or len(token) > MAX_REFRESH_TOKEN_LENGTH:
        raise InvalidRefreshTokenError()

    reused: tuple[uuid.UUID, uuid.UUID] | None = None  # (user, family)
    issued: IssuedRefreshToken | None = None
    with session.begin():
        row = session.execute(
            select(RefreshToken)
            .where(RefreshToken.token_hash == hash_refresh_token(token))
            .with_for_update()
        ).scalar_one_or_none()
        if row is not None:
            if row.used_at is not None:
                reused = (row.user_id, row.family_id)
                _revoke(
                    session,
                    RefreshToken.family_id == row.family_id,
                    RevocationReason.REUSE_DETECTED,
                    now,
                )
            elif row.revoked_at is None and _usable(session, row, now):
                row.used_at = now
                issued = _issue(
                    session,
                    user_id=row.user_id,
                    family_id=row.family_id,
                    family_expires_at=row.family_expires_at,
                    policy=policy,
                    now=now,
                )

    if reused is not None:
        security_log.warning(
            "refresh_token_reuse_detected",
            extra={"user_id": str(reused[0]), "family_id": str(reused[1])},
        )
    if issued is None:
        raise InvalidRefreshTokenError()
    return issued


def revoke_family_of(session: Session, token: str, now: datetime) -> uuid.UUID | None:
    """Log out one session: revoke the family of ``token``. Returns the user ID,
    or None if the token is unknown (logging out is idempotent)."""
    if not token or len(token) > MAX_REFRESH_TOKEN_LENGTH:
        return None
    row = session.execute(
        select(RefreshToken.user_id, RefreshToken.family_id).where(
            RefreshToken.token_hash == hash_refresh_token(token)
        )
    ).one_or_none()
    if row is None:
        return None
    _revoke(session, RefreshToken.family_id == row.family_id, RevocationReason.LOGOUT, now)
    return row.user_id


def revoke_all_for_user(
    session: Session, user_id: uuid.UUID, reason: RevocationReason, now: datetime
) -> int:
    """Revoke every active refresh token of a user. Returns how many."""
    return _revoke(session, RefreshToken.user_id == user_id, reason, now)


def delete_expired(session: Session, now: datetime, *, keep_for: timedelta) -> int:
    """Delete tokens whose session ended more than ``keep_for`` ago.

    Used and revoked tokens are kept until then, so reuse of a recently
    rotated token is still detected. Not scheduled automatically yet.
    """
    result = session.execute(
        delete(RefreshToken).where(RefreshToken.family_expires_at < now - keep_for)
    )
    return result.rowcount or 0


def _usable(session: Session, row: RefreshToken, now: datetime) -> bool:
    if row.expires_at <= now or row.family_expires_at <= now:
        return False
    user = session.execute(
        select(User.status, User.tokens_valid_after).where(User.id == row.user_id)
    ).one_or_none()
    if user is None or user.status is not AccountStatus.ACTIVE:
        return False
    # Defence in depth: revocation also revokes the rows, but a token
    # created before "log out everywhere" must never work regardless.
    return user.tokens_valid_after is None or row.created_at >= user.tokens_valid_after


def _issue(
    session: Session,
    *,
    user_id: uuid.UUID,
    family_id: uuid.UUID,
    family_expires_at: datetime,
    policy: SessionPolicy,
    now: datetime,
) -> IssuedRefreshToken:
    token = generate_refresh_token()
    expires_at = min(now + policy.ttl, family_expires_at)
    session.add(
        RefreshToken(
            user_id=user_id,
            family_id=family_id,
            token_hash=hash_refresh_token(token),
            expires_at=expires_at,
            family_expires_at=family_expires_at,
            created_at=now,
        )
    )
    session.flush()
    return IssuedRefreshToken(token=token, expires_at=expires_at, user_id=user_id)


def _revoke(
    session: Session, condition: ColumnElement[bool], reason: RevocationReason, now: datetime
) -> int:
    result = session.execute(
        update(RefreshToken)
        .where(condition, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=now, revoked_reason=reason)
    )
    return result.rowcount or 0
