"""Authentication: registration, login with lockout, and principal loading.

Security properties
-------------------
* **One generic failure.** Unknown e-mail, wrong password, locked account
  and disabled account all raise the same InvalidCredentialsError, so the
  login response never reveals whether an account exists or its state.
* **Similar timing.** When there is no stored hash to check (unknown or
  locked account), a dummy hash is verified instead, so responses take
  about as long either way.
* **Lockout.** After ``max_failed_attempts`` wrong passwords the account is
  locked for ``lockout``. Counting uses one atomic UPDATE, so concurrent
  attempts cannot lose increments. Attempts during the lockout are not
  checked or counted. When it ends, the user gets a fresh set of attempts.
* **No lock while hashing.** The stored hash is read in one short
  transaction and the result written in another, so a slow Argon2
  verification never holds a database connection or row lock.
* **PostgreSQL decides.** Access tokens carry only the user ID. Roles and
  permissions are loaded from the database on every request, so changes
  (and deactivation) take effect at once.
* **Sessions.** Login also starts a refresh-token family (see
  ``app.services.sessions``). Logging out ends one session; logging out
  everywhere and changing the password end all of them and invalidate every
  access token issued before, through ``users.tokens_valid_after``.

Security events are logged with user IDs only: no e-mail addresses,
passwords, tokens or IP addresses.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import ColumnElement, case, or_, select, update
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import (
    PermissionRecord,
    RevocationReason,
    Role,
    RolePermission,
    User,
    UserRole,
)
from app.security.emails import InvalidEmailError, normalize_email
from app.security.passwords import PasswordHasher, normalize_password, validate_new_password
from app.security.principal import AccountStatus, Principal
from app.security.tokens import AccessTokenService, IssuedAccessToken, truncate_to_milliseconds
from app.services import sessions
from app.services.exceptions import (
    EmailAlreadyRegisteredError,
    InvalidRequestError,
    PermissionDeniedError,
    ServiceError,
)
from app.services.sessions import IssuedRefreshToken, SessionPolicy
from app.services.users import create_user

security_log = logging.getLogger("aegisrag.security")


class InvalidCredentialsError(ServiceError):
    def __init__(self) -> None:
        super().__init__("Invalid email or password.")


class RegistrationDisabledError(ServiceError):
    def __init__(self) -> None:
        super().__init__("Self-registration is disabled. Ask an administrator for an account.")


class InvalidCurrentPasswordError(InvalidRequestError):
    code = "invalid_current_password"

    def __init__(self) -> None:
        super().__init__("The current password is incorrect.")


class PasswordUnchangedError(InvalidRequestError):
    code = "password_unchanged"

    def __init__(self) -> None:
        super().__init__("The new password must be different from the current one.")


class AccountLockedError(PermissionDeniedError):
    code = "account_locked"

    def __init__(self) -> None:
        super().__init__("Too many failed attempts. Try again later.")


@dataclass(frozen=True, slots=True)
class TokenPair:
    access: IssuedAccessToken
    refresh: IssuedRefreshToken


@dataclass(frozen=True, slots=True)
class _LoginCandidate:
    id: uuid.UUID
    password_hash: str
    status: AccountStatus
    locked_until: datetime | None


class AuthService:
    """Stateless apart from its configuration; one instance per application."""

    def __init__(
        self,
        *,
        hasher: PasswordHasher,
        tokens: AccessTokenService,
        sessions: SessionPolicy,
        max_failed_attempts: int,
        lockout: timedelta,
        self_registration_enabled: bool,
    ) -> None:
        self.hasher = hasher
        self.tokens = tokens
        self.sessions = sessions
        self.max_failed_attempts = max_failed_attempts
        self.lockout = lockout
        self.self_registration_enabled = self_registration_enabled

    @classmethod
    def from_settings(cls, settings: Settings) -> "AuthService":
        return cls(
            hasher=PasswordHasher.from_settings(settings),
            tokens=AccessTokenService.from_settings(settings),
            sessions=SessionPolicy(
                ttl=timedelta(days=settings.refresh_token_ttl_days),
                max_session=timedelta(days=settings.refresh_session_max_days),
            ),
            max_failed_attempts=settings.login_max_failed_attempts,
            lockout=timedelta(minutes=settings.login_lockout_minutes),
            self_registration_enabled=settings.self_registration_enabled,
        )

    # --- Registration -------------------------------------------------------------

    def register(
        self, session: Session, *, email: str, password: str, display_name: str | None
    ) -> None:
        """Create a standard account, or do nothing if the e-mail is taken.

        Raises InvalidEmailError or PasswordPolicyError for invalid input.
        A taken address is not reported: the caller answers both cases the
        same way, so registration cannot be used to discover accounts. The
        password is hashed in both cases, so timing does not tell either.
        New accounts always get only the default role; the request cannot
        choose roles.
        """
        if not self.self_registration_enabled:
            raise RegistrationDisabledError()
        try:
            with session.begin():
                user = create_user(
                    session,
                    email=email,
                    password=password,
                    hasher=self.hasher,
                    display_name=display_name,
                )
        except EmailAlreadyRegisteredError:
            security_log.info("registration_duplicate_email")
            return
        security_log.info("user_registered", extra={"user_id": str(user.id)})

    # --- Login --------------------------------------------------------------------

    def login(
        self, session: Session, *, email: str, password: str, now: datetime | None = None
    ) -> TokenPair:
        """Check credentials and start a session, or raise InvalidCredentialsError."""
        now = now or datetime.now(UTC)
        candidate = self._find_candidate(session, email)

        if candidate is None:
            self.hasher.verify_dummy(password)
            security_log.info("login_failed", extra={"reason": "unknown_account"})
            raise InvalidCredentialsError()

        user_id = str(candidate.id)
        if candidate.locked_until is not None and candidate.locked_until > now:
            self.hasher.verify_dummy(password)
            security_log.warning("login_failed", extra={"reason": "locked", "user_id": user_id})
            raise InvalidCredentialsError()

        if not self.hasher.verify(candidate.password_hash, password):
            self._record_failure(session, candidate.id, now)
            raise InvalidCredentialsError()

        if candidate.status is not AccountStatus.ACTIVE:
            security_log.warning("login_failed", extra={"reason": "disabled", "user_id": user_id})
            raise InvalidCredentialsError()

        refresh = self._record_success(session, candidate, password, now)
        if refresh is None:
            # Locked or deactivated between reading and writing.
            security_log.warning("login_failed", extra={"reason": "state_changed", "user_id": user_id})
            raise InvalidCredentialsError()

        security_log.info("login_succeeded", extra={"user_id": user_id})
        return TokenPair(access=self.tokens.issue(candidate.id, now=now), refresh=refresh)

    def _find_candidate(self, session: Session, email: str) -> _LoginCandidate | None:
        try:
            normalized = normalize_email(email)
        except InvalidEmailError:
            return None
        with session.begin():
            row = session.execute(
                select(User.id, User.password_hash, User.status, User.locked_until).where(
                    User.email == normalized
                )
            ).one_or_none()
        return None if row is None else _LoginCandidate(*row)

    def _record_failure(self, session: Session, user_id: uuid.UUID, now: datetime) -> None:
        reaches_limit = User.failed_login_count + 1 >= self.max_failed_attempts
        lock_until = now + self.lockout
        with session.begin():
            locked_until = session.execute(
                update(User)
                .where(User.id == user_id, _not_locked(now))
                .values(
                    failed_login_count=case((reaches_limit, 0), else_=User.failed_login_count + 1),
                    locked_until=case((reaches_limit, lock_until), else_=User.locked_until),
                )
                .returning(User.locked_until)
            ).scalar_one_or_none()
        security_log.info("login_failed", extra={"reason": "bad_password", "user_id": str(user_id)})
        if locked_until == lock_until:
            security_log.warning(
                "account_locked",
                extra={"user_id": str(user_id), "lockout_minutes": self.lockout.total_seconds() / 60},
            )

    def _record_success(
        self, session: Session, candidate: _LoginCandidate, password: str, now: datetime
    ) -> IssuedRefreshToken | None:
        """Reset the failure count and start a session, in one transaction."""
        values: dict[str, object] = {"failed_login_count": 0, "locked_until": None, "last_login_at": now}
        if self.hasher.needs_rehash(candidate.password_hash):
            # Upgrade the stored hash to the current cost settings.
            values["password_hash"] = self.hasher.hash(password)
        with session.begin():
            updated = session.execute(
                update(User)
                .where(
                    User.id == candidate.id,
                    User.status == AccountStatus.ACTIVE,
                    # Not if the password was changed in the meantime.
                    User.password_hash == candidate.password_hash,
                    _not_locked(now),
                )
                .values(**values)
                .returning(User.id)
            ).scalar_one_or_none()
            refresh = (
                None
                if updated is None
                else sessions.start_session(session, candidate.id, self.sessions, now)
            )
        if updated is not None and "password_hash" in values:
            security_log.info("password_rehashed", extra={"user_id": str(candidate.id)})
        return refresh

    # --- Sessions -------------------------------------------------------------------

    def refresh(self, session: Session, refresh_token: str, now: datetime | None = None) -> TokenPair:
        """Rotate a refresh token and issue a new access token.

        Raises sessions.InvalidRefreshTokenError (reuse revokes the session).
        """
        now = now or datetime.now(UTC)
        refresh = sessions.rotate(session, refresh_token, self.sessions, now)
        return TokenPair(access=self.tokens.issue(refresh.user_id, now=now), refresh=refresh)

    def logout(self, session: Session, refresh_token: str, now: datetime | None = None) -> None:
        """End the session the refresh token belongs to. Unknown tokens are ignored."""
        with session.begin():
            user_id = sessions.revoke_family_of(session, refresh_token, now or datetime.now(UTC))
        if user_id is not None:
            security_log.info("logout", extra={"user_id": str(user_id)})

    def logout_all(self, session: Session, user_id: uuid.UUID, now: datetime | None = None) -> None:
        """End every session of the user and invalidate all their access tokens."""
        now = now or datetime.now(UTC)
        with session.begin():
            session.execute(update(User).where(User.id == user_id).values(tokens_valid_after=now))
            revoked = sessions.revoke_all_for_user(session, user_id, RevocationReason.LOGOUT_ALL, now)
        security_log.warning(
            "logout_all", extra={"user_id": str(user_id), "sessions_revoked": revoked}
        )

    def change_password(
        self,
        session: Session,
        user_id: uuid.UUID,
        *,
        current_password: str,
        new_password: str,
        now: datetime | None = None,
    ) -> TokenPair:
        """Change the password, sign out every other session and start a new one.

        A wrong current password counts towards the login lockout, so a
        stolen access token cannot be used to guess the password.
        """
        now = now or datetime.now(UTC)
        with session.begin():
            row = session.execute(
                select(User.email, User.password_hash, User.status, User.locked_until).where(
                    User.id == user_id
                )
            ).one_or_none()
        if row is None or row.status is not AccountStatus.ACTIVE:
            raise InvalidCurrentPasswordError()
        if row.locked_until is not None and row.locked_until > now:
            raise AccountLockedError()
        if not self.hasher.verify(row.password_hash, current_password):
            self._record_failure(session, user_id, now)
            raise InvalidCurrentPasswordError()

        new_normalized = validate_new_password(new_password, email=row.email)
        if new_normalized == normalize_password(current_password):
            raise PasswordUnchangedError()
        new_hash = self.hasher.hash(new_normalized)

        with session.begin():
            changed = session.execute(
                update(User)
                .where(User.id == user_id, User.password_hash == row.password_hash)
                .values(
                    password_hash=new_hash,
                    password_changed_at=now,
                    tokens_valid_after=now,
                    failed_login_count=0,
                    locked_until=None,
                )
                .returning(User.id)
            ).scalar_one_or_none()
            if changed is None:  # changed concurrently by another request
                raise InvalidCurrentPasswordError()
            revoked = sessions.revoke_all_for_user(
                session, user_id, RevocationReason.PASSWORD_CHANGED, now
            )
            refresh = sessions.start_session(session, user_id, self.sessions, now)
        security_log.warning(
            "password_changed", extra={"user_id": str(user_id), "sessions_revoked": revoked}
        )
        return TokenPair(access=self.tokens.issue(user_id, now=now), refresh=refresh)

    # --- Per-request identity -------------------------------------------------------

    def load_principal(
        self, session: Session, user_id: uuid.UUID, token_issued_at: datetime
    ) -> Principal | None:
        """The current roles and permissions of an active user, or None.

        Returns None if the account no longer exists, is not active, or the
        token was issued before the account's ``tokens_valid_after``.
        """
        with session.begin():
            row = session.execute(
                select(User.status, User.tokens_valid_after).where(User.id == user_id)
            ).one_or_none()
            if row is None or row.status is not AccountStatus.ACTIVE:
                return None
            if row.tokens_valid_after is not None and token_issued_at < truncate_to_milliseconds(
                row.tokens_valid_after
            ):
                return None
            grants = session.execute(
                select(Role.name, PermissionRecord.code)
                .select_from(UserRole)
                .join(Role, Role.id == UserRole.role_id)
                .outerjoin(RolePermission, RolePermission.role_id == Role.id)
                .outerjoin(PermissionRecord, PermissionRecord.id == RolePermission.permission_id)
                .where(UserRole.user_id == user_id)
            ).all()
        roles = {role for role, _ in grants}
        codes = {code for _, code in grants if code is not None}
        return Principal.from_grants(user_id, roles, codes)


def _not_locked(now: datetime) -> ColumnElement[bool]:
    return or_(User.locked_until.is_(None), User.locked_until <= now)
