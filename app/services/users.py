"""User account creation and lookup.

Functions take an open session and do not commit: the caller owns the
transaction (``with session.begin():``), so several steps can succeed or
fail together.
"""

import uuid
from collections.abc import Iterable

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Role, User, UserRole
from app.security.emails import normalize_email
from app.security.passwords import PasswordHasher, validate_new_password
from app.security.permissions import DEFAULT_ROLE
from app.security.principal import AccountStatus
from app.services.exceptions import EmailAlreadyRegisteredError, RoleNotFoundError

UNIQUE_VIOLATION = "23505"
EMAIL_UNIQUE_CONSTRAINT = "uq_users_email"


def get_user_by_email(session: Session, email: str) -> User | None:
    return session.scalar(select(User).where(User.email == normalize_email(email)))


def create_user(
    session: Session,
    *,
    email: str,
    password: str,
    hasher: PasswordHasher,
    display_name: str | None = None,
    role_names: Iterable[str] = (DEFAULT_ROLE.value,),
    assigned_by_id: uuid.UUID | None = None,
) -> User:
    """Create an active account with the given roles.

    Validates the e-mail and password policy, stores only the Argon2id hash,
    and raises EmailAlreadyRegisteredError for a duplicate, including two
    simultaneous registrations (caught by the unique constraint).
    """
    normalized_email = normalize_email(email)
    new_password = validate_new_password(password, email=normalized_email)

    names = sorted(set(role_names))
    roles = session.scalars(select(Role).where(Role.name.in_(names))).all()
    if len(roles) != len(names):
        raise RoleNotFoundError()

    user = User(
        email=normalized_email,
        display_name=display_name,
        password_hash=hasher.hash(new_password),
        status=AccountStatus.ACTIVE,
    )
    try:
        # A savepoint, so a duplicate only undoes this insert, not the
        # caller's whole transaction.
        with session.begin_nested():
            session.add(user)
            session.flush()
    except IntegrityError as error:
        if _is_duplicate_email(error):
            raise EmailAlreadyRegisteredError() from None
        raise

    session.add_all(
        UserRole(user_id=user.id, role_id=role.id, assigned_by_id=assigned_by_id) for role in roles
    )
    session.flush()
    return user


def _is_duplicate_email(error: IntegrityError) -> bool:
    original = error.orig
    diag = getattr(original, "diag", None)
    return (
        getattr(original, "sqlstate", None) == UNIQUE_VIOLATION
        and getattr(diag, "constraint_name", None) == EMAIL_UNIQUE_CONSTRAINT
    )
