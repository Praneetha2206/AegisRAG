"""User administration: listing, status changes, unlocking and role assignment.

Each function runs in its own transaction and enforces the rules described
in ``app.services.rbac``. The caller (``actor``) must already hold the
permission the endpoint requires; these functions add the checks that depend
on the data: self-modification, delegation and target ceilings, and the
last administrator.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, selectinload

from app.db.models import RevocationReason, Role, User, UserRole
from app.security.permissions import SystemRole
from app.security.principal import AccountStatus, Principal
from app.services import sessions
from app.services.exceptions import RoleNotFoundError, UserNotFoundError
from app.services.rbac import (
    ensure_another_active_admin,
    ensure_can_manage_user,
    ensure_not_self,
    ensure_within_ceiling,
    lock_admin_role,
    role_permission_codes,
)

security_log = logging.getLogger("aegisrag.security")

_UNSET = object()


@dataclass(frozen=True, slots=True)
class UserPage:
    items: list[User]
    total: int


def list_users(session: Session, *, limit: int, offset: int) -> UserPage:
    with session.begin():
        total = session.scalar(select(func.count()).select_from(User)) or 0
        items = session.scalars(
            select(User)
            .options(selectinload(User.roles))
            .order_by(User.created_at, User.id)
            .limit(limit)
            .offset(offset)
        ).all()
    return UserPage(items=list(items), total=total)


def get_user(session: Session, user_id: uuid.UUID) -> User:
    with session.begin():
        return _load_user(session, user_id)


def update_user(
    session: Session,
    actor: Principal,
    user_id: uuid.UUID,
    *,
    status: AccountStatus | None = None,
    display_name: str | None | object = _UNSET,
    now: datetime | None = None,
) -> User:
    """Change another user's status and/or display name."""
    now = now or datetime.now(UTC)
    with session.begin():
        target = _load_user(session, user_id)
        ensure_not_self(actor, user_id, "You cannot change your own account here.")
        ensure_can_manage_user(session, actor, user_id)

        values: dict[str, object] = {}
        if display_name is not _UNSET:
            values["display_name"] = display_name
        if status is not None and status is not target.status:
            if status is AccountStatus.DISABLED:
                admin_role = lock_admin_role(session)
                if any(role.id == admin_role.id for role in target.roles):
                    ensure_another_active_admin(session, admin_role, user_id)
                # Existing access tokens and sessions stop working at once.
                values["tokens_valid_after"] = now
                sessions.revoke_all_for_user(
                    session, user_id, RevocationReason.ACCOUNT_DISABLED, now
                )
            values["status"] = status
        if values:
            session.execute(update(User).where(User.id == user_id).values(**values))
            session.refresh(target)

    if "status" in values:
        security_log.warning(
            "user_status_changed",
            extra={"actor_id": str(actor.user_id), "user_id": str(user_id), "status": status},
        )
    return target


def unlock_user(session: Session, actor: Principal, user_id: uuid.UUID) -> None:
    """Clear a login lockout and the failed-attempt counter."""
    with session.begin():
        _load_user(session, user_id)
        ensure_can_manage_user(session, actor, user_id)
        session.execute(
            update(User)
            .where(User.id == user_id)
            .values(failed_login_count=0, locked_until=None)
        )
    security_log.info(
        "user_unlocked", extra={"actor_id": str(actor.user_id), "user_id": str(user_id)}
    )


def assign_role(session: Session, actor: Principal, user_id: uuid.UUID, role_name: str) -> bool:
    """Give a role to another user. Returns False if they already had it."""
    with session.begin():
        _load_user(session, user_id)
        ensure_not_self(actor, user_id, "You cannot change your own roles.")
        role = _load_role(session, role_name)
        _ensure_can_delegate(session, actor, role)
        ensure_can_manage_user(session, actor, user_id)
        inserted = session.execute(
            insert(UserRole)
            .values(user_id=user_id, role_id=role.id, assigned_by_id=actor.user_id)
            .on_conflict_do_nothing()
            .returning(UserRole.user_id)
        ).scalar_one_or_none()
    if inserted is not None:
        security_log.warning(
            "role_assigned",
            extra={"actor_id": str(actor.user_id), "user_id": str(user_id), "role": role.name},
        )
    return inserted is not None


def remove_role(session: Session, actor: Principal, user_id: uuid.UUID, role_name: str) -> bool:
    """Take a role away from another user. Returns False if they did not have it."""
    with session.begin():
        target = _load_user(session, user_id)
        ensure_not_self(actor, user_id, "You cannot change your own roles.")
        role = _load_role(session, role_name)
        _ensure_can_delegate(session, actor, role)
        ensure_can_manage_user(session, actor, user_id)
        if role.name == SystemRole.ADMIN.value:
            admin_role = lock_admin_role(session)
            if target.status is AccountStatus.ACTIVE:
                ensure_another_active_admin(session, admin_role, user_id)
        removed = session.execute(
            delete(UserRole)
            .where(UserRole.user_id == user_id, UserRole.role_id == role.id)
            .returning(UserRole.user_id)
        ).scalar_one_or_none()
    if removed is not None:
        security_log.warning(
            "role_removed",
            extra={"actor_id": str(actor.user_id), "user_id": str(user_id), "role": role.name},
        )
    return removed is not None


def _load_user(session: Session, user_id: uuid.UUID) -> User:
    user = session.scalars(
        select(User).where(User.id == user_id).options(selectinload(User.roles))
    ).one_or_none()
    if user is None:
        raise UserNotFoundError()
    return user


def _load_role(session: Session, name: str) -> Role:
    role = session.scalars(select(Role).where(Role.name == name)).one_or_none()
    if role is None:
        raise RoleNotFoundError()
    return role


def _ensure_can_delegate(session: Session, actor: Principal, role: Role) -> None:
    ensure_within_ceiling(
        actor,
        role_permission_codes(session, role.id),
        "You cannot assign or remove a role that has permissions you do not have.",
    )
