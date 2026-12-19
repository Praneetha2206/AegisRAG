"""Shared RBAC rules used by the user and role administration services.

Privilege-escalation rules
--------------------------
1. **No self-service.** Nobody changes their own status or roles: an
   administrator cannot lock themselves out by accident, and a compromised
   account cannot quietly raise its own privileges.
2. **Delegation ceiling.** A caller can only grant, revoke or edit
   permissions they hold themselves. A ``roles:assign`` holder without
   ``users:manage`` cannot hand out a role that includes ``users:manage``.
3. **Target ceiling.** A caller can only manage users whose permissions are
   all within the caller's own, so a junior manager cannot disable or demote
   an administrator.
4. **Last administrator.** The last active holder of the ``admin`` role
   cannot be disabled or lose that role. Changes that could reduce the
   number of administrators first lock the ``admin`` role row
   (``SELECT ... FOR UPDATE``), so two simultaneous changes cannot both
   pass the check and leave no administrator.
"""

import uuid
from collections.abc import Iterable

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import PermissionRecord, Role, RolePermission, User, UserRole
from app.security.permissions import IMMUTABLE_ROLE, SystemRole
from app.security.principal import AccountStatus, Principal
from app.services.exceptions import ConflictError, PermissionDeniedError


class SelfModificationError(PermissionDeniedError):
    code = "self_modification"


class InsufficientPrivilegesError(PermissionDeniedError):
    code = "insufficient_privileges"


class LastAdministratorError(ConflictError):
    code = "last_admin"

    def __init__(self) -> None:
        super().__init__("This change would leave no active administrator.")


def user_permission_codes(session: Session, user_id: uuid.UUID) -> set[str]:
    return set(
        session.scalars(
            select(PermissionRecord.code)
            .join(RolePermission, RolePermission.permission_id == PermissionRecord.id)
            .join(UserRole, UserRole.role_id == RolePermission.role_id)
            .where(UserRole.user_id == user_id)
        )
    )


def role_permission_codes(session: Session, role_id: uuid.UUID) -> set[str]:
    return set(
        session.scalars(
            select(PermissionRecord.code)
            .join(RolePermission, RolePermission.permission_id == PermissionRecord.id)
            .where(RolePermission.role_id == role_id)
        )
    )


def ensure_not_self(actor: Principal, target_id: uuid.UUID, message: str) -> None:
    if actor.user_id == target_id:
        raise SelfModificationError(message)


def ensure_within_ceiling(actor: Principal, codes: Iterable[str], message: str) -> None:
    """Rule 2: every permission involved must be one the actor holds."""
    if not set(codes) <= set(actor.permissions):
        raise InsufficientPrivilegesError(message)


def ensure_can_manage_user(session: Session, actor: Principal, target_id: uuid.UUID) -> None:
    """Rule 3: the target's permissions must all be within the actor's."""
    ensure_within_ceiling(
        actor,
        user_permission_codes(session, target_id),
        "You cannot manage a user who has permissions you do not have.",
    )


def lock_admin_role(session: Session) -> Role:
    """Rule 4: serialise changes that could reduce the number of administrators."""
    return session.scalars(
        select(Role).where(Role.name == SystemRole.ADMIN.value).with_for_update()
    ).one()


def ensure_another_active_admin(session: Session, admin_role: Role, user_id: uuid.UUID) -> None:
    """Rule 4: raise unless an active administrator other than ``user_id`` remains."""
    others = session.scalar(
        select(func.count())
        .select_from(UserRole)
        .join(User, User.id == UserRole.user_id)
        .where(
            UserRole.role_id == admin_role.id,
            UserRole.user_id != user_id,
            User.status == AccountStatus.ACTIVE,
        )
    )
    if not others:
        raise LastAdministratorError()


def is_immutable_role(role: Role) -> bool:
    return role.name == IMMUTABLE_ROLE.value
