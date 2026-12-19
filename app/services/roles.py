"""Role management: the permission catalogue and custom roles.

Rules (see also ``app.services.rbac``):

* The ``admin`` role cannot be changed at all, so its permission set always
  matches the reviewed seed (in particular, never ``documents:read_any``).
* System roles cannot be deleted, and no role can be renamed: role names
  are identifiers that other records and configuration refer to.
* Delegation ceiling: a caller can only create, edit or delete a role whose
  old and new permissions are all permissions the caller holds.
* A role still assigned to users cannot be deleted (remove the assignments
  first, so nobody loses access by surprise).

Role and permission changes take effect on the next request of every
affected user, because permissions are loaded from PostgreSQL per request.
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import delete, func, insert, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import PermissionRecord, Role, RolePermission, UserRole
from app.security.principal import Principal
from app.services.exceptions import (
    ConflictError,
    InvalidRequestError,
    PermissionDeniedError,
    RoleNotFoundError,
)
from app.services.rbac import ensure_within_ceiling, is_immutable_role, role_permission_codes

security_log = logging.getLogger("aegisrag.security")

ROLE_NAME_UNIQUE_CONSTRAINT = "uq_roles_name"
CEILING_MESSAGE = "You cannot grant or change permissions you do not have."


class ImmutableRoleError(PermissionDeniedError):
    code = "immutable_role"


class RoleExistsError(ConflictError):
    code = "role_exists"

    def __init__(self) -> None:
        super().__init__("A role with this name already exists.")


class RoleInUseError(ConflictError):
    code = "role_in_use"

    def __init__(self) -> None:
        super().__init__("The role is still assigned to users. Remove those assignments first.")


class UnknownPermissionError(InvalidRequestError):
    code = "unknown_permission"

    def __init__(self) -> None:
        super().__init__("One or more permissions do not exist.")


@dataclass(frozen=True, slots=True)
class RoleView:
    role: Role
    permissions: list[str]
    member_count: int


def list_permissions(session: Session) -> list[PermissionRecord]:
    with session.begin():
        return list(session.scalars(select(PermissionRecord).order_by(PermissionRecord.code)))


def list_roles(session: Session) -> list[RoleView]:
    with session.begin():
        roles = session.scalars(select(Role).order_by(Role.name)).all()
        return [_view(session, role) for role in roles]


def get_role(session: Session, name: str) -> RoleView:
    with session.begin():
        return _view(session, _load_role(session, name))


def create_role(
    session: Session,
    actor: Principal,
    *,
    name: str,
    description: str | None,
    permissions: Iterable[str],
) -> RoleView:
    codes = set(permissions)
    try:
        with session.begin():
            permission_ids = _permission_ids(session, codes)
            ensure_within_ceiling(actor, codes, CEILING_MESSAGE)
            role = Role(name=name, description=description, is_system=False)
            session.add(role)
            session.flush()
            _grant(session, role, permission_ids)
            view = _view(session, role)
    except IntegrityError as error:
        if getattr(getattr(error.orig, "diag", None), "constraint_name", None) == ROLE_NAME_UNIQUE_CONSTRAINT:
            raise RoleExistsError() from None
        raise
    security_log.warning(
        "role_created",
        extra={"actor_id": str(actor.user_id), "role": name, "permissions": sorted(codes)},
    )
    return view


def update_role(
    session: Session,
    actor: Principal,
    name: str,
    *,
    description: str | None = None,
    update_description: bool = False,
    permissions: Iterable[str] | None = None,
) -> RoleView:
    """Change a role's description and/or replace its permission set."""
    with session.begin():
        role = _load_role(session, name, for_update=True)
        if is_immutable_role(role):
            raise ImmutableRoleError("The admin role cannot be changed.")
        current = role_permission_codes(session, role.id)
        ensure_within_ceiling(actor, current, CEILING_MESSAGE)

        changed: dict[str, object] = {}
        if update_description:
            role.description = description
        if permissions is not None:
            wanted = set(permissions)
            permission_ids = _permission_ids(session, wanted)
            ensure_within_ceiling(actor, wanted, CEILING_MESSAGE)
            removed, added = current - wanted, wanted - current
            if removed:
                session.execute(
                    delete(RolePermission).where(
                        RolePermission.role_id == role.id,
                        RolePermission.permission_id.in_(
                            select(PermissionRecord.id).where(PermissionRecord.code.in_(removed))
                        ),
                    )
                )
            _grant(session, role, {code: permission_ids[code] for code in added})
            changed = {"added": sorted(added), "removed": sorted(removed)}
        session.flush()
        view = _view(session, role)
    if changed.get("added") or changed.get("removed"):
        security_log.warning(
            "role_permissions_changed",
            extra={"actor_id": str(actor.user_id), "role": name, **changed},
        )
    return view


def delete_role(session: Session, actor: Principal, name: str) -> None:
    with session.begin():
        role = _load_role(session, name, for_update=True)
        if role.is_system:
            raise ImmutableRoleError("System roles cannot be deleted.")
        ensure_within_ceiling(actor, role_permission_codes(session, role.id), CEILING_MESSAGE)
        if _member_count(session, role) > 0:
            raise RoleInUseError()
        session.delete(role)
    security_log.warning("role_deleted", extra={"actor_id": str(actor.user_id), "role": name})


def _load_role(session: Session, name: str, *, for_update: bool = False) -> Role:
    query = select(Role).where(Role.name == name)
    if for_update:
        query = query.with_for_update()
    role = session.scalars(query).one_or_none()
    if role is None:
        raise RoleNotFoundError()
    return role


def _permission_ids(session: Session, codes: set[str]) -> dict[str, object]:
    found = dict(
        session.execute(
            select(PermissionRecord.code, PermissionRecord.id).where(PermissionRecord.code.in_(codes))
        ).all()
    )
    if len(found) != len(codes):
        raise UnknownPermissionError()
    return found


def _grant(session: Session, role: Role, permission_ids: dict[str, object]) -> None:
    if permission_ids:
        session.execute(
            insert(RolePermission),
            [{"role_id": role.id, "permission_id": pid} for pid in permission_ids.values()],
        )


def _member_count(session: Session, role: Role) -> int:
    return session.scalar(
        select(func.count()).select_from(UserRole).where(UserRole.role_id == role.id)
    ) or 0


def _view(session: Session, role: Role) -> RoleView:
    return RoleView(
        role=role,
        permissions=sorted(role_permission_codes(session, role.id)),
        member_count=_member_count(session, role),
    )
