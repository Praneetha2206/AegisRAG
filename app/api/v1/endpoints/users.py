"""User administration endpoints.

Coarse access is checked here with permissions (never role names); the
rules that depend on the data (self-modification, delegation and target
ceilings, last administrator) are enforced in ``app.services.user_admin``.
Unknown user IDs answer 404.
"""

import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Response, status

from app.api.deps import DbSession, require_permissions
from app.db.models import User
from app.schemas.errors import ErrorResponse
from app.schemas.users import UserPageResponse, UserResponse, UserUpdateRequest
from app.security.permissions import Permission
from app.security.principal import Principal
from app.services import user_admin

router = APIRouter()

ERRORS = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
}
RoleNamePath = Annotated[str, Path(max_length=50)]


def to_response(user: User) -> UserResponse:
    now = datetime.now(UTC)
    return UserResponse(
        id=user.id,
        email=user.email,
        display_name=user.display_name,
        status=user.status,
        roles=[role.name for role in user.roles],
        locked=user.locked_until is not None and user.locked_until > now,
        created_at=user.created_at,
        last_login_at=user.last_login_at,
    )


@router.get("", response_model=UserPageResponse, summary="List users", responses=ERRORS)
def list_users(
    _: Annotated[Principal, Depends(require_permissions(Permission.USERS_READ))],
    session: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> UserPageResponse:
    page = user_admin.list_users(session, limit=limit, offset=offset)
    return UserPageResponse(
        items=[to_response(user) for user in page.items], total=page.total, limit=limit, offset=offset
    )


@router.get("/{user_id}", response_model=UserResponse, summary="Get a user", responses=ERRORS)
def get_user(
    user_id: uuid.UUID,
    _: Annotated[Principal, Depends(require_permissions(Permission.USERS_READ))],
    session: DbSession,
) -> UserResponse:
    return to_response(user_admin.get_user(session, user_id))


@router.patch(
    "/{user_id}",
    response_model=UserResponse,
    summary="Change a user's status or display name",
    responses={**ERRORS, 409: {"model": ErrorResponse}},
)
def update_user(
    user_id: uuid.UUID,
    body: UserUpdateRequest,
    actor: Annotated[Principal, Depends(require_permissions(Permission.USERS_MANAGE))],
    session: DbSession,
) -> UserResponse:
    changes: dict[str, object] = {}
    if "status" in body.model_fields_set:
        changes["status"] = body.status
    if "display_name" in body.model_fields_set:
        changes["display_name"] = body.display_name
    user = user_admin.update_user(session, actor, user_id, **changes)  # type: ignore[arg-type]
    return to_response(user)


@router.post(
    "/{user_id}/unlock",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Clear a login lockout",
    responses=ERRORS,
)
def unlock_user(
    user_id: uuid.UUID,
    actor: Annotated[Principal, Depends(require_permissions(Permission.USERS_MANAGE))],
    session: DbSession,
) -> Response:
    user_admin.unlock_user(session, actor, user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.put(
    "/{user_id}/roles/{role_name}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Assign a role (no change if already assigned)",
    responses=ERRORS,
)
def assign_role(
    user_id: uuid.UUID,
    role_name: RoleNamePath,
    actor: Annotated[Principal, Depends(require_permissions(Permission.ROLES_ASSIGN))],
    session: DbSession,
) -> Response:
    user_admin.assign_role(session, actor, user_id, role_name)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete(
    "/{user_id}/roles/{role_name}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Remove a role (no change if not assigned)",
    responses={**ERRORS, 409: {"model": ErrorResponse}},
)
def remove_role(
    user_id: uuid.UUID,
    role_name: RoleNamePath,
    actor: Annotated[Principal, Depends(require_permissions(Permission.ROLES_ASSIGN))],
    session: DbSession,
) -> Response:
    user_admin.remove_role(session, actor, user_id, role_name)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
