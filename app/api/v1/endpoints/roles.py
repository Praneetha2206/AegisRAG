"""Role and permission-catalogue endpoints.

``roles:read`` to view, ``roles:manage`` to change. The rules that depend
on the data (immutable admin role, system roles, delegation ceiling, roles
in use) are enforced in ``app.services.roles``.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Response, status

from app.api.deps import DbSession, require_permissions
from app.schemas.errors import ErrorResponse
from app.schemas.users import (
    PermissionResponse,
    RoleCreateRequest,
    RoleResponse,
    RoleUpdateRequest,
)
from app.security.permissions import Permission
from app.security.principal import Principal
from app.services import roles as role_service
from app.services.roles import RoleView

roles_router = APIRouter()
permissions_router = APIRouter()

ERRORS = {401: {"model": ErrorResponse}, 403: {"model": ErrorResponse}}
CHANGE_ERRORS = {
    **ERRORS,
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
}
RoleNamePath = Annotated[str, Path(max_length=50)]
CanRead = Annotated[Principal, Depends(require_permissions(Permission.ROLES_READ))]
CanManage = Annotated[Principal, Depends(require_permissions(Permission.ROLES_MANAGE))]


def to_response(view: RoleView) -> RoleResponse:
    return RoleResponse(
        name=view.role.name,
        description=view.role.description,
        is_system=view.role.is_system,
        permissions=view.permissions,
        member_count=view.member_count,
        created_at=view.role.created_at,
        updated_at=view.role.updated_at,
    )


@permissions_router.get(
    "", response_model=list[PermissionResponse], summary="The permission catalogue", responses=ERRORS
)
def list_permissions(_: CanRead, session: DbSession) -> list[PermissionResponse]:
    return [PermissionResponse.model_validate(p) for p in role_service.list_permissions(session)]


@roles_router.get("", response_model=list[RoleResponse], summary="List roles", responses=ERRORS)
def list_roles(_: CanRead, session: DbSession) -> list[RoleResponse]:
    return [to_response(view) for view in role_service.list_roles(session)]


@roles_router.get(
    "/{name}", response_model=RoleResponse, summary="Get a role",
    responses={**ERRORS, 404: {"model": ErrorResponse}},
)
def get_role(name: RoleNamePath, _: CanRead, session: DbSession) -> RoleResponse:
    return to_response(role_service.get_role(session, name))


@roles_router.post(
    "", response_model=RoleResponse, status_code=status.HTTP_201_CREATED,
    summary="Create a role", responses=CHANGE_ERRORS,
)
def create_role(body: RoleCreateRequest, actor: CanManage, session: DbSession) -> RoleResponse:
    view = role_service.create_role(
        session, actor, name=body.name, description=body.description,
        permissions=[permission.value for permission in body.permissions],
    )
    return to_response(view)


@roles_router.patch(
    "/{name}", response_model=RoleResponse, summary="Change a role", responses=CHANGE_ERRORS
)
def update_role(
    name: RoleNamePath, body: RoleUpdateRequest, actor: CanManage, session: DbSession
) -> RoleResponse:
    view = role_service.update_role(
        session, actor, name,
        description=body.description,
        update_description="description" in body.model_fields_set,
        permissions=(
            None if body.permissions is None else [p.value for p in body.permissions]
        ),
    )
    return to_response(view)


@roles_router.delete(
    "/{name}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a role",
    responses=CHANGE_ERRORS,
)
def delete_role(name: RoleNamePath, actor: CanManage, session: DbSession) -> Response:
    role_service.delete_role(session, actor, name)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
