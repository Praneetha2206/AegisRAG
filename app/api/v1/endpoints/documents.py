"""Document and document-permission endpoints.

Every decision is made by ``app.services.document_access`` from PostgreSQL:
404 when the caller has no access (indistinguishable from a missing
document), 403 when the access level is too low.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Response, status

from app.api.deps import CurrentPrincipal, DbSession, require_permissions
from app.schemas.documents import (
    AclResponse,
    DocumentCreateRequest,
    DocumentPageResponse,
    DocumentResponse,
    DocumentUpdateRequest,
    GrantRequest,
    GrantResponse,
    OwnershipTransferRequest,
    level_from_name,
    level_name,
)
from app.schemas.errors import ErrorResponse
from app.security.permissions import Permission
from app.security.principal import Principal
from app.services import documents as document_service
from app.services.documents import DocumentView

router = APIRouter()

ERRORS = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
}
RoleNamePath = Annotated[str, Path(max_length=50)]
NO_CONTENT = status.HTTP_204_NO_CONTENT


def to_response(view: DocumentView) -> DocumentResponse:
    return DocumentResponse(
        id=view.document.id,
        title=view.document.title,
        owner_id=view.document.owner_id,
        access_level=level_name(view.access_level),
        can_manage=view.can_manage,
        created_at=view.document.created_at,
        updated_at=view.document.updated_at,
    )


# --- Documents -----------------------------------------------------------------------------


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a document (you become its owner)",
    responses=ERRORS,
)
def create_document(
    body: DocumentCreateRequest,
    actor: Annotated[Principal, Depends(require_permissions(Permission.DOCUMENTS_CREATE))],
    session: DbSession,
) -> DocumentResponse:
    return to_response(document_service.create_document(session, actor, title=body.title))


@router.get(
    "", response_model=DocumentPageResponse, summary="Documents you can read",
    responses={401: {"model": ErrorResponse}},
)
def list_documents(
    actor: CurrentPrincipal,
    session: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> DocumentPageResponse:
    page = document_service.list_documents(session, actor, limit=limit, offset=offset)
    return DocumentPageResponse(
        items=[to_response(item) for item in page.items], total=page.total, limit=limit, offset=offset
    )


@router.get("/{document_id}", response_model=DocumentResponse, summary="Get a document", responses=ERRORS)
def get_document(document_id: uuid.UUID, actor: CurrentPrincipal, session: DbSession) -> DocumentResponse:
    return to_response(document_service.get_document(session, actor, document_id))


@router.patch(
    "/{document_id}", response_model=DocumentResponse, summary="Rename a document (write)",
    responses=ERRORS,
)
def update_document(
    document_id: uuid.UUID, body: DocumentUpdateRequest, actor: CurrentPrincipal, session: DbSession
) -> DocumentResponse:
    view = document_service.update_document(session, actor, document_id, title=body.title)
    return to_response(view)


@router.delete(
    "/{document_id}", status_code=NO_CONTENT, summary="Delete a document (delete)", responses=ERRORS
)
def delete_document(document_id: uuid.UUID, actor: CurrentPrincipal, session: DbSession) -> Response:
    document_service.delete_document(session, actor, document_id)
    return Response(status_code=NO_CONTENT)


# --- Permissions -----------------------------------------------------------------------------


@router.get(
    "/{document_id}/permissions", response_model=AclResponse,
    summary="Who has access (managers only)", responses=ERRORS,
)
def get_permissions(document_id: uuid.UUID, actor: CurrentPrincipal, session: DbSession) -> AclResponse:
    acl = document_service.get_acl(session, actor, document_id)
    return AclResponse(
        document_id=acl.document_id,
        owner_id=acl.owner_id,
        grants=[
            GrantResponse(
                grantee_type=grant.grantee_type,  # type: ignore[arg-type]
                user_id=grant.user_id,
                user_display_name=grant.user_display_name,
                role_name=grant.role_name,
                access_level=level_name(grant.access_level),  # type: ignore[arg-type]
                granted_by_id=grant.granted_by_id,
                updated_at=grant.updated_at,
            )
            for grant in acl.grants
        ],
    )


@router.put(
    "/{document_id}/permissions/users/{user_id}", status_code=NO_CONTENT,
    summary="Give a user access, or change their level", responses=ERRORS,
)
def grant_user(
    document_id: uuid.UUID, user_id: uuid.UUID, body: GrantRequest,
    actor: CurrentPrincipal, session: DbSession,
) -> Response:
    document_service.grant_user(session, actor, document_id, user_id, level_from_name(body.access_level))
    return Response(status_code=NO_CONTENT)


@router.delete(
    "/{document_id}/permissions/users/{user_id}", status_code=NO_CONTENT,
    summary="Remove a user's access", responses=ERRORS,
)
def revoke_user(
    document_id: uuid.UUID, user_id: uuid.UUID, actor: CurrentPrincipal, session: DbSession
) -> Response:
    document_service.revoke_user(session, actor, document_id, user_id)
    return Response(status_code=NO_CONTENT)


@router.put(
    "/{document_id}/permissions/roles/{role_name}", status_code=NO_CONTENT,
    summary="Give a role access, or change its level", responses=ERRORS,
)
def grant_role(
    document_id: uuid.UUID, role_name: RoleNamePath, body: GrantRequest,
    actor: CurrentPrincipal, session: DbSession,
) -> Response:
    document_service.grant_role(session, actor, document_id, role_name, level_from_name(body.access_level))
    return Response(status_code=NO_CONTENT)


@router.delete(
    "/{document_id}/permissions/roles/{role_name}", status_code=NO_CONTENT,
    summary="Remove a role's access", responses=ERRORS,
)
def revoke_role(
    document_id: uuid.UUID, role_name: RoleNamePath, actor: CurrentPrincipal, session: DbSession
) -> Response:
    document_service.revoke_role(session, actor, document_id, role_name)
    return Response(status_code=NO_CONTENT)


@router.delete(
    "/{document_id}/permissions/me", status_code=NO_CONTENT,
    summary="Leave a document shared with you", responses={401: {"model": ErrorResponse}},
)
def leave_document(document_id: uuid.UUID, actor: CurrentPrincipal, session: DbSession) -> Response:
    """Always 204, so it reveals nothing about documents you cannot see."""
    document_service.leave(session, actor, document_id)
    return Response(status_code=NO_CONTENT)


@router.post(
    "/{document_id}/owner", status_code=NO_CONTENT,
    summary="Transfer ownership (owner, or documents:manage_any)", responses=ERRORS,
)
def transfer_ownership(
    document_id: uuid.UUID, body: OwnershipTransferRequest, actor: CurrentPrincipal, session: DbSession
) -> Response:
    document_service.transfer_ownership(
        session, actor, document_id, body.new_owner_id,
        previous_owner_access=(
            None if body.previous_owner_access is None else level_from_name(body.previous_owner_access)
        ),
    )
    return Response(status_code=NO_CONTENT)
