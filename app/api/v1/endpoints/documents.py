"""Document and document-permission endpoints.

Every decision is made by ``app.services.document_access`` from PostgreSQL:
404 when the caller has no access (indistinguishable from a missing
document), 403 when the access level is too low. Uploads, processing,
content and chunks are handled by ``app.services.ingestion``.
"""

import uuid
from collections.abc import Iterator
from typing import Annotated, BinaryIO
from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, Depends, Path, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from starlette.datastructures import UploadFile

from app.api.deps import (
    CurrentPrincipal,
    DbSession,
    Ingestion,
    limit_upload_size,
    require_permissions,
)
from app.core.errors import ApiError
from app.db.models import DocumentSource
from app.rag.formats import MEDIA_TYPES
from app.schemas.documents import (
    AclResponse,
    ChunkPageResponse,
    ChunkResponse,
    DocumentCreateRequest,
    DocumentPageResponse,
    DocumentResponse,
    DocumentUpdateRequest,
    GrantRequest,
    GrantResponse,
    IngestionResponse,
    OwnershipTransferRequest,
    level_from_name,
    level_name,
)
from app.schemas.errors import ErrorResponse
from app.security.permissions import Permission
from app.security.principal import Principal
from app.services import documents as document_service
from app.services.documents import DocumentView
from app.services.ingestion import ERROR_MESSAGES

router = APIRouter()

ERRORS = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
}
RoleNamePath = Annotated[str, Path(max_length=50)]
NO_CONTENT = status.HTTP_204_NO_CONTENT


def ingestion_response(source: DocumentSource | None) -> IngestionResponse | None:
    if source is None:
        return None
    return IngestionResponse(
        status=source.status.value,
        file_format=source.file_format.value,
        media_type=MEDIA_TYPES[source.file_format],
        original_filename=source.original_filename,
        size_bytes=source.size_bytes,
        content_sha256=source.content_sha256,
        attempts=source.attempts,
        error_code=None if source.error_code is None else source.error_code.value,
        error_message=None if source.error_code is None else ERROR_MESSAGES[source.error_code],
        page_count=source.page_count,
        character_count=source.character_count,
        chunk_count=source.chunk_count,
        uploaded_at=source.created_at,
        processed_at=source.processed_at,
        indexed_at=source.indexed_at,
    )


def to_response(view: DocumentView) -> DocumentResponse:
    return DocumentResponse(
        id=view.document.id,
        title=view.document.title,
        owner_id=view.document.owner_id,
        access_level=level_name(view.access_level),
        can_manage=view.can_manage,
        created_at=view.document.created_at,
        updated_at=view.document.updated_at,
        ingestion=ingestion_response(view.document.source),
    )


def schedule_processing(
    request: Request, background: BackgroundTasks, ingestion: Ingestion, document_id: uuid.UUID
) -> None:
    """Process after the response is sent, unless a separate worker does it."""
    if request.app.state.settings.ingestion_auto_process:
        background.add_task(ingestion.process, request.app.state.database, document_id)


UPLOAD_FIELDS = frozenset({"file", "title"})

UPLOAD_REQUEST_BODY = {
    "required": True,
    "content": {
        "multipart/form-data": {
            "schema": {
                "type": "object",
                "required": ["file"],
                "properties": {
                    "file": {"type": "string", "format": "binary", "description": "PDF, DOCX or TXT"},
                    "title": {"type": "string", "maxLength": 255, "description": "Defaults to the filename"},
                },
            }
        }
    },
}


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


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a PDF, DOCX or TXT file as a new document (you become its owner)",
    responses={
        **ERRORS,
        409: {"model": ErrorResponse, "description": "You already uploaded this file."},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    openapi_extra={"requestBody": UPLOAD_REQUEST_BODY},
)
async def upload_document(
    request: Request,
    background: BackgroundTasks,
    # Order matters: authenticate first, then check the size, then read.
    actor: Annotated[Principal, Depends(require_permissions(Permission.DOCUMENTS_CREATE))],
    limited: Annotated[Request, Depends(limit_upload_size)],
    session: DbSession,
    ingestion: Ingestion,
) -> DocumentResponse:
    # Parsed here, after the dependencies, so that unauthenticated or
    # oversized requests are refused before their body is read, and from the
    # size-limited request. Starlette deletes its temporary upload files when
    # the block ends, or when parsing fails.
    async with limited.form(max_files=1, max_fields=1) as form:
        unexpected = set(form.keys()) - UPLOAD_FIELDS
        if unexpected:
            # Owner, permissions and anything else are never taken from the request.
            raise ApiError(422, "Only the 'file' and 'title' fields are accepted.", code="unexpected_field")
        upload = form.get("file")
        title = form.get("title")
        if not isinstance(upload, UploadFile):
            raise ApiError(422, "A file is required in the 'file' field.", code="file_required")
        if title is not None and not isinstance(title, str):
            raise ApiError(422, "The title must be text.", code="invalid_title")
        view = await run_in_threadpool(
            ingestion.upload,
            session,
            actor,
            upload.file,
            filename=upload.filename,
            media_type=upload.content_type,
            title=title,
        )
    schedule_processing(request, background, ingestion, view.document.id)
    return to_response(view)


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
def delete_document(
    document_id: uuid.UUID, actor: CurrentPrincipal, session: DbSession, ingestion: Ingestion
) -> Response:
    ingestion.delete_document(session, actor, document_id)
    return Response(status_code=NO_CONTENT)


# --- Uploaded content ----------------------------------------------------------------------


def _iterate(stream: BinaryIO) -> Iterator[bytes]:
    with stream:
        while block := stream.read(64 * 1024):
            yield block


def _content_disposition(filename: str) -> str:
    fallback = "".join(ch if ch.isascii() and ch.isprintable() and ch not in '"\\' else "_" for ch in filename)
    return f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{quote(filename, safe='')}"


@router.get(
    "/{document_id}/content",
    summary="Download the uploaded file (read)",
    response_class=StreamingResponse,
    responses={**ERRORS, 200: {"content": {"application/octet-stream": {}}}},
)
def download_content(
    document_id: uuid.UUID, actor: CurrentPrincipal, session: DbSession, ingestion: Ingestion
) -> StreamingResponse:
    content = ingestion.open_content(session, actor, document_id)
    return StreamingResponse(
        _iterate(content.stream),
        media_type=content.media_type,
        headers={
            "Content-Length": str(content.size_bytes),
            # Always a download, never rendered by the browser in our origin.
            "Content-Disposition": _content_disposition(content.filename),
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; sandbox",
            "Cache-Control": "private, no-store",
        },
    )


@router.get(
    "/{document_id}/chunks",
    response_model=ChunkPageResponse,
    summary="Text chunks of a processed document, in order (read)",
    responses={**ERRORS, 409: {"model": ErrorResponse}},
)
def list_chunks(
    document_id: uuid.UUID,
    actor: CurrentPrincipal,
    session: DbSession,
    ingestion: Ingestion,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> ChunkPageResponse:
    page = ingestion.list_chunks(session, actor, document_id, limit=limit, offset=offset)
    return ChunkPageResponse(
        items=[
            ChunkResponse(
                id=chunk.id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                content_sha256=chunk.content_sha256,
            )
            for chunk in page.items
        ],
        total=page.total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/{document_id}/processing",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Retry processing of a failed document (write)",
    responses={**ERRORS, 409: {"model": ErrorResponse}},
)
def retry_processing(
    document_id: uuid.UUID,
    request: Request,
    background: BackgroundTasks,
    actor: CurrentPrincipal,
    session: DbSession,
    ingestion: Ingestion,
) -> DocumentResponse:
    view = ingestion.request_processing(session, actor, document_id)
    schedule_processing(request, background, ingestion, document_id)
    return to_response(view)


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
