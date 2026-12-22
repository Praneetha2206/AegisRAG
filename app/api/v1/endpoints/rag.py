"""Search and question-answering endpoints.

Thin: validation by the schemas, permission and rate limit by dependencies,
everything else in ``RetrievalService`` and ``AnswerService``. Both run in
the thread pool (sync functions), because embedding and generation are
blocking HTTP calls.
"""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.deps import (
    get_access_token_claims,
    get_auth_service,
    get_database,
    query_rate_limited,
    require_permissions,
)
from app.api.rag_deps import Answering, Retrieval
from app.db.session import Database
from app.schemas.errors import ErrorResponse
from app.schemas.rag import (
    CitationResponse,
    QueryRequest,
    QueryResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from app.security.permissions import Permission
from app.security.principal import Principal
from app.security.tokens import AccessTokenClaims
from app.services.auth import AuthService

router = APIRouter()

ERRORS = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    429: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}

QueryPrincipal = Annotated[Principal, Depends(require_permissions(Permission.DOCUMENTS_QUERY))]


@router.post(
    "/search",
    response_model=SearchResponse,
    summary="Search the documents you may read",
    responses=ERRORS,
    dependencies=[Depends(query_rate_limited)],
)
def search(
    body: SearchRequest,
    principal: QueryPrincipal,
    retrieval: Retrieval,
    database: Annotated[Database, Depends(get_database)],
) -> SearchResponse:
    result = retrieval.retrieve(database, principal, body.query, top_k=body.top_k, document_ids=body.document_ids)
    return SearchResponse(
        results=[
            SearchHit(
                document_id=chunk.document_id,
                document_title=chunk.document_title,
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                score=round(1.0 - chunk.distance, 6),
                text=chunk.text,
            )
            for chunk in result.chunks
        ]
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question about the documents you may read",
    responses=ERRORS,
    dependencies=[Depends(query_rate_limited)],
)
def query(
    body: QueryRequest,
    principal: QueryPrincipal,
    answering: Answering,
    database: Annotated[Database, Depends(get_database)],
    claims: Annotated[AccessTokenClaims, Depends(get_access_token_claims)],
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> QueryResponse:
    # Reloads the caller from PostgreSQL immediately before generation.
    def load_principal(session):  # type: ignore[no-untyped-def]
        return auth.load_principal(session, claims.user_id, claims.issued_at)

    result = answering.answer(
        database, principal, load_principal, body.question, top_k=body.top_k, document_ids=body.document_ids
    )
    return QueryResponse(
        status=result.status.value,
        answer=result.answer,
        citations=[
            CitationResponse(
                label=c.label,
                document_id=c.document_id,
                document_title=c.document_title,
                chunk_id=c.chunk_id,
                chunk_index=c.chunk_index,
                page_start=c.page_start,
                page_end=c.page_end,
            )
            for c in result.citations
        ],
        incomplete=result.incomplete,
        model=result.model,
        sources_considered=result.sources_considered,
        sources_excluded=result.sources_excluded,
    )
