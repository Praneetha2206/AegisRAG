"""FastAPI dependencies shared by API endpoints."""

import logging
from collections.abc import Callable, Iterator
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session
from starlette.types import Message

from app.core.errors import ApiError
from app.db.session import Database
from app.security.permissions import Permission
from app.security.principal import Principal
from app.security.rate_limit import SlidingWindowRateLimiter
from app.security.tokens import AccessTokenClaims, ExpiredTokenError, TokenError
from app.services.auth import AuthService
from app.services.ingestion import IngestionService

security_log = logging.getLogger("aegisrag.security")


def get_database(request: Request) -> Database:
    """The application's Database, created by the lifespan at start-up."""
    database: Database | None = getattr(request.app.state, "database", None)
    if database is None:
        # Becomes a generic 500 for the client; the reason is logged.
        raise RuntimeError("Database is not configured or not initialised")
    return database


def get_db_session(
    database: Annotated[Database, Depends(get_database)],
) -> Iterator[Session]:
    """One session per request; closed afterwards, rolled back on errors.

    The session does not commit automatically. Endpoints and services must
    commit explicitly (``with session.begin():``). Use it only from ``def``
    endpoints: database calls block and belong in FastAPI's thread pool.
    """
    with database.session() as session:
        yield session


DbSession = Annotated[Session, Depends(get_db_session)]


# --- Authentication ---------------------------------------------------------------

# auto_error=False: a missing or non-Bearer Authorization header is answered
# by get_current_principal with our own 401 body, not FastAPI's default.
bearer_scheme = HTTPBearer(auto_error=False, description="Access token from /auth/login.")


def get_auth_service(request: Request) -> AuthService:
    auth: AuthService | None = getattr(request.app.state, "auth", None)
    if auth is None:
        # No AEGIS_JWT_SECRET_KEY configured: fail closed.
        raise ApiError(503, "Authentication is not configured.", code="auth_not_configured")
    return auth


Auth = Annotated[AuthService, Depends(get_auth_service)]


def _unauthorized(code: str, message: str, *, invalid_token: bool) -> ApiError:
    challenge = 'Bearer error="invalid_token"' if invalid_token else "Bearer"
    return ApiError(401, message, code=code, headers={"WWW-Authenticate": challenge})


def get_access_token_claims(
    auth: Auth,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> AccessTokenClaims:
    """Verify the bearer token. Needs no database, so invalid tokens are
    rejected before a connection is taken from the pool."""
    if credentials is None:
        raise _unauthorized("not_authenticated", "Authentication required.", invalid_token=False)
    try:
        return auth.tokens.verify(credentials.credentials)
    except ExpiredTokenError:
        # Routine: clients refresh expired tokens.
        security_log.info("access_token_rejected", extra={"reason": "expired"})
        raise _unauthorized("token_expired", "The access token has expired.", invalid_token=True) from None
    except TokenError:
        # Forged, tampered, wrong issuer/audience/type, or malformed.
        security_log.warning("access_token_rejected", extra={"reason": "invalid"})
        raise _unauthorized("invalid_token", "The access token is invalid.", invalid_token=True) from None


def get_current_principal(
    request: Request,
    claims: Annotated[AccessTokenClaims, Depends(get_access_token_claims)],
    auth: Auth,
    session: DbSession,
) -> Principal:
    """The authenticated caller, with roles and permissions fresh from PostgreSQL.

    401 if the token is missing, invalid or expired, or if the account no
    longer exists, is disabled, or revoked the token. Every invalid token
    gets the same message, so a client learns nothing about why.
    """
    principal = auth.load_principal(session, claims.user_id, claims.issued_at)
    if principal is None:
        security_log.warning(
            "access_token_rejected",
            extra={"reason": "account_inactive_or_revoked", "user_id": str(claims.user_id)},
        )
        raise _unauthorized("invalid_token", "The access token is invalid.", invalid_token=True)
    # For security events logged later in the request (app.api.errors).
    request.state.actor_id = principal.user_id
    return principal


CurrentPrincipal = Annotated[Principal, Depends(get_current_principal)]


def require_permissions(*required: Permission) -> Callable[..., Principal]:
    """A dependency that admits only callers holding every listed permission.

    Endpoints check permissions, never role names, so roles stay data that
    administrators can change. The response does not say which permission
    is missing.

        @router.get("/users")
        def list_users(principal: Annotated[Principal, Depends(require_permissions(Permission.USERS_READ))]): ...
    """
    if not required:
        raise ValueError("require_permissions needs at least one permission")

    def check(principal: CurrentPrincipal) -> Principal:
        missing = principal.missing(*required)
        if missing:
            security_log.warning(
                "permission_denied",
                extra={
                    "actor_id": str(principal.user_id),
                    "missing_permissions": sorted(str(p) for p in missing),
                },
            )
            raise ApiError(
                403, "You do not have permission to perform this action.", code="forbidden"
            )
        return principal

    return check


# --- Document ingestion ---------------------------------------------------------

# Room for the multipart framing and the title field around the file.
MULTIPART_OVERHEAD_BYTES = 64 * 1024


def get_ingestion_service(request: Request) -> IngestionService:
    return request.app.state.ingestion


Ingestion = Annotated[IngestionService, Depends(get_ingestion_service)]


def limit_upload_size(request: Request, ingestion: Ingestion) -> Request:
    """The upload request, with its body size limited. Read the form from
    the returned request, never from the original one.

    Two layers:

    1. A declared ``Content-Length`` over the limit is refused before any of
       the body is read (Uvicorn never delivers more than the declared
       length).
    2. Every body byte is counted as it is received, with or without a
       declared length (chunked transfer encoding), and receiving stops with
       413 as soon as the limit is passed. At most ``limit`` bytes are ever
       read; Starlette deletes the temporary files of a form it could not
       finish.

    The file size itself is checked again, exactly, during validation.
    """
    limit = ingestion.max_upload_bytes + MULTIPART_OVERHEAD_BYTES
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            length = int(declared)
        except ValueError:
            raise ApiError(400, "Invalid Content-Length header.", code="invalid_content_length") from None
        if length < 0:
            raise ApiError(400, "Invalid Content-Length header.", code="invalid_content_length")
        if length > limit:
            raise _upload_too_large(request)

    received = 0
    upstream = request.receive

    async def receive_with_limit() -> Message:
        nonlocal received
        message = await upstream()
        if message["type"] == "http.request":
            received += len(message.get("body", b""))
            if received > limit:
                raise _upload_too_large(request)
        return message

    return Request(request.scope, receive_with_limit)


def _upload_too_large(request: Request) -> ApiError:
    actor_id = getattr(request.state, "actor_id", None)
    security_log.warning(
        "document_upload_rejected",
        extra={"actor_id": None if actor_id is None else str(actor_id), "code": "file_too_large"},
    )
    return ApiError(413, "The file exceeds the upload size limit.", code="file_too_large")


# --- Rate limiting ----------------------------------------------------------------


def get_auth_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    return request.app.state.auth_rate_limiter


def get_query_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    return request.app.state.query_rate_limiter


def query_rate_limited(
    principal: CurrentPrincipal,
    limiter: Annotated[SlidingWindowRateLimiter, Depends(get_query_rate_limiter)],
) -> None:
    """Search and questions per user (embedding and generation are costly)."""
    result = limiter.hit(f"query:{principal.user_id}")
    if not result.allowed:
        security_log.warning("rate_limit_exceeded", extra={"scope": "query", "actor_id": str(principal.user_id)})
        raise ApiError(
            429,
            "Too many requests. Try again later.",
            code="rate_limited",
            headers={"Retry-After": str(result.retry_after_seconds)},
        )


def rate_limited(scope: str) -> Callable[..., None]:
    """A dependency limiting each client IP to the configured auth rate for ``scope``."""

    def check(
        request: Request,
        limiter: Annotated[SlidingWindowRateLimiter, Depends(get_auth_rate_limiter)],
    ) -> None:
        client = request.client.host if request.client else "unknown"
        result = limiter.hit(f"{scope}:{client}")
        if not result.allowed:
            # The client address is personal data: the request ID identifies the request.
            security_log.warning("rate_limit_exceeded", extra={"scope": scope})
            raise ApiError(
                429,
                "Too many requests. Try again later.",
                code="rate_limited",
                headers={"Retry-After": str(result.retry_after_seconds)},
            )

    return check
