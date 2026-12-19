"""Authentication endpoints: registration, login, sessions and the current user.

Endpoints only translate between HTTP and the AuthService; the rules live
in ``app.services.auth``. They are ``def`` endpoints because password
hashing and database calls block: FastAPI runs them in its thread pool.
"""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Response, status

from app.api.deps import Auth, CurrentPrincipal, DbSession, rate_limited
from app.core.errors import ApiError
from app.db.models import User
from app.schemas.auth import (
    CurrentUserResponse,
    LoginRequest,
    PasswordChangeRequest,
    RefreshRequest,
    RegisterRequest,
    RegisterResponse,
    TokenResponse,
)
from app.schemas.errors import ErrorResponse
from app.security.emails import InvalidEmailError
from app.security.passwords import PasswordHasherBusyError, PasswordPolicyError
from app.services.auth import InvalidCredentialsError, RegistrationDisabledError, TokenPair
from app.services.sessions import InvalidRefreshTokenError

router = APIRouter()

INVALID_CREDENTIALS_HEADERS = {"WWW-Authenticate": "Bearer"}


def _token_response(tokens: TokenPair) -> TokenResponse:
    now = datetime.now(UTC)
    return TokenResponse(
        access_token=tokens.access.token,
        expires_in=tokens.access.expires_in_seconds,
        refresh_token=tokens.refresh.token,
        refresh_expires_in=max(0, int((tokens.refresh.expires_at - now).total_seconds())),
    )


def _server_busy() -> ApiError:
    return ApiError(
        503,
        "The server is busy. Try again shortly.",
        code="server_busy",
        headers={"Retry-After": "1"},
    )


@router.post(
    "/register",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=RegisterResponse,
    summary="Create a standard user account",
    dependencies=[Depends(rate_limited("register"))],
    responses={
        403: {"model": ErrorResponse, "description": "Self-registration is disabled."},
        422: {"model": ErrorResponse, "description": "Invalid e-mail or weak password."},
        429: {"model": ErrorResponse},
    },
)
def register(body: RegisterRequest, auth: Auth, session: DbSession) -> RegisterResponse:
    """Always answers 202 with the same message, whether or not the e-mail
    address was already registered, so it cannot be used to find accounts."""
    try:
        auth.register(
            session, email=body.email, password=body.password, display_name=body.display_name
        )
    except RegistrationDisabledError as error:
        raise ApiError(403, error.message, code="registration_disabled") from None
    except InvalidEmailError as error:
        raise ApiError(422, str(error), code="invalid_email") from None
    except PasswordPolicyError as error:
        raise ApiError(422, str(error), code="weak_password") from None
    except PasswordHasherBusyError:
        raise _server_busy() from None
    return RegisterResponse()


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Sign in and receive an access token",
    dependencies=[Depends(rate_limited("login"))],
    responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}},
)
def login(body: LoginRequest, auth: Auth, session: DbSession) -> TokenResponse:
    try:
        tokens = auth.login(session, email=body.email, password=body.password)
    except InvalidCredentialsError as error:
        raise ApiError(
            401, error.message, code="invalid_credentials", headers=INVALID_CREDENTIALS_HEADERS
        ) from None
    except PasswordHasherBusyError:
        raise _server_busy() from None
    return _token_response(tokens)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Exchange a refresh token for new tokens",
    dependencies=[Depends(rate_limited("refresh"))],
    responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}},
)
def refresh(body: RefreshRequest, auth: Auth, session: DbSession) -> TokenResponse:
    """Each refresh token works once. Presenting a used one again ends the
    whole session, because it means the token was copied."""
    try:
        return _token_response(auth.refresh(session, body.refresh_token))
    except InvalidRefreshTokenError as error:
        raise ApiError(401, error.message, code=error.code) from None


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="End the session of a refresh token",
    dependencies=[Depends(rate_limited("refresh"))],
)
def logout(body: RefreshRequest, auth: Auth, session: DbSession) -> Response:
    """Always 204, also for unknown tokens. The access token stays valid
    until it expires (at most the access-token lifetime); use
    /logout-all to invalidate access tokens too."""
    auth.logout(session, body.refresh_token)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/logout-all",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="End every session and invalidate all access tokens",
    responses={401: {"model": ErrorResponse}},
)
def logout_all(principal: CurrentPrincipal, auth: Auth, session: DbSession) -> Response:
    auth.logout_all(session, principal.user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/password",
    response_model=TokenResponse,
    summary="Change your password",
    dependencies=[Depends(rate_limited("password"))],
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse, "description": "Locked after failed attempts."},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
)
def change_password(
    body: PasswordChangeRequest, principal: CurrentPrincipal, auth: Auth, session: DbSession
) -> TokenResponse:
    """Signs out every session, including this one, and returns new tokens
    for the caller. Wrong current passwords count towards the lockout."""
    try:
        tokens = auth.change_password(
            session,
            principal.user_id,
            current_password=body.current_password,
            new_password=body.new_password,
        )
    except PasswordPolicyError as error:
        raise ApiError(422, str(error), code="weak_password") from None
    except PasswordHasherBusyError:
        raise _server_busy() from None
    return _token_response(tokens)


@router.get(
    "/me",
    response_model=CurrentUserResponse,
    summary="The signed-in user",
    responses={401: {"model": ErrorResponse}},
)
def me(principal: CurrentPrincipal, session: DbSession) -> CurrentUserResponse:
    with session.begin():
        user = session.get(User, principal.user_id)
    if user is None:  # deleted between the two queries
        raise ApiError(401, "The access token is invalid.", code="invalid_token")
    return CurrentUserResponse(
        id=user.id,
        email=user.email,
        display_name=user.display_name,
        roles=sorted(principal.roles),
        permissions=sorted(principal.permissions),
        created_at=user.created_at,
    )
