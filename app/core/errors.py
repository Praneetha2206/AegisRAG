"""Error handling: one safe JSON shape for every error the API returns.

Clients always receive ``ErrorResponse`` JSON. Stack traces, exception
messages and the values a client submitted are never included; unexpected
errors are logged server-side with the request ID.

Error message policy
--------------------
Only text written *for clients* is ever shown to clients:

* Raise :class:`ApiError` to return a specific status with a public message.
  Its message is public by construction, so write it for end users.
* A plain ``HTTPException`` (from FastAPI, Starlette or a library) is
  answered with the standard reason phrase for its status (``"Forbidden"``,
  ``"Not Found"``). Its ``detail`` is never sent, because detail strings are
  easily built from internal errors, e.g. ``HTTPException(400, str(db_error))``.
* Any other exception becomes a generic 500.

Status codes and headers (``Allow``, ``WWW-Authenticate``, ``Retry-After``)
are always preserved.
"""

import logging
from collections.abc import Mapping
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.middleware import REQUEST_ID_HEADER
from app.schemas.errors import ErrorBody, ErrorDetail, ErrorResponse

logger = logging.getLogger("aegisrag.errors")


class ApiError(StarletteHTTPException):
    """An HTTP error whose message is safe to show to clients.

    Example::

        raise ApiError(403, "You do not have access to this document.",
                       code="document_access_denied")
    """

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        code: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=message, headers=headers)
        self.message = message
        self.code = code or _error_code(status_code)


def _error_code(status_code: int) -> str:
    """Turn an HTTP status into a code such as ``not_found``."""
    try:
        phrase = HTTPStatus(status_code).phrase
    except ValueError:
        return "http_error"
    return phrase.lower().replace(" ", "_").replace("-", "_").replace("'", "")


def _status_phrase(status_code: int) -> str:
    try:
        return HTTPStatus(status_code).phrase
    except ValueError:
        return "HTTP error"


def _error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    *,
    details: list[ErrorDetail] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    request_id: str | None = getattr(request.state, "request_id", None)
    body = ErrorResponse(
        error=ErrorBody(code=code, message=message, request_id=request_id, details=details)
    )
    response_headers = dict(headers or {})
    if request_id is not None:
        response_headers[REQUEST_ID_HEADER] = request_id
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json", exclude_none=True),
        headers=response_headers,
    )


async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Handle 404, 405, ApiError and any other HTTPException."""
    if isinstance(exc, ApiError):
        code, message = exc.code, exc.message
    else:
        # Never forward a plain HTTPException's detail: see the module policy.
        code, message = _error_code(exc.status_code), _status_phrase(exc.status_code)
    return _error_response(
        request,
        exc.status_code,
        code,
        message,
        # Keep headers such as Allow (405) or WWW-Authenticate (401).
        headers=exc.headers,
    )


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Report which fields are invalid without echoing the submitted values.

    FastAPI's default 422 body includes each rejected ``input``, which could
    reflect passwords or document text back into responses and logs.
    """
    details = [
        ErrorDetail(location=list(error["loc"]), message=error["msg"], type=error["type"])
        for error in exc.errors()
    ]
    return _error_response(
        request,
        HTTPStatus.UNPROCESSABLE_CONTENT,
        "validation_error",
        "The request is invalid.",
        details=details,
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return a generic 500 and log the real error server-side only.

    May run twice for one exception (UnhandledExceptionMiddleware, then
    Starlette's ServerErrorMiddleware after the re-raise); it logs only once.
    """
    if not getattr(request.state, "unhandled_exception_logged", False):
        request.state.unhandled_exception_logged = True
        logger.error(
            "unhandled_exception",
            exc_info=exc,
            extra={
                "request_id": getattr(request.state, "request_id", None),
                "method": request.method,
                "path": request.url.path,
            },
        )
    return _error_response(
        request,
        HTTPStatus.INTERNAL_SERVER_ERROR,
        "internal_error",
        "An unexpected error occurred.",
    )


class UnhandledExceptionMiddleware:
    """Answer unexpected exceptions with a generic 500 *inside* CORS.

    Starlette's ``ServerErrorMiddleware`` is always the outermost layer, so a
    500 sent from there bypasses ``CORSMiddleware`` and browsers cannot read
    it. This middleware sits just inside CORS (and the request ID
    middleware), so its 500 response gets CORS headers for allowed origins
    only, plus the request ID header.

    It re-raises the exception afterwards so the server still logs it.
    ``ServerErrorMiddleware`` then sees that a response was already sent and
    does not send another. If the response had already started (a stream
    that failed midway), nothing more can be sent: the exception is
    re-raised untouched and ``ServerErrorMiddleware`` logs it.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:
            if not response_started:
                response = await unhandled_exception_handler(Request(scope), exc)
                await response(scope, receive, send)
            raise


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, validation_exception_handler)  # type: ignore[arg-type]
    # Fallback for errors raised outside UnhandledExceptionMiddleware.
    app.add_exception_handler(Exception, unhandled_exception_handler)
