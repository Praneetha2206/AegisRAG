"""Map service-layer errors to HTTP responses.

Services raise domain errors (``app.services.exceptions``); this handler
turns each category into its status code with the error's public message
and code, in the standard error body. Errors of no known category become a
generic 500, because an unmapped error is a bug.

Every refused operation (403) is logged as an ``operation_denied`` security
event, unless the raising code already logged a more specific one.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.errors import ApiError, http_exception_handler, unhandled_exception_handler
from app.services.exceptions import (
    ConflictError,
    InvalidRequestError,
    NotFoundError,
    PayloadTooLargeError,
    PermissionDeniedError,
    ServiceError,
    ServiceUnavailableError,
    UnsupportedMediaTypeError,
)

STATUS_BY_CATEGORY: tuple[tuple[type[ServiceError], int], ...] = (
    (InvalidRequestError, 422),
    (PermissionDeniedError, 403),
    (NotFoundError, 404),
    (ConflictError, 409),
    (PayloadTooLargeError, 413),
    (UnsupportedMediaTypeError, 415),
    (ServiceUnavailableError, 503),
)

security_log = logging.getLogger("aegisrag.security")


async def service_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ServiceError)
    if isinstance(exc, PermissionDeniedError) and not exc.logged_at_source:
        actor_id = getattr(request.state, "actor_id", None)
        security_log.warning(
            "operation_denied",
            extra={"actor_id": None if actor_id is None else str(actor_id), "code": exc.code},
        )
    for category, status_code in STATUS_BY_CATEGORY:
        if isinstance(exc, category):
            return await http_exception_handler(
                request, ApiError(status_code, exc.message, code=exc.code)
            )
    return await unhandled_exception_handler(request, exc)


def register_service_error_handler(app: FastAPI) -> None:
    app.add_exception_handler(ServiceError, service_error_handler)
