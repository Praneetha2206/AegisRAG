"""Map service-layer errors to HTTP responses.

Services raise domain errors (``app.services.exceptions``); this handler
turns each category into its status code with the error's public message
and code, in the standard error body. Errors of no known category become a
generic 500, because an unmapped error is a bug.
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.errors import ApiError, http_exception_handler, unhandled_exception_handler
from app.services.exceptions import (
    ConflictError,
    InvalidRequestError,
    NotFoundError,
    PermissionDeniedError,
    ServiceError,
)

STATUS_BY_CATEGORY: tuple[tuple[type[ServiceError], int], ...] = (
    (InvalidRequestError, 422),
    (PermissionDeniedError, 403),
    (NotFoundError, 404),
    (ConflictError, 409),
)


async def service_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ServiceError)
    for category, status_code in STATUS_BY_CATEGORY:
        if isinstance(exc, category):
            return await http_exception_handler(
                request, ApiError(status_code, exc.message, code=exc.code)
            )
    return await unhandled_exception_handler(request, exc)


def register_service_error_handler(app: FastAPI) -> None:
    app.add_exception_handler(ServiceError, service_error_handler)
