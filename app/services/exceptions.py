"""Domain errors raised by services.

Services never raise HTTP errors: these exceptions describe what went wrong
in domain terms, and ``app.api.errors`` maps each category to a status code.
Messages and codes are written to be safe to show to clients; they never
contain passwords, tokens, hashes or database details.
"""


class ServiceError(Exception):
    """Base class for expected, client-facing failures."""

    code = "service_error"
    # True when the raising code already logged a more specific security
    # event, so the API error handler does not log the denial again.
    logged_at_source = False

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code


class InvalidRequestError(ServiceError):
    """Well-formed input that the domain rules reject (HTTP 422)."""

    code = "invalid_request"


class PermissionDeniedError(ServiceError):
    """The caller is authenticated but may not do this (HTTP 403)."""

    code = "forbidden"


class NotFoundError(ServiceError):
    """The resource does not exist, or the caller may not know it exists (HTTP 404)."""

    code = "not_found"


class ConflictError(ServiceError):
    """The request conflicts with the current state (HTTP 409)."""

    code = "conflict"


class PayloadTooLargeError(ServiceError):
    """The submitted content exceeds a size limit (HTTP 413)."""

    code = "payload_too_large"


class UnsupportedMediaTypeError(ServiceError):
    """The submitted content is of a type that is not accepted (HTTP 415)."""

    code = "unsupported_media_type"


class ServiceUnavailableError(ServiceError):
    """A dependency such as file storage is unavailable (HTTP 503)."""

    code = "service_unavailable"


class EmailAlreadyRegisteredError(ConflictError):
    code = "email_taken"

    def __init__(self) -> None:
        super().__init__("An account with this e-mail address already exists.")


class RoleNotFoundError(NotFoundError):
    code = "role_not_found"

    def __init__(self) -> None:
        super().__init__("Role not found.")


class UserNotFoundError(NotFoundError):
    code = "user_not_found"

    def __init__(self) -> None:
        super().__init__("User not found.")
