"""Error response schema shared by every error the API returns."""

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """One problem with the request, for example an invalid field."""

    location: list[str | int] = Field(description="Path to the invalid value.")
    message: str
    type: str


class ErrorBody(BaseModel):
    code: str = Field(description="Stable, machine-readable error code.")
    message: str = Field(description="Human-readable description, safe to show.")
    request_id: str | None = Field(description="Matches the X-Request-ID header.")
    details: list[ErrorDetail] | None = None


class ErrorResponse(BaseModel):
    """Envelope for all error responses: ``{"error": {...}}``."""

    error: ErrorBody
