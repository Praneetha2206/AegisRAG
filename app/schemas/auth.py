"""Request and response schemas for authentication.

Request models forbid unknown fields, so a client cannot slip in extra
attributes such as ``roles`` or ``is_admin`` (mass assignment). Detailed
e-mail and password rules live in ``app.security``; the limits here only
bound the size of what is accepted.
"""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Raw input limits, checked before any processing. The password policy
# (12 to 128 characters after normalisation) is applied by the service.
EmailInput = Annotated[str, StringConstraints(min_length=1, max_length=320)]
PasswordInput = Annotated[str, StringConstraints(min_length=1, max_length=1024)]
RefreshTokenInput = Annotated[str, StringConstraints(min_length=1, max_length=128)]
DisplayName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RegisterRequest(StrictRequest):
    email: EmailInput
    password: PasswordInput
    display_name: DisplayName | None = None


class RegisterResponse(BaseModel):
    message: str = Field(
        default=(
            "Registration received. If this e-mail address was not already "
            "registered, the account is ready and you can sign in."
        )
    )


class LoginRequest(StrictRequest):
    email: EmailInput
    password: PasswordInput


class TokenResponse(BaseModel):
    """An access token for API calls and a refresh token for getting new ones.

    The refresh token is returned in the body for now; keep it out of
    browser storage that scripts can read. A later milestone may move it to
    an HttpOnly cookie for browser clients.
    """

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Seconds until the access token expires.")
    refresh_token: str = Field(description="Single use: each refresh returns a new one.")
    refresh_expires_in: int = Field(description="Seconds until the refresh token expires.")


class RefreshRequest(StrictRequest):
    refresh_token: RefreshTokenInput


class PasswordChangeRequest(StrictRequest):
    current_password: PasswordInput
    new_password: PasswordInput


class CurrentUserResponse(BaseModel):
    id: uuid.UUID
    email: str
    display_name: str | None
    roles: list[str]
    permissions: list[str]
    created_at: datetime
