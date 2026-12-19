"""Schemas for user and role administration."""

import uuid
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.schemas.auth import DisplayName, StrictRequest
from app.security.permissions import Permission
from app.security.principal import AccountStatus

# Same rule as the roles.name CHECK constraint in the database.
RoleName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{1,49}$")]
Description = Annotated[str, StringConstraints(strip_whitespace=True, max_length=255)]


# --- Users ------------------------------------------------------------------------


class UserResponse(BaseModel):
    """An account as administrators see it. Never includes the password hash."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    display_name: str | None
    status: AccountStatus
    roles: list[str]
    locked: bool = Field(description="Temporarily locked after repeated failed logins.")
    created_at: datetime
    last_login_at: datetime | None


class UserPageResponse(BaseModel):
    items: list[UserResponse]
    total: int
    limit: int
    offset: int


class UserUpdateRequest(StrictRequest):
    """Fields to change. Omitted fields are left as they are; a display name
    of ``null`` removes it."""

    status: AccountStatus | None = None
    display_name: DisplayName | None = None

    @model_validator(mode="after")
    def _not_empty(self) -> "UserUpdateRequest":
        if not self.model_fields_set:
            raise ValueError("Provide at least one field to change.")
        if "status" in self.model_fields_set and self.status is None:
            raise ValueError("status cannot be null.")
        return self


# --- Roles and permissions -------------------------------------------------------------


class PermissionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    code: str
    description: str | None


class RoleResponse(BaseModel):
    name: str
    description: str | None
    is_system: bool
    permissions: list[str]
    member_count: int
    created_at: datetime
    updated_at: datetime


class RoleCreateRequest(StrictRequest):
    name: RoleName
    description: Description | None = None
    # Validated against the permission catalogue: unknown codes are a 422.
    permissions: Annotated[list[Permission], Field(max_length=64)] = []


class RoleUpdateRequest(StrictRequest):
    """Omitted fields are left as they are. ``permissions`` replaces the whole set."""

    description: Description | None = None
    permissions: Annotated[list[Permission], Field(max_length=64)] | None = None

    @model_validator(mode="after")
    def _not_empty(self) -> "RoleUpdateRequest":
        if not self.model_fields_set:
            raise ValueError("Provide at least one field to change.")
        if "permissions" in self.model_fields_set and self.permissions is None:
            raise ValueError("permissions cannot be null; use [] to remove all.")
        return self
