"""The authenticated caller, as seen by authorisation code."""

import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Self

from app.security.permissions import Permission


class AccountStatus(StrEnum):
    ACTIVE = "active"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True)
class Principal:
    """An authenticated, active user with the roles and permissions loaded
    from PostgreSQL for the current request.

    Immutable and free of ORM objects, so it can be passed to services and
    never triggers database access by itself.
    """

    user_id: uuid.UUID
    roles: frozenset[str]
    permissions: frozenset[Permission]

    @classmethod
    def from_grants(
        cls, user_id: uuid.UUID, roles: Iterable[str], permission_codes: Iterable[str]
    ) -> Self:
        """Build from database values. Unknown permission codes are ignored
        (fail closed): only permissions defined in code can ever be granted."""
        known = {permission.value for permission in Permission}
        return cls(
            user_id=user_id,
            roles=frozenset(roles),
            permissions=frozenset(Permission(code) for code in permission_codes if code in known),
        )

    def has(self, permission: Permission) -> bool:
        return permission in self.permissions

    def missing(self, *required: Permission) -> frozenset[Permission]:
        """The required permissions this principal does not hold."""
        return frozenset(required) - self.permissions
