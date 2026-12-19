"""ORM models.

Import every model module here, so that importing ``app.db.models``
registers all tables on ``Base.metadata``. Alembic relies on this to
autogenerate migrations.

Implemented: users, roles, permissions and their assignments, and refresh
tokens. Planned, each in its own module and milestone: documents with
per-document permissions, document content and chunks (ingestion), then
audit events. PostgreSQL is the
authoritative source for users, roles, document ownership and access
control; ChromaDB will only hold embeddings and must never be used to make
permission decisions.
"""

from app.db.base import Base
from app.db.models.rbac import PermissionRecord, Role, RolePermission, UserRole
from app.db.models.refresh_token import RefreshToken, RevocationReason
from app.db.models.user import User

__all__ = [
    "Base",
    "PermissionRecord",
    "RefreshToken",
    "RevocationReason",
    "Role",
    "RolePermission",
    "User",
    "UserRole",
]
