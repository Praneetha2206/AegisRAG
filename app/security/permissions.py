"""Permission catalogue, system roles and document access levels.

The *catalogue* of permissions is defined here, in code, because endpoints
and services check for specific permissions. Which role holds which
permission is data in PostgreSQL, so roles can change without code changes.
A migration seeds the catalogue and the system roles; a test checks that the
database and this module agree.

Endpoints always check permissions, never role names.
"""

from enum import IntEnum, StrEnum


class Permission(StrEnum):
    """Granular application permissions, written as ``resource:action``."""

    USERS_READ = "users:read"
    USERS_MANAGE = "users:manage"
    ROLES_READ = "roles:read"
    ROLES_MANAGE = "roles:manage"
    ROLES_ASSIGN = "roles:assign"
    DOCUMENTS_CREATE = "documents:create"
    DOCUMENTS_READ_ANY = "documents:read_any"
    DOCUMENTS_MANAGE_ANY = "documents:manage_any"
    DOCUMENTS_QUERY = "documents:query"
    AUDIT_READ = "audit:read"


PERMISSION_DESCRIPTIONS: dict[Permission, str] = {
    Permission.USERS_READ: "View any user account.",
    Permission.USERS_MANAGE: "Activate, deactivate and edit other user accounts.",
    Permission.ROLES_READ: "View roles and the permission catalogue.",
    Permission.ROLES_MANAGE: "Create, edit and delete roles and their permissions.",
    Permission.ROLES_ASSIGN: "Assign roles to other users.",
    Permission.DOCUMENTS_CREATE: "Upload new documents (owned by the uploader).",
    Permission.DOCUMENTS_READ_ANY: "Read the content of every document. Not granted by default.",
    Permission.DOCUMENTS_MANAGE_ANY: (
        "Manage permissions and ownership of every document, without content access."
    ),
    Permission.DOCUMENTS_QUERY: (
        "Search and ask questions across the documents one may read (never others)."
    ),
    Permission.AUDIT_READ: "Read security audit events (reserved for a later milestone).",
}


class SystemRole(StrEnum):
    """Roles created by migration. They cannot be renamed or deleted."""

    ADMIN = "admin"
    USER = "user"


# Default grants for the system roles. Administrators manage documents and
# their permissions but do not read document content automatically
# (documents:read_any is deliberately excluded).
SYSTEM_ROLE_PERMISSIONS: dict[SystemRole, frozenset[Permission]] = {
    SystemRole.ADMIN: frozenset(Permission) - {Permission.DOCUMENTS_READ_ANY},
    SystemRole.USER: frozenset({Permission.DOCUMENTS_CREATE, Permission.DOCUMENTS_QUERY}),
}

# The role every new account receives.
DEFAULT_ROLE = SystemRole.USER

# The system role whose permissions cannot be changed through the API.
IMMUTABLE_ROLE = SystemRole.ADMIN


class AccessLevel(IntEnum):
    """Document access levels. Each level includes all lower levels.

    ADMIN on a document means managing who may access it. Document owners
    have ADMIN implicitly.
    """

    READ = 1
    WRITE = 2
    DELETE = 3
    ADMIN = 4
