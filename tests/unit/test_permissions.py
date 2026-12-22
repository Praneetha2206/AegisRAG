"""Unit tests for the permission catalogue, system roles and Principal."""

import uuid

import pytest

from app.security.permissions import (
    DEFAULT_ROLE,
    IMMUTABLE_ROLE,
    PERMISSION_DESCRIPTIONS,
    SYSTEM_ROLE_PERMISSIONS,
    AccessLevel,
    Permission,
    SystemRole,
)
from app.security.principal import AccountStatus, Principal


def test_permission_codes_are_resource_action_pairs() -> None:
    for permission in Permission:
        resource, _, action = permission.value.partition(":")
        assert resource and action and permission.value == permission.value.lower()


def test_every_permission_is_described() -> None:
    assert set(PERMISSION_DESCRIPTIONS) == set(Permission)


def test_admin_does_not_read_document_content_by_default() -> None:
    admin = SYSTEM_ROLE_PERMISSIONS[SystemRole.ADMIN]

    assert Permission.DOCUMENTS_READ_ANY not in admin
    assert Permission.DOCUMENTS_MANAGE_ANY in admin
    assert admin == frozenset(Permission) - {Permission.DOCUMENTS_READ_ANY}


def test_standard_users_only_create_and_query_documents() -> None:
    # documents:query only searches documents the user may already read.
    assert SYSTEM_ROLE_PERMISSIONS[SystemRole.USER] == {Permission.DOCUMENTS_CREATE, Permission.DOCUMENTS_QUERY}


def test_no_role_reads_all_documents_by_default() -> None:
    assert all(Permission.DOCUMENTS_READ_ANY not in grants for grants in SYSTEM_ROLE_PERMISSIONS.values())


def test_role_defaults() -> None:
    assert DEFAULT_ROLE is SystemRole.USER
    assert IMMUTABLE_ROLE is SystemRole.ADMIN
    assert set(SYSTEM_ROLE_PERMISSIONS) == set(SystemRole)


def test_access_levels_are_ordered() -> None:
    assert AccessLevel.READ < AccessLevel.WRITE < AccessLevel.DELETE < AccessLevel.ADMIN
    assert [level.value for level in AccessLevel] == [1, 2, 3, 4]


def test_account_statuses() -> None:
    assert {status.value for status in AccountStatus} == {"active", "disabled"}


# --- Principal ---------------------------------------------------------------------


def test_principal_from_database_values() -> None:
    user_id = uuid.uuid4()

    principal = Principal.from_grants(user_id, ["user"], ["documents:create", "users:read"])

    assert principal.user_id == user_id
    assert principal.roles == {"user"}
    assert principal.permissions == {Permission.DOCUMENTS_CREATE, Permission.USERS_READ}
    assert principal.has(Permission.USERS_READ)
    assert not principal.has(Permission.USERS_MANAGE)


def test_unknown_permission_codes_are_ignored() -> None:
    principal = Principal.from_grants(uuid.uuid4(), [], ["superuser:*", "users:read", ""])

    assert principal.permissions == {Permission.USERS_READ}


def test_missing_permissions() -> None:
    principal = Principal.from_grants(uuid.uuid4(), [], ["users:read"])

    assert principal.missing(Permission.USERS_READ) == frozenset()
    assert principal.missing(Permission.USERS_READ, Permission.USERS_MANAGE) == {
        Permission.USERS_MANAGE
    }


def test_principal_is_immutable() -> None:
    principal = Principal.from_grants(uuid.uuid4(), [], [])

    with pytest.raises(AttributeError):
        principal.permissions = frozenset(Permission)  # type: ignore[misc]
