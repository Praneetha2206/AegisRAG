"""PostgreSQL integration tests for user and role administration.

Focus: privilege escalation. Every rule in app.services.rbac and
app.services.roles is attacked through the HTTP API with real accounts.

Accounts are created directly through the service and given access tokens
directly, which keeps the tests fast; login itself is covered elsewhere.
"""

import threading
import uuid
from collections.abc import Callable

import httpx
import pytest
from fastapi import FastAPI

from app.security.permissions import Permission
from app.security.principal import AccountStatus
from app.services import user_admin
from app.services.exceptions import ServiceError
from tests.integration.conftest import Accounts

pytestmark = [pytest.mark.postgres, pytest.mark.anyio]

API = "/api/v1"
PASSWORD = "correct horse battery staple"
ALL_ADMIN_PERMISSIONS = sorted(set(Permission) - {Permission.DOCUMENTS_READ_ANY})


@pytest.fixture
def admin(accounts: Accounts) -> tuple[uuid.UUID, dict[str, str]]:
    return accounts.create("admin", "admin", "user")


@pytest.fixture
def superuser(accounts: Accounts) -> tuple[uuid.UUID, dict[str, str]]:
    """Every admin permission, but through a custom role, not the admin role.

    Needed to reach the last-administrator rule: an actual administrator is
    themselves an active admin, so the target is never the last one.
    """
    accounts.role("superuser", *ALL_ADMIN_PERMISSIONS)
    return accounts.create("super", "superuser")


def error_code(response: httpx.Response) -> str:
    return response.json()["error"]["code"]


async def me(client: httpx.AsyncClient, headers: dict[str, str]) -> httpx.Response:
    return await client.get(f"{API}/auth/me", headers=headers)


# --- Coarse permission checks ------------------------------------------------------------

ADMIN_ENDPOINTS: list[tuple[str, str, dict[str, object] | None]] = [
    ("GET", "/users", None),
    ("GET", "/users/{target}", None),
    ("PATCH", "/users/{target}", {"status": "disabled"}),
    ("POST", "/users/{target}/unlock", None),
    ("PUT", "/users/{target}/roles/admin", None),
    ("DELETE", "/users/{target}/roles/user", None),
    ("GET", "/roles", None),
    ("GET", "/roles/user", None),
    ("POST", "/roles", {"name": "evil", "permissions": ["users:manage"]}),
    ("PATCH", "/roles/user", {"permissions": ["users:manage"]}),
    ("DELETE", "/roles/user", None),
    ("GET", "/permissions", None),
]


@pytest.mark.parametrize(("method", "path", "body"), ADMIN_ENDPOINTS)
async def test_standard_users_cannot_use_admin_endpoints(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]],
    method: str, path: str, body: dict[str, object] | None,
) -> None:
    attacker_id, attacker = accounts.create("mallory")
    response = await auth_client.request(
        method, API + path.format(target=admin[0]), headers=attacker, json=body
    )

    assert response.status_code == 403 and error_code(response) == "forbidden"
    # Nothing changed: still a standard user, admin still admin.
    assert (await me(auth_client, attacker)).json()["roles"] == ["user"]
    assert (await me(auth_client, admin[1])).json()["roles"] == ["admin", "user"]


@pytest.mark.parametrize(("method", "path", "body"), ADMIN_ENDPOINTS)
async def test_admin_endpoints_require_authentication(
    auth_client: httpx.AsyncClient, method: str, path: str, body: dict[str, object] | None
) -> None:
    response = await auth_client.request(method, API + path.format(target=uuid.uuid4()), json=body)

    assert response.status_code == 401


# --- Users ---------------------------------------------------------------------------


async def test_list_and_get_users(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    alice_id, _ = accounts.create("alice")

    page = (await auth_client.get(f"{API}/users?limit=1", headers=admin[1])).json()
    assert page["total"] == 2 and page["limit"] == 1 and len(page["items"]) == 1

    user = (await auth_client.get(f"{API}/users/{alice_id}", headers=admin[1])).json()
    assert user["email"] == "alice@example.com" and user["roles"] == ["user"]
    assert user["status"] == "active" and user["locked"] is False
    assert "password_hash" not in user and "argon2" not in str(page)


@pytest.mark.parametrize(
    ("path", "status_code", "code"),
    [
        (f"/users/{uuid.uuid4()}", 404, "user_not_found"),
        ("/users/not-a-uuid", 422, "validation_error"),
        ("/users?limit=1000", 422, "validation_error"),
        ("/roles/no_such_role", 404, "role_not_found"),
        ("/roles/" + "x" * 60, 422, "validation_error"),
    ],
)
async def test_lookups_of_unknown_resources(
    auth_client: httpx.AsyncClient, admin: tuple[uuid.UUID, dict[str, str]],
    path: str, status_code: int, code: str,
) -> None:
    response = await auth_client.get(API + path, headers=admin[1])

    assert response.status_code == status_code and error_code(response) == code


async def test_disable_takes_effect_immediately_and_can_be_undone(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    alice_id, alice = accounts.create("alice")
    url = f"{API}/users/{alice_id}"

    disabled = await auth_client.patch(url, headers=admin[1], json={"status": "disabled"})
    assert disabled.status_code == 200 and disabled.json()["status"] == "disabled"
    assert (await me(auth_client, alice)).status_code == 401
    login = await auth_client.post(f"{API}/auth/login", json={"email": "alice@example.com", "password": PASSWORD})
    assert login.status_code == 401

    await auth_client.patch(url, headers=admin[1], json={"status": "active"})
    assert (await me(auth_client, alice)).status_code == 401  # old tokens stay revoked
    login = await auth_client.post(f"{API}/auth/login", json={"email": "alice@example.com", "password": PASSWORD})
    assert login.status_code == 200


async def test_display_name_can_be_set_and_removed(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    alice_id, _ = accounts.create("alice")
    url = f"{API}/users/{alice_id}"

    assert (await auth_client.patch(url, headers=admin[1], json={"display_name": " Alice "})).json()["display_name"] == "Alice"
    assert (await auth_client.patch(url, headers=admin[1], json={"display_name": None})).json()["display_name"] is None


@pytest.mark.parametrize(
    "body",
    [{}, {"status": None}, {"status": "superuser"}, {"email": "new@example.com"},
     {"roles": ["admin"]}, {"password_hash": "x"}, {"failed_login_count": 0}],
)
async def test_user_update_rejects_invalid_bodies(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]],
    body: dict[str, object],
) -> None:
    alice_id, _ = accounts.create("alice")

    response = await auth_client.patch(f"{API}/users/{alice_id}", headers=admin[1], json=body)

    assert response.status_code == 422


async def test_unlock(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    alice_id, _ = accounts.create("alice")
    credentials = {"email": "alice@example.com", "password": "wrong password here"}
    for _ in range(3):
        await auth_client.post(f"{API}/auth/login", json=credentials)
    assert (await auth_client.get(f"{API}/users/{alice_id}", headers=admin[1])).json()["locked"]

    assert (await auth_client.post(f"{API}/users/{alice_id}/unlock", headers=admin[1])).status_code == 204

    login = await auth_client.post(f"{API}/auth/login", json={**credentials, "password": PASSWORD})
    assert login.status_code == 200


# --- Escalation: self-modification ---------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("PATCH", "/users/{me}", {"status": "disabled"}),
        ("PATCH", "/users/{me}", {"display_name": "Boss"}),
        ("PUT", "/users/{me}/roles/admin", None),
        ("DELETE", "/users/{me}/roles/admin", None),
    ],
)
async def test_nobody_changes_their_own_account_or_roles(
    auth_client: httpx.AsyncClient, admin: tuple[uuid.UUID, dict[str, str]],
    method: str, path: str, body: dict[str, object] | None,
) -> None:
    response = await auth_client.request(method, API + path.format(me=admin[0]), headers=admin[1], json=body)

    assert response.status_code == 403 and error_code(response) == "self_modification"


async def test_role_assigner_cannot_promote_themselves(
    auth_client: httpx.AsyncClient, accounts: Accounts
) -> None:
    accounts.role("assigner", "roles:assign")
    assigner_id, assigner = accounts.create("assigner", "assigner")

    response = await auth_client.put(f"{API}/users/{assigner_id}/roles/admin", headers=assigner)

    assert response.status_code == 403
    assert (await me(auth_client, assigner)).json()["roles"] == ["assigner"]


# --- Escalation: delegation ceiling ---------------------------------------------------------


async def test_assigner_cannot_hand_out_stronger_roles(
    auth_client: httpx.AsyncClient, accounts: Accounts
) -> None:
    # Holds everything the "user" role holds, so the target ceiling allows it.
    accounts.role("assigner", "roles:assign", "documents:create", "documents:query")
    _, assigner = accounts.create("assigner", "assigner")
    accomplice_id, accomplice = accounts.create("accomplice")

    denied = await auth_client.put(f"{API}/users/{accomplice_id}/roles/admin", headers=assigner)
    assert denied.status_code == 403 and error_code(denied) == "insufficient_privileges"
    assert (await me(auth_client, accomplice)).json()["roles"] == ["user"]

    # Within the ceiling: allowed.
    accounts.role("helper", "documents:create")
    allowed = await auth_client.put(f"{API}/users/{accomplice_id}/roles/helper", headers=assigner)
    assert allowed.status_code == 204


async def test_role_manager_cannot_create_or_widen_roles_beyond_their_own(
    auth_client: httpx.AsyncClient, accounts: Accounts
) -> None:
    accounts.role("role_manager", "roles:manage", "roles:read")
    _, manager = accounts.create("manager", "role_manager")

    created = await auth_client.post(
        f"{API}/roles", headers=manager, json={"name": "escalate", "permissions": ["users:manage"]}
    )
    assert created.status_code == 403 and error_code(created) == "insufficient_privileges"

    widened = await auth_client.patch(
        f"{API}/roles/role_manager", headers=manager,
        json={"permissions": ["roles:manage", "roles:read", "roles:assign"]},
    )
    assert widened.status_code == 403
    assert sorted((await me(auth_client, manager)).json()["permissions"]) == ["roles:manage", "roles:read"]

    ok = await auth_client.post(f"{API}/roles", headers=manager, json={"name": "viewer", "permissions": ["roles:read"]})
    assert ok.status_code == 201


async def test_role_manager_cannot_touch_roles_holding_more_than_they_have(
    auth_client: httpx.AsyncClient, accounts: Accounts
) -> None:
    accounts.role("role_manager", "roles:manage", "roles:read")
    accounts.role("auditor", "audit:read")
    _, manager = accounts.create("manager", "role_manager")

    for response in (
        await auth_client.patch(f"{API}/roles/auditor", headers=manager, json={"description": "x"}),
        await auth_client.patch(f"{API}/roles/auditor", headers=manager, json={"permissions": []}),
        await auth_client.delete(f"{API}/roles/auditor", headers=manager),
    ):
        assert response.status_code == 403 and error_code(response) == "insufficient_privileges"


async def test_nobody_can_grant_reading_all_documents_by_default(
    auth_client: httpx.AsyncClient, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    """D3: administrators do not hold documents:read_any, so they cannot
    grant it to any role either, including roles they create."""
    for response in (
        await auth_client.post(f"{API}/roles", headers=admin[1], json={"name": "reader", "permissions": ["documents:read_any"]}),
        await auth_client.patch(f"{API}/roles/user", headers=admin[1], json={"permissions": ["documents:create", "documents:read_any"]}),
    ):
        assert response.status_code == 403 and error_code(response) == "insufficient_privileges"


# --- Escalation: target ceiling ---------------------------------------------------------------


async def test_user_manager_cannot_manage_administrators(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    accounts.role("user_manager", "users:read", "users:manage", "roles:assign", "documents:create", "documents:query")
    _, manager = accounts.create("manager", "user_manager")
    alice_id, _ = accounts.create("alice")

    for response in (
        await auth_client.patch(f"{API}/users/{admin[0]}", headers=manager, json={"status": "disabled"}),
        await auth_client.post(f"{API}/users/{admin[0]}/unlock", headers=manager),
        await auth_client.delete(f"{API}/users/{admin[0]}/roles/user", headers=manager),
    ):
        assert response.status_code == 403 and error_code(response) == "insufficient_privileges"
    assert (await me(auth_client, admin[1])).status_code == 200

    allowed = await auth_client.patch(f"{API}/users/{alice_id}", headers=manager, json={"status": "disabled"})
    assert allowed.status_code == 200


# --- Last administrator ------------------------------------------------------------------------


async def test_last_admin_cannot_be_disabled_or_demoted(
    auth_client: httpx.AsyncClient, admin: tuple[uuid.UUID, dict[str, str]],
    superuser: tuple[uuid.UUID, dict[str, str]],
) -> None:
    disable = await auth_client.patch(f"{API}/users/{admin[0]}", headers=superuser[1], json={"status": "disabled"})
    demote = await auth_client.delete(f"{API}/users/{admin[0]}/roles/admin", headers=superuser[1])

    for response in (disable, demote):
        assert response.status_code == 409 and error_code(response) == "last_admin"
    assert (await me(auth_client, admin[1])).json()["roles"] == ["admin", "user"]


async def test_disabled_admins_do_not_count(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]],
    superuser: tuple[uuid.UUID, dict[str, str]],
) -> None:
    second_id, _ = accounts.create("second", "admin")
    assert (await auth_client.patch(f"{API}/users/{second_id}", headers=superuser[1], json={"status": "disabled"})).status_code == 200

    response = await auth_client.patch(f"{API}/users/{admin[0]}", headers=superuser[1], json={"status": "disabled"})

    assert response.status_code == 409


async def test_admin_can_be_demoted_when_another_remains(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    second_id, second = accounts.create("second", "admin")

    assert (await auth_client.delete(f"{API}/users/{second_id}/roles/admin", headers=admin[1])).status_code == 204
    assert "users:manage" not in (await me(auth_client, second)).json()["permissions"]


@pytest.mark.parametrize("action", ["disable", "demote"])
async def test_two_admins_removing_each_other_at_once_leave_one(
    auth_app: FastAPI, accounts: Accounts, action: str
) -> None:
    first_id, _ = accounts.create("first", "admin")
    second_id, _ = accounts.create("second", "admin")
    actors = {first_id: accounts.principal(first_id), second_id: accounts.principal(second_id)}
    barrier = threading.Barrier(2)
    outcomes: list[str] = []

    def act(actor_id: uuid.UUID, target_id: uuid.UUID) -> None:
        operation: Callable[..., object] = (
            (lambda s: user_admin.update_user(s, actors[actor_id], target_id, status=AccountStatus.DISABLED))
            if action == "disable"
            else (lambda s: user_admin.remove_role(s, actors[actor_id], target_id, "admin"))
        )
        with auth_app.state.database.session() as session:
            barrier.wait()
            try:
                operation(session)
                outcomes.append("done")
            except ServiceError as error:
                outcomes.append(error.code)

    threads = [
        threading.Thread(target=act, args=(first_id, second_id)),
        threading.Thread(target=act, args=(second_id, first_id)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["done", "last_admin"]


# --- Role assignment ------------------------------------------------------------------------------


async def test_role_assignment_applies_immediately_and_is_idempotent(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    alice_id, alice = accounts.create("alice")
    url = f"{API}/users/{alice_id}/roles/admin"

    for _ in range(2):
        assert (await auth_client.put(url, headers=admin[1])).status_code == 204
    assert (await me(auth_client, alice)).json()["roles"] == ["admin", "user"]

    for _ in range(2):
        assert (await auth_client.delete(url, headers=admin[1])).status_code == 204
    assert (await me(auth_client, alice)).json()["roles"] == ["user"]


async def test_assigning_unknown_roles_or_users(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    alice_id, _ = accounts.create("alice")

    unknown_role = await auth_client.put(f"{API}/users/{alice_id}/roles/superadmin", headers=admin[1])
    unknown_user = await auth_client.put(f"{API}/users/{uuid.uuid4()}/roles/user", headers=admin[1])

    assert (unknown_role.status_code, error_code(unknown_role)) == (404, "role_not_found")
    assert (unknown_user.status_code, error_code(unknown_user)) == (404, "user_not_found")


# --- Roles ---------------------------------------------------------------------------------------


async def test_catalogue_and_roles(
    auth_client: httpx.AsyncClient, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    permissions = (await auth_client.get(f"{API}/permissions", headers=admin[1])).json()
    roles = {role["name"]: role for role in (await auth_client.get(f"{API}/roles", headers=admin[1])).json()}

    assert [p["code"] for p in permissions] == sorted(p.value for p in Permission)
    assert roles["admin"]["is_system"] and roles["admin"]["member_count"] == 1
    assert roles["admin"]["permissions"] == ALL_ADMIN_PERMISSIONS
    assert roles["user"]["permissions"] == ["documents:create", "documents:query"]


async def test_create_update_delete_role(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    created = await auth_client.post(
        f"{API}/roles", headers=admin[1],
        json={"name": "manager", "description": "Team managers", "permissions": ["users:read"]},
    )
    assert created.status_code == 201
    assert created.json()["permissions"] == ["users:read"] and not created.json()["is_system"]

    duplicate = await auth_client.post(f"{API}/roles", headers=admin[1], json={"name": "manager"})
    assert (duplicate.status_code, error_code(duplicate)) == (409, "role_exists")

    bob_id, bob = accounts.create("bob", "manager")
    updated = await auth_client.patch(
        f"{API}/roles/manager", headers=admin[1], json={"permissions": ["users:read", "roles:read"]}
    )
    assert updated.json()["permissions"] == ["roles:read", "users:read"]
    assert "roles:read" in (await me(auth_client, bob)).json()["permissions"]  # immediate

    in_use = await auth_client.delete(f"{API}/roles/manager", headers=admin[1])
    assert (in_use.status_code, error_code(in_use)) == (409, "role_in_use")

    await auth_client.delete(f"{API}/users/{bob_id}/roles/manager", headers=admin[1])
    assert (await auth_client.delete(f"{API}/roles/manager", headers=admin[1])).status_code == 204
    assert (await auth_client.get(f"{API}/roles/manager", headers=admin[1])).status_code == 404


async def test_admin_role_is_immutable_and_system_roles_permanent(
    auth_client: httpx.AsyncClient, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    for response in (
        await auth_client.patch(f"{API}/roles/admin", headers=admin[1], json={"permissions": []}),
        await auth_client.patch(f"{API}/roles/admin", headers=admin[1], json={"description": "x"}),
        await auth_client.delete(f"{API}/roles/admin", headers=admin[1]),
        await auth_client.delete(f"{API}/roles/user", headers=admin[1]),
    ):
        assert response.status_code == 403 and error_code(response) == "immutable_role"


async def test_default_role_permissions_are_configurable(
    auth_client: httpx.AsyncClient, accounts: Accounts, admin: tuple[uuid.UUID, dict[str, str]]
) -> None:
    _, alice = accounts.create("alice")

    response = await auth_client.patch(f"{API}/roles/user", headers=admin[1], json={"permissions": []})

    assert response.status_code == 200
    assert (await me(auth_client, alice)).json()["permissions"] == []


@pytest.mark.parametrize(
    "body",
    [
        {"name": "Bad Name"},
        {"name": "x"},
        {"name": "ok_name", "permissions": ["superuser:all"]},
        {"name": "ok_name", "is_system": True},
        {"name": "ok_name", "permissions": None},
    ],
)
async def test_role_creation_validation(
    auth_client: httpx.AsyncClient, admin: tuple[uuid.UUID, dict[str, str]], body: dict[str, object]
) -> None:
    response = await auth_client.post(f"{API}/roles", headers=admin[1], json=body)

    assert response.status_code == 422
