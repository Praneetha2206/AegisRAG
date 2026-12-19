"""PostgreSQL integration tests for the document and document-ACL API.

Focus: insecure direct object references (IDOR), access levels, sharing
escalation, and decision D3 (administrators manage document permissions
and ownership but cannot read documents).
"""

import uuid

import httpx
import pytest

from tests.integration.conftest import Accounts

pytestmark = [pytest.mark.postgres, pytest.mark.anyio]

API = "/api/v1/documents"
Headers = dict[str, str]


@pytest.fixture
def alice(accounts: Accounts) -> tuple[uuid.UUID, Headers]:
    return accounts.create("alice")


@pytest.fixture
def bob(accounts: Accounts) -> tuple[uuid.UUID, Headers]:
    return accounts.create("bob")


@pytest.fixture
def admin(accounts: Accounts) -> tuple[uuid.UUID, Headers]:
    return accounts.create("admin", "admin", "user")


@pytest.fixture
async def report(auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers]) -> str:
    response = await auth_client.post(API, headers=alice[1], json={"title": "Q3 report"})
    assert response.status_code == 201
    return response.json()["id"]


async def grant(client: httpx.AsyncClient, headers: Headers, document: str, user: uuid.UUID, level: str) -> httpx.Response:
    return await client.put(f"{API}/{document}/permissions/users/{user}", headers=headers, json={"access_level": level})


def code(response: httpx.Response) -> str:
    return response.json()["error"]["code"]


# --- Basics -------------------------------------------------------------------------------


async def test_create_and_read_own_document(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], report: str
) -> None:
    document = (await auth_client.get(f"{API}/{report}", headers=alice[1])).json()

    assert document["title"] == "Q3 report" and document["owner_id"] == str(alice[0])
    assert document["access_level"] == "admin" and document["can_manage"] is True
    listing = (await auth_client.get(API, headers=alice[1])).json()
    assert listing["total"] == 1 and listing["items"][0]["id"] == report


async def test_creating_documents_needs_the_permission(
    auth_client: httpx.AsyncClient, accounts: Accounts
) -> None:
    accounts.role("viewer", "roles:read")
    _, viewer = accounts.create("viewer", "viewer")

    response = await auth_client.post(API, headers=viewer, json={"title": "x"})

    assert response.status_code == 403


@pytest.mark.parametrize("body", [{"title": ""}, {"title": "   "}, {"title": "x" * 256}, {"title": "ok", "owner_id": str(uuid.uuid4())}])
async def test_document_validation(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], body: dict[str, object]
) -> None:
    assert (await auth_client.post(API, headers=alice[1], json=body)).status_code == 422


async def test_documents_require_authentication(auth_client: httpx.AsyncClient, report: str) -> None:
    for method, path in [("GET", API), ("POST", API), ("GET", f"{API}/{report}"), ("GET", f"{API}/{report}/permissions")]:
        assert (await auth_client.request(method, path, json={"title": "x"})).status_code == 401


# --- IDOR ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "suffix", "body"),
    [
        ("GET", "", None),
        ("PATCH", "", {"title": "hijacked"}),
        ("DELETE", "", None),
        ("GET", "/permissions", None),
        ("PUT", "/permissions/users/{bob}", {"access_level": "admin"}),
        ("PUT", "/permissions/roles/user", {"access_level": "read"}),
        ("DELETE", "/permissions/roles/user", None),
        ("POST", "/owner", {"new_owner_id": "{bob}"}),
    ],
)
async def test_strangers_get_404_identical_to_missing_documents(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers],
    report: str, method: str, suffix: str, body: dict[str, object] | None,
) -> None:
    def call(document: str) -> object:
        path = f"{API}/{document}{suffix}".replace("{bob}", str(bob[0]))
        payload = None if body is None else {k: str(v).replace("{bob}", str(bob[0])) for k, v in body.items()}
        return auth_client.request(method, path, headers=bob[1], json=payload)

    existing, missing = await call(report), await call(str(uuid.uuid4()))  # type: ignore[misc]

    assert existing.status_code == missing.status_code == 404
    assert existing.json()["error"]["code"] == missing.json()["error"]["code"] == "document_not_found"
    assert existing.json()["error"]["message"] == missing.json()["error"]["message"]
    still = (await auth_client.get(f"{API}/{report}", headers=alice[1])).json()
    assert still["title"] == "Q3 report" and still["owner_id"] == str(alice[0])


async def test_listing_never_shows_other_users_documents(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers], report: str
) -> None:
    await auth_client.post(API, headers=bob[1], json={"title": "Bob's draft"})

    bobs = (await auth_client.get(API, headers=bob[1])).json()

    assert bobs["total"] == 1 and bobs["items"][0]["title"] == "Bob's draft"
    assert report not in str(bobs)


# --- Access levels --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("level", "can_read", "can_rename", "can_delete", "can_manage"),
    [
        ("read", True, False, False, False),
        ("write", True, True, False, False),
        ("delete", True, True, True, False),
        ("admin", True, True, True, True),
    ],
)
async def test_access_levels(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers],
    report: str, level: str, can_read: bool, can_rename: bool, can_delete: bool, can_manage: bool,
) -> None:
    assert (await grant(auth_client, alice[1], report, bob[0], level)).status_code == 204

    read = await auth_client.get(f"{API}/{report}", headers=bob[1])
    manage = await auth_client.get(f"{API}/{report}/permissions", headers=bob[1])
    rename = await auth_client.patch(f"{API}/{report}", headers=bob[1], json={"title": "renamed"})
    delete = await auth_client.delete(f"{API}/{report}", headers=bob[1])

    assert read.status_code == 200 and read.json()["access_level"] == level
    assert manage.status_code == (200 if can_manage else 403)
    assert rename.status_code == (200 if can_rename else 403)
    assert delete.status_code == (204 if can_delete else 403)
    if not can_rename:
        assert code(rename) == "document_access_denied"


async def test_sharing_changes_apply_immediately(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers], report: str
) -> None:
    await grant(auth_client, alice[1], report, bob[0], "write")
    await grant(auth_client, alice[1], report, bob[0], "read")  # lowered
    assert (await auth_client.patch(f"{API}/{report}", headers=bob[1], json={"title": "x"})).status_code == 403

    assert (await auth_client.delete(f"{API}/{report}/permissions/users/{bob[0]}", headers=alice[1])).status_code == 204
    assert (await auth_client.get(f"{API}/{report}", headers=bob[1])).status_code == 404


async def test_role_based_sharing(
    auth_client: httpx.AsyncClient, accounts: Accounts, alice: tuple[uuid.UUID, Headers],
    admin: tuple[uuid.UUID, Headers], report: str,
) -> None:
    accounts.role("finance")
    carol_id, carol = accounts.create("carol")
    await auth_client.put(f"{API}/{report}/permissions/roles/finance", headers=alice[1], json={"access_level": "read"})
    assert (await auth_client.get(f"{API}/{report}", headers=carol)).status_code == 404

    await auth_client.put(f"/api/v1/users/{carol_id}/roles/finance", headers=admin[1])
    assert (await auth_client.get(f"{API}/{report}", headers=carol)).status_code == 200

    await auth_client.delete(f"/api/v1/users/{carol_id}/roles/finance", headers=admin[1])
    assert (await auth_client.get(f"{API}/{report}", headers=carol)).status_code == 404


async def test_permissions_listing(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers], report: str
) -> None:
    await grant(auth_client, alice[1], report, bob[0], "read")
    await auth_client.put(f"{API}/{report}/permissions/roles/user", headers=alice[1], json={"access_level": "read"})

    acl = (await auth_client.get(f"{API}/{report}/permissions", headers=alice[1])).json()

    assert acl["owner_id"] == str(alice[0])
    assert [(g["grantee_type"], g["role_name"] or g["user_id"], g["access_level"]) for g in acl["grants"]] == [
        ("role", "user", "read"), ("user", str(bob[0]), "read"),
    ]
    assert "email" not in str(acl)


# --- Sharing escalation -------------------------------------------------------------------------


async def test_nobody_grants_themselves_access(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers], report: str
) -> None:
    await grant(auth_client, alice[1], report, bob[0], "admin")

    response = await grant(auth_client, bob[1], report, bob[0], "read")

    assert response.status_code == 403 and code(response) == "self_modification"


@pytest.mark.parametrize("level", ["read", "write", "delete"])
async def test_non_managers_cannot_share(
    auth_client: httpx.AsyncClient, accounts: Accounts, alice: tuple[uuid.UUID, Headers],
    bob: tuple[uuid.UUID, Headers], report: str, level: str,
) -> None:
    carol_id, carol = accounts.create("carol")
    await grant(auth_client, alice[1], report, bob[0], level)

    response = await grant(auth_client, bob[1], report, carol_id, "read")

    assert response.status_code == 403
    assert (await auth_client.get(f"{API}/{report}", headers=carol)).status_code == 404


async def test_owner_needs_no_grant(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers], report: str
) -> None:
    await grant(auth_client, alice[1], report, bob[0], "admin")

    response = await grant(auth_client, bob[1], report, alice[0], "read")

    assert response.status_code == 422 and code(response) == "grantee_is_owner"


async def test_grants_to_unknown_users_and_roles(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], report: str
) -> None:
    user = await grant(auth_client, alice[1], report, uuid.uuid4(), "read")
    role = await auth_client.put(f"{API}/{report}/permissions/roles/nobody", headers=alice[1], json={"access_level": "read"})
    level = await auth_client.put(f"{API}/{report}/permissions/roles/user", headers=alice[1], json={"access_level": "owner"})

    assert (user.status_code, code(user)) == (404, "user_not_found")
    assert (role.status_code, code(role)) == (404, "role_not_found")
    assert level.status_code == 422


async def test_leaving_a_shared_document(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers], report: str
) -> None:
    await grant(auth_client, alice[1], report, bob[0], "read")

    assert (await auth_client.delete(f"{API}/{report}/permissions/me", headers=bob[1])).status_code == 204
    assert (await auth_client.get(f"{API}/{report}", headers=bob[1])).status_code == 404
    unknown = await auth_client.delete(f"{API}/{uuid.uuid4()}/permissions/me", headers=bob[1])
    assert unknown.status_code == 204


# --- Administrators (D3) ---------------------------------------------------------------------------


async def test_admin_cannot_read_but_can_manage(
    auth_client: httpx.AsyncClient, admin: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers], report: str
) -> None:
    read = await auth_client.get(f"{API}/{report}", headers=admin[1])
    rename = await auth_client.patch(f"{API}/{report}", headers=admin[1], json={"title": "x"})
    delete = await auth_client.delete(f"{API}/{report}", headers=admin[1])
    listing = (await auth_client.get(API, headers=admin[1])).json()

    for response in (read, rename, delete):
        assert response.status_code == 403 and code(response) == "document_access_denied"
    assert listing["total"] == 0

    assert (await auth_client.get(f"{API}/{report}/permissions", headers=admin[1])).status_code == 200
    assert (await grant(auth_client, admin[1], report, bob[0], "read")).status_code == 204
    assert (await auth_client.get(f"{API}/{report}", headers=bob[1])).status_code == 200


@pytest.mark.parametrize(
    ("method", "suffix", "body", "expected_code"),
    [
        ("PUT", "/permissions/users/{admin}", {"access_level": "read"}, "self_modification"),
        ("PUT", "/permissions/roles/admin", {"access_level": "read"}, "insufficient_privileges"),
        ("PUT", "/permissions/roles/user", {"access_level": "read"}, "insufficient_privileges"),
        ("POST", "/owner", {"new_owner_id": "{admin}"}, "insufficient_privileges"),
    ],
)
async def test_admin_cannot_turn_management_into_reading(
    auth_client: httpx.AsyncClient, admin: tuple[uuid.UUID, Headers], report: str,
    method: str, suffix: str, body: dict[str, object], expected_code: str,
) -> None:
    path = f"{API}/{report}{suffix}".replace("{admin}", str(admin[0]))
    payload = {k: str(v).replace("{admin}", str(admin[0])) for k, v in body.items()}

    response = await auth_client.request(method, path, headers=admin[1], json=payload)

    assert response.status_code == 403 and code(response) == expected_code
    assert (await auth_client.get(f"{API}/{report}", headers=admin[1])).status_code == 403


# --- Ownership --------------------------------------------------------------------------------------


async def test_owner_transfers_ownership_and_keeps_access(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers], report: str
) -> None:
    await grant(auth_client, alice[1], report, bob[0], "write")

    response = await auth_client.post(
        f"{API}/{report}/owner", headers=alice[1],
        json={"new_owner_id": str(bob[0]), "previous_owner_access": "read"},
    )

    assert response.status_code == 204
    as_bob = (await auth_client.get(f"{API}/{report}", headers=bob[1])).json()
    as_alice = (await auth_client.get(f"{API}/{report}", headers=alice[1])).json()
    assert as_bob["owner_id"] == str(bob[0]) and as_bob["access_level"] == "admin"
    assert as_alice["access_level"] == "read"
    acl = (await auth_client.get(f"{API}/{report}/permissions", headers=bob[1])).json()
    assert [g["user_id"] for g in acl["grants"]] == [str(alice[0])]  # bob's old grant removed


async def test_transfer_without_keeping_access(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers], report: str
) -> None:
    await auth_client.post(f"{API}/{report}/owner", headers=alice[1], json={"new_owner_id": str(bob[0])})

    assert (await auth_client.get(f"{API}/{report}", headers=alice[1])).status_code == 404


async def test_admin_can_reassign_ownership(
    auth_client: httpx.AsyncClient, admin: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers], report: str
) -> None:
    response = await auth_client.post(f"{API}/{report}/owner", headers=admin[1], json={"new_owner_id": str(bob[0])})

    assert response.status_code == 204
    assert (await auth_client.get(f"{API}/{report}", headers=bob[1])).json()["access_level"] == "admin"


async def test_document_admins_cannot_transfer_ownership(
    auth_client: httpx.AsyncClient, accounts: Accounts, alice: tuple[uuid.UUID, Headers],
    bob: tuple[uuid.UUID, Headers], report: str,
) -> None:
    carol_id, _ = accounts.create("carol")
    await grant(auth_client, alice[1], report, bob[0], "admin")

    for new_owner in (bob[0], carol_id):  # neither to themselves nor to anyone else
        response = await auth_client.post(f"{API}/{report}/owner", headers=bob[1], json={"new_owner_id": str(new_owner)})
        assert response.status_code == 403 and code(response) == "insufficient_privileges"
    assert (await auth_client.get(f"{API}/{report}", headers=alice[1])).json()["owner_id"] == str(alice[0])


async def test_transfer_only_to_active_accounts(
    auth_client: httpx.AsyncClient, admin: tuple[uuid.UUID, Headers], alice: tuple[uuid.UUID, Headers],
    bob: tuple[uuid.UUID, Headers], report: str,
) -> None:
    await auth_client.patch(f"/api/v1/users/{bob[0]}", headers=admin[1], json={"status": "disabled"})

    for target in (bob[0], uuid.uuid4()):
        response = await auth_client.post(f"{API}/{report}/owner", headers=alice[1], json={"new_owner_id": str(target)})
        assert response.status_code == 404 and code(response) == "user_not_found"
