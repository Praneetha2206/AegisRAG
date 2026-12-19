"""Security events: every refusal is logged once, with consistent fields
and without personal data, passwords or tokens (decision D5).

Events go to the ``aegisrag.security`` logger; the request ID is attached
by the logging set-up, so each event can be tied to its request log line.
"""

import logging
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from app.core.config import Settings
from app.db.session import Database
from app.main import create_app
from app.services.auth import AuthService
from tests.integration.conftest import ACCOUNT_PASSWORD, Accounts
from tests.support import client_for, running

pytestmark = [pytest.mark.postgres, pytest.mark.anyio]

SECURITY = "aegisrag.security"


@pytest.fixture
def events(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO, logger=SECURITY)
    return caplog


def security_events(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == SECURITY]


def only(caplog: pytest.LogCaptureFixture, event: str) -> logging.LogRecord:
    [record] = [r for r in security_events(caplog) if r.getMessage() == event]
    return record


async def test_rbac_denial_is_logged_with_missing_permissions(
    auth_client: httpx.AsyncClient, accounts: Accounts, events: pytest.LogCaptureFixture
) -> None:
    user_id, headers = accounts.create("mallory")
    events.clear()

    response = await auth_client.get("/api/v1/users", headers=headers)

    assert response.status_code == 403
    record = only(events, "permission_denied")
    assert record.levelno == logging.WARNING
    assert record.actor_id == str(user_id)  # type: ignore[attr-defined]
    assert record.missing_permissions == ["users:read"]  # type: ignore[attr-defined]
    assert record.request_id == response.headers["x-request-id"]  # type: ignore[attr-defined]
    assert "users:read" not in response.text  # the client is not told


async def test_refused_operation_is_logged(
    auth_client: httpx.AsyncClient, accounts: Accounts, events: pytest.LogCaptureFixture
) -> None:
    admin_id, admin = accounts.create("admin", "admin", "user")
    events.clear()

    response = await auth_client.patch(f"/api/v1/users/{admin_id}", headers=admin, json={"status": "disabled"})

    assert response.status_code == 403
    record = only(events, "operation_denied")
    assert record.actor_id == str(admin_id)  # type: ignore[attr-defined]
    assert record.code == "self_modification"  # type: ignore[attr-defined]


async def test_document_denial_is_logged_once(
    auth_client: httpx.AsyncClient, accounts: Accounts, events: pytest.LogCaptureFixture
) -> None:
    _, alice = accounts.create("alice")
    admin_id, admin = accounts.create("admin", "admin", "user")
    document = (await auth_client.post("/api/v1/documents", headers=alice, json={"title": "Plan"})).json()["id"]
    events.clear()

    assert (await auth_client.get(f"/api/v1/documents/{document}", headers=admin)).status_code == 403

    denials = [r.getMessage() for r in security_events(events) if r.levelno >= logging.WARNING]
    assert denials == ["document_access_denied"]
    record = only(events, "document_access_denied")
    assert (record.actor_id, record.document_id, record.required) == (str(admin_id), document, "read")  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("token_kind", "level", "reason"),
    [
        ("tampered", logging.WARNING, "invalid"),
        ("expired", logging.INFO, "expired"),
        ("disabled_account", logging.WARNING, "account_inactive_or_revoked"),
    ],
)
async def test_rejected_access_tokens_are_logged(
    auth_client: httpx.AsyncClient, accounts: Accounts, auth: AuthService, app_database: Database,
    events: pytest.LogCaptureFixture, token_kind: str, level: int, reason: str,
) -> None:
    user_id, headers = accounts.create("bob")
    if token_kind == "tampered":
        token = headers["Authorization"][:-2] + "xx"
    elif token_kind == "expired":
        token = "Bearer " + auth.tokens.issue(user_id, now=datetime.now(UTC) - timedelta(hours=1)).token
    else:
        _, admin = accounts.create("admin", "admin", "user")
        await auth_client.patch(f"/api/v1/users/{user_id}", headers=admin, json={"status": "disabled"})
        token = headers["Authorization"]
    events.clear()

    response = await auth_client.get("/api/v1/auth/me", headers={"Authorization": token})

    assert response.status_code == 401
    record = only(events, "access_token_rejected")
    assert (record.levelno, record.reason) == (level, reason)  # type: ignore[attr-defined]
    assert token.removeprefix("Bearer ") not in str(vars(record))


async def test_rate_limiting_is_logged_without_the_client_address(
    auth_settings: Settings, app_database: Database, caplog: pytest.LogCaptureFixture
) -> None:
    app = create_app(auth_settings.model_copy(update={"auth_rate_limit_per_minute": 1}))
    caplog.set_level(logging.INFO, logger=SECURITY)
    async with running(app), client_for(app) as client:
        for _ in range(2):
            response = await client.post("/api/v1/auth/login", json={"email": "x@example.com", "password": "x" * 12})

    assert response.status_code == 429
    record = only(caplog, "rate_limit_exceeded")
    assert record.scope == "login"  # type: ignore[attr-defined]
    assert "127.0.0.1" not in str(vars(record)) and "testclient" not in str(vars(record))


async def test_events_never_contain_credentials_or_email_addresses(
    auth_client: httpx.AsyncClient, accounts: Accounts, events: pytest.LogCaptureFixture
) -> None:
    """A whole session's worth of events: register, failed and successful
    logins, refresh, password change, admin actions, sharing, logout."""
    email, new_password = "carol@example.com", "a new long passphrase"
    _, admin = accounts.create("admin", "admin", "user")
    events.clear()

    await auth_client.post("/api/v1/auth/register", json={"email": email, "password": ACCOUNT_PASSWORD, "display_name": "Carol"})
    await auth_client.post("/api/v1/auth/register", json={"email": email, "password": ACCOUNT_PASSWORD})
    await auth_client.post("/api/v1/auth/login", json={"email": email, "password": "wrong password!!"})
    tokens = (await auth_client.post("/api/v1/auth/login", json={"email": email, "password": ACCOUNT_PASSWORD})).json()
    carol = {"Authorization": f"Bearer {tokens['access_token']}"}
    refreshed = (await auth_client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})).json()
    await auth_client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})  # reuse
    me = (await auth_client.get("/api/v1/auth/me", headers=carol)).json()
    document = (await auth_client.post("/api/v1/documents", headers=carol, json={"title": "Salary review"})).json()["id"]
    await auth_client.put(f"/api/v1/documents/{document}/permissions/roles/user", headers=carol, json={"access_level": "read"})
    await auth_client.put(f"/api/v1/users/{me['id']}/roles/admin", headers=admin)
    await auth_client.post("/api/v1/auth/password", headers=carol, json={"current_password": ACCOUNT_PASSWORD, "new_password": new_password})
    await auth_client.get("/api/v1/users", headers={"Authorization": "Bearer not-a-token"})

    recorded = security_events(events)
    names = {record.getMessage() for record in recorded}
    assert {"user_registered", "registration_duplicate_email", "login_failed", "login_succeeded",
            "refresh_token_reuse_detected", "document_created", "document_access_granted",
            "role_assigned", "access_token_rejected"} <= names
    text = "\n".join(str(vars(record)) for record in recorded)
    secrets = [email, "Carol", ACCOUNT_PASSWORD, new_password, "Salary review", tokens["access_token"],
               tokens["refresh_token"], refreshed["refresh_token"], refreshed["access_token"]]
    for secret in secrets:
        assert secret not in text
    assert str(uuid.UUID(me["id"])) in text  # identified by ID instead
