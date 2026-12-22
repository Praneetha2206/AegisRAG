"""PostgreSQL integration tests for registration, login and the current user.

Uses the real application (lifespan, middleware, error handlers) against
the test database, with a deliberately cheap Argon2 cost for speed.
"""

import logging
import threading
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import select, update

from app.core.config import Settings
from app.db.models import Role, User, UserRole
from app.db.session import Database
from app.main import create_app
from app.security.passwords import PasswordHasher, PasswordHasherBusyError
from app.security.principal import AccountStatus
from app.services.auth import AuthService, InvalidCredentialsError
from tests.support import SettingsFactory, client_for, running

pytestmark = [pytest.mark.postgres, pytest.mark.anyio]

API = "/api/v1/auth"
EMAIL, PASSWORD = "alice@example.com", "correct horse battery staple"
GENERIC_LOGIN_ERROR = {"code": "invalid_credentials", "message": "Invalid email or password."}


@pytest.fixture
def app(auth_app: FastAPI) -> FastAPI:
    return auth_app


@pytest.fixture
def client(auth_client: httpx.AsyncClient) -> httpx.AsyncClient:
    return auth_client


async def register(client: httpx.AsyncClient, email: str = EMAIL, password: str = PASSWORD, **extra: object) -> httpx.Response:
    return await client.post(f"{API}/register", json={"email": email, "password": password, **extra})


async def login(client: httpx.AsyncClient, email: str = EMAIL, password: str = PASSWORD) -> httpx.Response:
    return await client.post(f"{API}/login", json={"email": email, "password": password})


async def token_for(client: httpx.AsyncClient, email: str = EMAIL) -> str:
    assert (await register(client, email)).status_code == 202
    response = await login(client, email)
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def user_row(database: Database, email: str = EMAIL) -> User:
    with database.session() as session:
        return session.scalars(select(User).where(User.email == email)).one()


def set_user(database: Database, email: str = EMAIL, **values: object) -> None:
    with database.session() as session, session.begin():
        session.execute(update(User).where(User.email == email).values(**values))


def assert_generic_login_failure(response: httpx.Response) -> None:
    assert response.status_code == 401
    error = response.json()["error"]
    assert {"code": error["code"], "message": error["message"]} == GENERIC_LOGIN_ERROR
    assert response.headers["www-authenticate"] == "Bearer"


# --- Happy path --------------------------------------------------------------------


async def test_register_login_me(client: httpx.AsyncClient, app_database: Database) -> None:
    registered = await register(client, "  Alice@Example.COM ", display_name=" Alice ")
    assert registered.status_code == 202

    response = await login(client, "ALICE@example.com")
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer" and body["expires_in"] == 900
    assert set(body) == {
        "access_token", "token_type", "expires_in", "refresh_token", "refresh_expires_in",
    }
    assert 7 * 86400 - 60 <= body["refresh_expires_in"] <= 7 * 86400

    me = await client.get(f"{API}/me", headers=bearer(body["access_token"]))
    assert me.status_code == 200
    profile = me.json()
    assert profile["email"] == EMAIL and profile["display_name"] == "Alice"
    assert profile["roles"] == ["user"] and profile["permissions"] == ["documents:create", "documents:query"]
    assert set(profile) == {"id", "email", "display_name", "roles", "permissions", "created_at"}

    user = user_row(app_database)
    assert user.last_login_at is not None and user.failed_login_count == 0


async def test_responses_never_contain_secrets(client: httpx.AsyncClient, app_database: Database) -> None:
    token = await token_for(client)
    me = await client.get(f"{API}/me", headers=bearer(token))
    stored_hash = user_row(app_database).password_hash

    for text in (me.text, (await login(client)).text, (await register(client)).text):
        assert PASSWORD not in text and stored_hash not in text and "argon2" not in text


# --- Registration ------------------------------------------------------------------


async def test_duplicate_registration_looks_identical(
    client: httpx.AsyncClient, app_database: Database
) -> None:
    first, second = await register(client), await register(client, EMAIL.upper(), "another long password")

    assert (first.status_code, first.json()) == (second.status_code, second.json())
    with app_database.session() as session:
        assert len(session.scalars(select(User)).all()) == 1
    assert (await login(client)).status_code == 200  # original password unchanged


@pytest.mark.parametrize(
    "extra",
    [{"roles": ["admin"]}, {"is_admin": True}, {"status": "active"}, {"permissions": ["users:manage"]}],
)
async def test_registration_rejects_extra_fields(
    client: httpx.AsyncClient, app_database: Database, extra: dict[str, object]
) -> None:
    response = await register(client, **extra)

    assert response.status_code == 422
    with app_database.session() as session:
        assert session.scalars(select(User)).first() is None


async def test_registration_always_assigns_the_default_role(
    client: httpx.AsyncClient, app_database: Database
) -> None:
    await register(client)

    with app_database.session() as session:
        roles = session.scalars(
            select(Role.name).join(UserRole).join(User, User.id == UserRole.user_id)
        ).all()
    assert roles == ["user"]


@pytest.mark.parametrize(
    ("email", "password", "code"),
    [
        ("not-an-email", PASSWORD, "invalid_email"),
        (EMAIL, "too short", "weak_password"),
        (EMAIL, "alice@example.com-password", "weak_password"),
    ],
)
async def test_registration_input_errors(
    client: httpx.AsyncClient, email: str, password: str, code: str
) -> None:
    response = await register(client, email, password)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == code
    assert password not in response.text


async def test_registration_can_be_disabled(
    make_settings: SettingsFactory, auth_settings: Settings, app_database: Database
) -> None:
    settings = auth_settings.model_copy(update={"allow_self_registration": False})
    app = create_app(settings)
    async with running(app), client_for(app) as client:
        response = await register(client)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "registration_disabled"


# --- Login failures ----------------------------------------------------------------


async def test_all_login_failures_look_the_same(
    client: httpx.AsyncClient, app_database: Database
) -> None:
    await register(client)
    await register(client, "disabled@example.com")
    set_user(app_database, "disabled@example.com", status=AccountStatus.DISABLED)

    for email, password in [
        (EMAIL, "wrong password entirely"),  # wrong password
        ("nobody@example.com", PASSWORD),  # unknown account
        ("not-an-email", PASSWORD),  # malformed e-mail
        ("disabled@example.com", PASSWORD),  # disabled, correct password
    ]:
        assert_generic_login_failure(await login(client, email, password))


async def test_unknown_accounts_still_cost_a_hash(app: FastAPI, auth: AuthService) -> None:
    calls: list[str] = []
    original = auth.hasher.verify_dummy
    auth.hasher.verify_dummy = lambda password: calls.append("dummy") or original(password)  # type: ignore[method-assign]

    with app.state.database.session() as session, pytest.raises(InvalidCredentialsError):
        auth.login(session, email="nobody@example.com", password=PASSWORD)

    assert calls == ["dummy"]


async def test_lockout_after_repeated_failures(
    client: httpx.AsyncClient, app_database: Database, caplog: pytest.LogCaptureFixture
) -> None:
    await register(client)
    for _ in range(3):  # login_max_failed_attempts=3
        assert_generic_login_failure(await login(client, password="wrong password here"))

    user = user_row(app_database)
    assert user.locked_until is not None and user.failed_login_count == 0

    # Locked: even the correct password is refused, with the same response,
    # without checking the password (the database would also refuse it).
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="aegisrag.security"):
        assert_generic_login_failure(await login(client))
    reasons = [
        getattr(record, "reason", None)
        for record in caplog.records
        if record.name == "aegisrag.security"
    ]
    assert reasons == ["locked"]
    assert user_row(app_database).locked_until == user.locked_until  # not extended

    set_user(app_database, locked_until=datetime.now(UTC) - timedelta(seconds=1))
    assert (await login(client)).status_code == 200
    assert user_row(app_database).locked_until is None


async def test_success_resets_the_failure_count(
    client: httpx.AsyncClient, app_database: Database
) -> None:
    await register(client)
    for _ in range(2):
        await login(client, password="wrong password here")
    assert user_row(app_database).failed_login_count == 2

    assert (await login(client)).status_code == 200
    assert user_row(app_database).failed_login_count == 0


async def test_concurrent_failures_are_all_counted(
    app: FastAPI, auth: AuthService, client: httpx.AsyncClient, app_database: Database
) -> None:
    await register(client)
    auth.max_failed_attempts = 100
    barrier = threading.Barrier(8)

    def attempt() -> None:
        with app.state.database.session() as session:
            barrier.wait()
            for _ in range(5):
                with pytest.raises(InvalidCredentialsError):
                    auth.login(session, email=EMAIL, password="wrong password here")

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert user_row(app_database).failed_login_count == 40


async def test_lockout_is_logged_without_personal_data(
    client: httpx.AsyncClient, app_database: Database, caplog: pytest.LogCaptureFixture
) -> None:
    await register(client)
    with caplog.at_level(logging.INFO, logger="aegisrag.security"):
        for _ in range(3):
            await login(client, password="wrong password here")

    events = [record.getMessage() for record in caplog.records if record.name == "aegisrag.security"]
    assert events.count("login_failed") == 3 and "account_locked" in events
    assert EMAIL not in caplog.text and "wrong password" not in caplog.text


async def test_outdated_hash_is_upgraded_on_login(
    client: httpx.AsyncClient, app_database: Database, auth: AuthService
) -> None:
    await register(client)
    auth.hasher = PasswordHasher(time_cost=2, memory_cost_kib=16, parallelism=1, max_concurrency=4)
    old_hash = user_row(app_database).password_hash

    assert (await login(client)).status_code == 200

    new_hash = user_row(app_database).password_hash
    assert new_hash != old_hash and "$m=16,t=2,p=1$" in new_hash
    assert (await login(client)).status_code == 200


async def test_busy_hasher_returns_503(
    client: httpx.AsyncClient, auth: AuthService, monkeypatch: pytest.MonkeyPatch
) -> None:
    def busy(*_: object) -> bool:
        raise PasswordHasherBusyError()

    monkeypatch.setattr(auth.hasher, "verify_dummy", busy)

    response = await login(client, "nobody@example.com")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "server_busy"
    assert response.headers["retry-after"] == "1"


# --- Rate limiting -----------------------------------------------------------------


async def test_login_rate_limit_per_client(
    auth_settings: Settings, app_database: Database
) -> None:
    app = create_app(auth_settings.model_copy(update={"auth_rate_limit_per_minute": 3}))
    async with running(app), client_for(app) as client:
        statuses = [(await login(client, "x@example.com")).status_code for _ in range(4)]
        limited = await login(client, "x@example.com")
        registration = await register(client)  # separate budget

    assert statuses == [401, 401, 401, 429]
    assert limited.json()["error"]["code"] == "rate_limited"
    assert int(limited.headers["retry-after"]) >= 1
    assert registration.status_code == 202


# --- Tokens and the current user -----------------------------------------------------


async def test_role_changes_apply_to_existing_tokens(
    client: httpx.AsyncClient, app_database: Database
) -> None:
    token = await token_for(client)
    with app_database.session() as session, session.begin():
        admin = session.scalars(select(Role).where(Role.name == "admin")).one()
        session.add(UserRole(user_id=user_row(app_database).id, role_id=admin.id))

    granted = (await client.get(f"{API}/me", headers=bearer(token))).json()
    assert granted["roles"] == ["admin", "user"] and "users:manage" in granted["permissions"]
    assert "documents:read_any" not in granted["permissions"]

    with app_database.session() as session, session.begin():
        session.query(UserRole).filter(UserRole.role_id == admin.id).delete()
    revoked = (await client.get(f"{API}/me", headers=bearer(token))).json()
    assert revoked["roles"] == ["user"] and "users:manage" not in revoked["permissions"]


async def test_disabled_account_loses_access_immediately(
    client: httpx.AsyncClient, app_database: Database
) -> None:
    token = await token_for(client)
    set_user(app_database, status=AccountStatus.DISABLED)

    response = await client.get(f"{API}/me", headers=bearer(token))

    assert response.status_code == 401 and response.json()["error"]["code"] == "invalid_token"


async def test_deleted_account_token_is_rejected(
    client: httpx.AsyncClient, app_database: Database
) -> None:
    token = await token_for(client)
    with app_database.session() as session, session.begin():
        session.delete(session.get_one(User, user_row(app_database).id))

    assert (await client.get(f"{API}/me", headers=bearer(token))).status_code == 401


async def test_tokens_issued_before_revocation_are_rejected(
    client: httpx.AsyncClient, app_database: Database
) -> None:
    old_token = await token_for(client)
    set_user(app_database, tokens_valid_after=datetime.now(UTC))

    assert (await client.get(f"{API}/me", headers=bearer(old_token))).status_code == 401
    new_token = (await login(client)).json()["access_token"]
    assert (await client.get(f"{API}/me", headers=bearer(new_token))).status_code == 200


async def test_valid_token_for_unknown_user_is_rejected(
    client: httpx.AsyncClient, auth: AuthService
) -> None:
    token = auth.tokens.issue(uuid.uuid4()).token

    response = await client.get(f"{API}/me", headers=bearer(token))

    assert response.status_code == 401 and response.json()["error"]["code"] == "invalid_token"
