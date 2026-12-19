"""PostgreSQL integration tests for refresh tokens, logout and password change.

Covers single-use rotation, reuse detection (family revocation), concurrent
rotation of one token, expiry and the absolute session limit, logout,
logout everywhere, password change and account deactivation.
"""

import hashlib
import logging
import threading
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import select, update

from app.db.models import RefreshToken, RevocationReason, User
from app.db.session import Database
from app.services import sessions
from app.services.auth import AuthService
from app.services.sessions import InvalidRefreshTokenError

pytestmark = [pytest.mark.postgres, pytest.mark.anyio]

API = "/api/v1/auth"
EMAIL, PASSWORD = "alice@example.com", "correct horse battery staple"
NEW_PASSWORD = "a completely different passphrase"


async def sign_in(client: httpx.AsyncClient, *, register: bool = True) -> dict[str, object]:
    if register:
        assert (await client.post(f"{API}/register", json={"email": EMAIL, "password": PASSWORD})).status_code == 202
    response = await client.post(f"{API}/login", json={"email": EMAIL, "password": PASSWORD})
    assert response.status_code == 200, response.text
    return response.json()


async def refresh(client: httpx.AsyncClient, token: object) -> httpx.Response:
    return await client.post(f"{API}/refresh", json={"refresh_token": token})


def bearer(tokens: dict[str, object]) -> dict[str, str]:
    return {"Authorization": f"Bearer {tokens['access_token']}"}


def token_rows(database: Database) -> list[RefreshToken]:
    with database.session() as session:
        return list(session.scalars(select(RefreshToken).order_by(RefreshToken.created_at)))


def assert_invalid_refresh(response: httpx.Response) -> None:
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_refresh_token"


# --- Rotation --------------------------------------------------------------------------


async def test_refresh_rotates_tokens(auth_client: httpx.AsyncClient, app_database: Database) -> None:
    tokens = await sign_in(auth_client)

    for _ in range(3):
        response = await refresh(auth_client, tokens["refresh_token"])
        assert response.status_code == 200
        new = response.json()
        assert new["refresh_token"] != tokens["refresh_token"]
        assert new["access_token"] != tokens["access_token"]
        assert (await auth_client.get(f"{API}/me", headers=bearer(new))).status_code == 200
        tokens = new

    rows = token_rows(app_database)
    assert len(rows) == 4 and len({row.family_id for row in rows}) == 1
    assert [row.used_at is not None for row in rows] == [True, True, True, False]


async def test_only_hashes_are_stored(auth_client: httpx.AsyncClient, app_database: Database) -> None:
    tokens = await sign_in(auth_client)

    (row,) = token_rows(app_database)

    assert row.token_hash == hashlib.sha256(str(tokens["refresh_token"]).encode()).hexdigest()
    assert tokens["refresh_token"] not in repr(row)


async def test_reusing_a_token_revokes_the_whole_session(
    auth_client: httpx.AsyncClient, app_database: Database, caplog: pytest.LogCaptureFixture
) -> None:
    stolen = await sign_in(auth_client)
    legitimate = (await refresh(auth_client, stolen["refresh_token"])).json()

    with caplog.at_level(logging.WARNING, logger="aegisrag.security"):
        assert_invalid_refresh(await refresh(auth_client, stolen["refresh_token"]))

    # The legitimate client's newer token is revoked too: the session is over.
    assert_invalid_refresh(await refresh(auth_client, legitimate["refresh_token"]))
    assert {row.revoked_reason for row in token_rows(app_database)} == {RevocationReason.REUSE_DETECTED}
    assert "refresh_token_reuse_detected" in caplog.text
    assert str(stolen["refresh_token"]) not in caplog.text


async def test_reuse_only_affects_that_session(auth_client: httpx.AsyncClient) -> None:
    phone = await sign_in(auth_client)
    laptop = await sign_in(auth_client, register=False)
    await refresh(auth_client, phone["refresh_token"])

    await refresh(auth_client, phone["refresh_token"])  # reuse on the phone session

    assert (await refresh(auth_client, laptop["refresh_token"])).status_code == 200


async def test_concurrent_rotation_of_one_token_succeeds_at_most_once(
    auth_app: FastAPI, auth: AuthService, auth_client: httpx.AsyncClient, app_database: Database
) -> None:
    token = str((await sign_in(auth_client))["refresh_token"])
    barrier = threading.Barrier(6)
    issued: list[str] = []
    failures: list[str] = []

    def attempt() -> None:
        with auth_app.state.database.session() as session:
            barrier.wait()
            try:
                issued.append(auth.refresh(session, token).refresh.token)
            except InvalidRefreshTokenError:
                failures.append("rejected")

    threads = [threading.Thread(target=attempt) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(issued) <= 1 and len(issued) + len(failures) == 6
    # The concurrent reuse revoked the session, including any token issued.
    for token in issued:
        assert_invalid_refresh(await refresh(auth_client, token))
    assert all(row.revoked_at is not None for row in token_rows(app_database))


@pytest.mark.parametrize("token", ["unknown-token-value", "x" * 128])
async def test_unknown_tokens_are_rejected(auth_client: httpx.AsyncClient, token: str) -> None:
    assert_invalid_refresh(await refresh(auth_client, token))


@pytest.mark.parametrize("body", [{}, {"refresh_token": ""}, {"refresh_token": "x" * 129}, {"refresh_token": "a", "user_id": "x"}])
async def test_malformed_refresh_requests(auth_client: httpx.AsyncClient, body: dict[str, object]) -> None:
    assert (await auth_client.post(f"{API}/refresh", json=body)).status_code == 422


# --- Lifetimes ---------------------------------------------------------------------------


async def test_expired_token_is_rejected_without_revoking_the_session(
    auth_client: httpx.AsyncClient, app_database: Database
) -> None:
    tokens = await sign_in(auth_client)
    with app_database.session() as session, session.begin():
        session.execute(update(RefreshToken).values(expires_at=datetime.now(UTC) - timedelta(seconds=1)))

    assert_invalid_refresh(await refresh(auth_client, tokens["refresh_token"]))
    assert token_rows(app_database)[0].revoked_at is None


async def test_absolute_session_limit(
    auth_client: httpx.AsyncClient, app_database: Database
) -> None:
    tokens = await sign_in(auth_client)
    family_end = datetime.now(UTC) + timedelta(hours=1)
    with app_database.session() as session, session.begin():
        session.execute(update(RefreshToken).values(expires_at=family_end, family_expires_at=family_end))

    rotated = (await refresh(auth_client, tokens["refresh_token"])).json()
    assert rotated["refresh_expires_in"] <= 3600  # never beyond the session limit
    assert all(row.expires_at <= family_end for row in token_rows(app_database))

    with app_database.session() as session, session.begin():
        session.execute(update(RefreshToken).values(
            expires_at=datetime.now(UTC) - timedelta(seconds=1),
            family_expires_at=datetime.now(UTC) - timedelta(seconds=1),
        ))
    assert_invalid_refresh(await refresh(auth_client, rotated["refresh_token"]))


async def test_delete_expired_keeps_recent_history(
    auth_client: httpx.AsyncClient, app_database: Database
) -> None:
    await sign_in(auth_client)
    await sign_in(auth_client, register=False)
    old_end = datetime.now(UTC) - timedelta(days=10)
    with app_database.session() as session, session.begin():
        first = session.scalars(select(RefreshToken).order_by(RefreshToken.created_at)).first()
        assert first is not None
        first.expires_at = first.family_expires_at = old_end

    with app_database.session() as session, session.begin():
        deleted = sessions.delete_expired(session, datetime.now(UTC), keep_for=timedelta(days=7))

    assert deleted == 1 and len(token_rows(app_database)) == 1


# --- Logout ---------------------------------------------------------------------------------


async def test_logout_ends_only_that_session(
    auth_client: httpx.AsyncClient, app_database: Database
) -> None:
    phone = await sign_in(auth_client)
    laptop = await sign_in(auth_client, register=False)

    response = await auth_client.post(f"{API}/logout", json={"refresh_token": phone["refresh_token"]})

    assert response.status_code == 204
    assert_invalid_refresh(await refresh(auth_client, phone["refresh_token"]))
    assert (await refresh(auth_client, laptop["refresh_token"])).status_code == 200
    assert RevocationReason.LOGOUT in {row.revoked_reason for row in token_rows(app_database)}


async def test_logout_is_idempotent_and_reveals_nothing(auth_client: httpx.AsyncClient) -> None:
    tokens = await sign_in(auth_client)

    for token in (tokens["refresh_token"], tokens["refresh_token"], "unknown-token"):
        response = await auth_client.post(f"{API}/logout", json={"refresh_token": token})
        assert response.status_code == 204 and response.content == b""


async def test_logout_everywhere(auth_client: httpx.AsyncClient, app_database: Database) -> None:
    phone = await sign_in(auth_client)
    laptop = await sign_in(auth_client, register=False)

    assert (await auth_client.post(f"{API}/logout-all", headers=bearer(phone))).status_code == 204

    for session_tokens in (phone, laptop):
        assert_invalid_refresh(await refresh(auth_client, session_tokens["refresh_token"]))
        assert (await auth_client.get(f"{API}/me", headers=bearer(session_tokens))).status_code == 401
    assert {row.revoked_reason for row in token_rows(app_database)} == {RevocationReason.LOGOUT_ALL}

    fresh = await sign_in(auth_client, register=False)
    assert (await auth_client.get(f"{API}/me", headers=bearer(fresh))).status_code == 200


async def test_logout_everywhere_requires_authentication(auth_client: httpx.AsyncClient) -> None:
    assert (await auth_client.post(f"{API}/logout-all")).status_code == 401


# --- Account state ------------------------------------------------------------------------------


async def test_tokens_created_before_revocation_time_never_work(
    auth_client: httpx.AsyncClient, app_database: Database
) -> None:
    """The second layer: even if a row were somehow left unrevoked, a refresh
    token created before users.tokens_valid_after is rejected."""
    tokens = await sign_in(auth_client)
    with app_database.session() as session, session.begin():
        session.execute(update(User).values(tokens_valid_after=datetime.now(UTC)))

    assert_invalid_refresh(await refresh(auth_client, tokens["refresh_token"]))
    assert token_rows(app_database)[0].revoked_at is None  # only the time check acted


async def test_refresh_fails_for_disabled_accounts(
    auth_client: httpx.AsyncClient, app_database: Database
) -> None:
    tokens = await sign_in(auth_client)
    with app_database.session() as session, session.begin():
        session.execute(update(User).values(status="disabled"))

    assert_invalid_refresh(await refresh(auth_client, tokens["refresh_token"]))


async def test_admin_disabling_a_user_revokes_their_sessions(
    auth_client: httpx.AsyncClient, auth: AuthService, app_database: Database
) -> None:
    from app.services.users import create_user

    tokens = await sign_in(auth_client)
    with app_database.session() as session, session.begin():
        admin = create_user(session, email="admin@example.com", password=PASSWORD,
                            hasher=auth.hasher, role_names=["admin"])
        alice_id = session.scalars(select(User.id).where(User.email == EMAIL)).one()
    admin_headers = {"Authorization": f"Bearer {auth.tokens.issue(admin.id).token}"}

    response = await auth_client.patch(f"/api/v1/users/{alice_id}", headers=admin_headers, json={"status": "disabled"})

    assert response.status_code == 200
    assert {row.revoked_reason for row in token_rows(app_database)} == {RevocationReason.ACCOUNT_DISABLED}
    assert_invalid_refresh(await refresh(auth_client, tokens["refresh_token"]))


# --- Password change ------------------------------------------------------------------------------


async def change_password(
    client: httpx.AsyncClient, tokens: dict[str, object], current: str, new: str
) -> httpx.Response:
    return await client.post(
        f"{API}/password", headers=bearer(tokens),
        json={"current_password": current, "new_password": new},
    )


async def test_password_change_signs_out_everywhere_and_returns_new_tokens(
    auth_client: httpx.AsyncClient, app_database: Database
) -> None:
    this_device = await sign_in(auth_client)
    other_device = await sign_in(auth_client, register=False)

    response = await change_password(auth_client, this_device, PASSWORD, NEW_PASSWORD)

    assert response.status_code == 200
    new_tokens = response.json()
    for old in (this_device, other_device):
        assert (await auth_client.get(f"{API}/me", headers=bearer(old))).status_code == 401
        assert_invalid_refresh(await refresh(auth_client, old["refresh_token"]))
    assert (await auth_client.get(f"{API}/me", headers=bearer(new_tokens))).status_code == 200
    assert (await refresh(auth_client, new_tokens["refresh_token"])).status_code == 200

    old_login = await auth_client.post(f"{API}/login", json={"email": EMAIL, "password": PASSWORD})
    new_login = await auth_client.post(f"{API}/login", json={"email": EMAIL, "password": NEW_PASSWORD})
    assert (old_login.status_code, new_login.status_code) == (401, 200)
    with app_database.session() as session:
        assert session.scalars(select(User)).one().password_changed_at is not None
    reasons = [row.revoked_reason for row in token_rows(app_database)]
    assert reasons.count(RevocationReason.PASSWORD_CHANGED) == 2


@pytest.mark.parametrize(
    ("current", "new", "code"),
    [
        ("wrong password here", NEW_PASSWORD, "invalid_current_password"),
        (PASSWORD, PASSWORD, "password_unchanged"),
        (PASSWORD, "too short", "weak_password"),
        (PASSWORD, "alice@example.com is my password", "weak_password"),
    ],
)
async def test_password_change_errors_change_nothing(
    auth_client: httpx.AsyncClient, current: str, new: str, code: str
) -> None:
    tokens = await sign_in(auth_client)

    response = await change_password(auth_client, tokens, current, new)

    assert response.status_code == 422 and response.json()["error"]["code"] == code
    assert current not in response.text and new not in response.text
    assert (await auth_client.get(f"{API}/me", headers=bearer(tokens))).status_code == 200
    assert (await refresh(auth_client, tokens["refresh_token"])).status_code == 200


async def test_wrong_current_passwords_lock_the_account(
    auth_client: httpx.AsyncClient,
) -> None:
    tokens = await sign_in(auth_client)
    for _ in range(3):  # login_max_failed_attempts=3 in the test settings
        await change_password(auth_client, tokens, "wrong password here", NEW_PASSWORD)

    locked = await change_password(auth_client, tokens, PASSWORD, NEW_PASSWORD)
    login = await auth_client.post(f"{API}/login", json={"email": EMAIL, "password": PASSWORD})

    assert locked.status_code == 403 and locked.json()["error"]["code"] == "account_locked"
    assert login.status_code == 401


@pytest.mark.parametrize(
    "body",
    [{"current_password": PASSWORD}, {"current_password": PASSWORD, "new_password": NEW_PASSWORD, "user_id": "x"}],
)
async def test_password_change_validation(auth_client: httpx.AsyncClient, body: dict[str, object]) -> None:
    tokens = await sign_in(auth_client)

    assert (await auth_client.post(f"{API}/password", headers=bearer(tokens), json=body)).status_code == 422


async def test_password_change_requires_authentication(auth_client: httpx.AsyncClient) -> None:
    response = await auth_client.post(
        f"{API}/password", json={"current_password": PASSWORD, "new_password": NEW_PASSWORD}
    )

    assert response.status_code == 401
