"""Security tests: protected endpoints reject bad credentials before any
database access. No PostgreSQL needed: every case fails at token checking.
"""

import base64
import json
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import jwt
import pytest

from app.main import create_app
from app.security.tokens import AccessTokenService
from tests.support import TEST_JWT_SECRET, SettingsFactory, client_for

ME = "/api/v1/auth/me"


@pytest.fixture
def tokens() -> AccessTokenService:
    return AccessTokenService(
        secret_key=TEST_JWT_SECRET, issuer="aegisrag", audience="aegisrag-api",
        ttl=timedelta(minutes=15),
    )


@pytest.fixture
async def client(make_settings: SettingsFactory) -> httpx.AsyncClient:
    # No database configured: reaching the database would be a 500.
    app = create_app(make_settings(jwt_secret_key=TEST_JWT_SECRET))
    async with client_for(app) as client:
        yield client  # type: ignore[misc]


def b64(data: dict[str, object]) -> str:
    return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()


def assert_unauthorized(response: httpx.Response, code: str) -> None:
    assert response.status_code == 401
    assert response.json()["error"]["code"] == code
    assert response.headers["www-authenticate"].startswith("Bearer")


@pytest.mark.anyio
async def test_missing_token(client: httpx.AsyncClient) -> None:
    response = await client.get(ME)

    assert_unauthorized(response, "not_authenticated")
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "header", ["Basic dXNlcjpwYXNz", "Token abc", "Bearer", "bearer ", "abc.def.ghi"]
)
async def test_non_bearer_authorization(client: httpx.AsyncClient, header: str) -> None:
    assert_unauthorized(await client.get(ME, headers={"Authorization": header}), "not_authenticated")


@pytest.mark.anyio
async def test_lowercase_bearer_scheme_is_accepted_for_checking(
    client: httpx.AsyncClient,
) -> None:
    response = await client.get(ME, headers={"Authorization": "bearer not-a-token"})

    assert_unauthorized(response, "invalid_token")


def forged_tokens(tokens: AccessTokenService) -> dict[str, str]:
    now = datetime.now(UTC)
    claims = {
        "iss": "aegisrag", "aud": "aegisrag-api", "sub": str(uuid.uuid4()), "jti": "x",
        "iat": now, "nbf": now, "exp": now + timedelta(minutes=5), "typ": "access",
    }
    numeric = {**claims, "iat": int(now.timestamp()), "nbf": int(now.timestamp()),
               "exp": int((now + timedelta(minutes=5)).timestamp())}
    return {
        "garbage": "not.a.token",
        "wrong_key": jwt.encode(claims, "another-secret-key-that-is-long-enough-123", "HS256"),
        "alg_none": f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64(numeric)}.",
        "hs512": jwt.encode(claims, TEST_JWT_SECRET * 2, "HS512"),
        "refresh_type": jwt.encode({**claims, "typ": "refresh"}, TEST_JWT_SECRET, "HS256"),
        "other_audience": jwt.encode({**claims, "aud": "other"}, TEST_JWT_SECRET, "HS256"),
        "tampered": tokens.issue(uuid.uuid4()).token[:-3] + "abc",
        "oversized": "a" * 5000,
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    "kind",
    ["garbage", "wrong_key", "alg_none", "hs512", "refresh_type", "other_audience", "tampered", "oversized"],
)
async def test_forged_tokens_are_rejected(
    client: httpx.AsyncClient, tokens: AccessTokenService, kind: str
) -> None:
    token = forged_tokens(tokens)[kind]

    response = await client.get(ME, headers={"Authorization": f"Bearer {token}"})

    assert_unauthorized(response, "invalid_token")
    assert response.json()["error"]["message"] == "The access token is invalid."
    assert token not in response.text


@pytest.mark.anyio
async def test_expired_token(client: httpx.AsyncClient, tokens: AccessTokenService) -> None:
    token = tokens.issue(uuid.uuid4(), now=datetime.now(UTC) - timedelta(hours=1)).token

    response = await client.get(ME, headers={"Authorization": f"Bearer {token}"})

    assert_unauthorized(response, "token_expired")
    assert 'error="invalid_token"' in response.headers["www-authenticate"]


@pytest.mark.anyio
async def test_auth_endpoints_fail_closed_without_a_signing_key(
    make_settings: SettingsFactory,
) -> None:
    app = create_app(make_settings())
    async with client_for(app) as client:
        login = await client.post(
            "/api/v1/auth/login", json={"email": "a@example.com", "password": "x" * 12}
        )
        me = await client.get(ME, headers={"Authorization": "Bearer abc"})

    for response in (login, me):
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "auth_not_configured"


@pytest.mark.anyio
async def test_openapi_declares_bearer_security(make_settings: SettingsFactory) -> None:
    app = create_app(make_settings(jwt_secret_key=TEST_JWT_SECRET))
    schema = app.openapi()

    assert schema["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
    assert schema["paths"]["/api/v1/auth/me"]["get"]["security"] == [{"HTTPBearer": []}]
    assert "security" not in schema["paths"]["/api/v1/auth/login"]["post"]
