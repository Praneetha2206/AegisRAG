"""Security tests for the backend foundation.

Covers information disclosure through errors, docs and health checks, CORS
restrictions and request ID injection.
"""

from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy.exc import OperationalError

from app.main import create_app
from tests.support import PLACEHOLDER_DATABASE_URL, SettingsFactory, client_for

pytestmark = pytest.mark.anyio

SECRET = "hunter2-very-secret"


class LoginForm(BaseModel):
    username: str
    password: str
    age: int


def add_sensitive_routes(app: FastAPI) -> None:
    @app.get("/test/crash")
    async def crash() -> None:
        raise RuntimeError(f"connection to postgresql://admin:{SECRET}@db failed")

    @app.get("/test/database-error")
    def database_error() -> None:
        # Shaped like a real driver error: the SQL and connection details.
        raise OperationalError(
            "SELECT * FROM users WHERE email = %(email)s",
            {"email": "person@example.com"},
            Exception(f'connection to server at "db.internal" failed: password {SECRET}'),
        )

    @app.post("/test/login")
    async def login(form: LoginForm) -> dict[str, str]:
        return {"username": form.username}


async def sensitive_client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    add_sensitive_routes(app)
    async with client_for(app, raise_app_exceptions=False) as client:
        yield client


@pytest.fixture
async def dev_client(make_settings: SettingsFactory) -> AsyncIterator[httpx.AsyncClient]:
    async for client in sensitive_client(create_app(make_settings(debug=True))):
        yield client


# --- Information disclosure -------------------------------------------------


async def test_500_never_exposes_exception_or_stack_trace_even_in_debug(
    dev_client: httpx.AsyncClient,
) -> None:
    response = await dev_client.get("/test/crash")

    assert response.status_code == 500
    assert response.headers["content-type"] == "application/json"
    for leaked in (SECRET, "RuntimeError", "Traceback", "postgresql", ".py"):
        assert leaked not in response.text


async def test_database_errors_are_never_returned_to_clients(
    dev_client: httpx.AsyncClient,
) -> None:
    response = await dev_client.get("/test/database-error")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    for leaked in (SECRET, "OperationalError", "SELECT", "users", "db.internal", "example.com"):
        assert leaked not in response.text


async def test_validation_errors_do_not_echo_submitted_values(
    dev_client: httpx.AsyncClient,
) -> None:
    response = await dev_client.post(
        "/test/login", json={"username": "alice", "password": SECRET, "age": SECRET}
    )

    assert response.status_code == 422
    assert SECRET not in response.text
    for detail in response.json()["error"]["details"]:
        assert set(detail) == {"location", "message", "type"}


async def test_readiness_failure_does_not_expose_error_details(app: FastAPI) -> None:
    async def down() -> None:
        raise ConnectionError(f"postgresql://admin:{SECRET}@db:5432 refused")

    app.state.readiness_checks["postgres"] = down

    async with client_for(app) as client:
        response = await client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert SECRET not in response.text
    assert "refused" not in response.text


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
async def test_api_docs_are_disabled_in_production(
    make_settings: SettingsFactory, path: str
) -> None:
    app = create_app(
        make_settings(environment="production", database_url=PLACEHOLDER_DATABASE_URL)
    )

    async with client_for(app) as client:
        response = await client.get(path)

    assert response.status_code == 404


async def test_root_hides_docs_link_in_production(make_settings: SettingsFactory) -> None:
    app = create_app(
        make_settings(environment="production", database_url=PLACEHOLDER_DATABASE_URL)
    )

    async with client_for(app) as client:
        assert (await client.get("/")).json()["docs_url"] is None


# --- CORS -------------------------------------------------------------------


async def test_cors_disabled_by_default(client: httpx.AsyncClient) -> None:
    response = await client.get(
        "/api/v1/health/live", headers={"Origin": "https://evil.example.com"}
    )

    assert "access-control-allow-origin" not in response.headers


async def test_cors_preflight_rejected_by_default(client: httpx.AsyncClient) -> None:
    response = await client.options(
        "/api/v1/health/live",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert "access-control-allow-origin" not in response.headers


@pytest.fixture
async def cors_client(make_settings: SettingsFactory) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(make_settings(cors_allowed_origins=["https://app.example.com"]))
    async with client_for(app) as client:
        yield client


async def test_cors_allows_configured_origin(cors_client: httpx.AsyncClient) -> None:
    response = await cors_client.get(
        "/api/v1/health/live", headers={"Origin": "https://app.example.com"}
    )

    assert response.headers["access-control-allow-origin"] == "https://app.example.com"
    assert "x-request-id" in response.headers["access-control-expose-headers"].lower()
    assert "access-control-allow-credentials" not in response.headers


async def test_cors_rejects_other_origins(cors_client: httpx.AsyncClient) -> None:
    response = await cors_client.get(
        "/api/v1/health/live", headers={"Origin": "https://evil.example.com"}
    )

    assert "access-control-allow-origin" not in response.headers


async def test_cors_preflight_for_configured_origin(cors_client: httpx.AsyncClient) -> None:
    response = await cors_client.options(
        "/api/v1/health/live",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Authorization",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://app.example.com"
    assert "x-request-id" in response.headers


async def test_cors_preflight_rejected_for_other_origin(cors_client: httpx.AsyncClient) -> None:
    response = await cors_client.options(
        "/api/v1/health/live",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


# --- Request ID injection ---------------------------------------------------


@pytest.mark.parametrize(
    "malicious_id",
    [
        "abc\r\nSet-Cookie: session=evil",
        '{"level": "ERROR", "message": "forged"}',
        "x" * 10_000,
        "<script>alert(1)</script>",
    ],
)
async def test_malicious_request_ids_are_not_reflected(
    client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture, malicious_id: str
) -> None:
    # httpx refuses to send raw CR/LF in headers, so send what it allows; the
    # server must still never reflect or log anything outside the safe set.
    header_value = malicious_id.replace("\r\n", " ")
    with caplog.at_level("INFO", logger="aegisrag.request"):
        response = await client.get(
            "/api/v1/health/live", headers={"X-Request-ID": header_value}
        )

    assert response.headers["x-request-id"] != header_value
    assert "set-cookie" not in response.headers
    assert header_value not in caplog.text


# --- CORS on unexpected errors ----------------------------------------------


@pytest.fixture
async def cors_error_client(make_settings: SettingsFactory) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(make_settings(cors_allowed_origins=["https://app.example.com"]))
    async for client in sensitive_client(app):
        yield client


async def test_500_has_cors_headers_for_allowed_origin(
    cors_error_client: httpx.AsyncClient,
) -> None:
    response = await cors_error_client.get(
        "/test/crash", headers={"Origin": "https://app.example.com"}
    )

    assert response.status_code == 500
    assert response.headers["access-control-allow-origin"] == "https://app.example.com"
    assert "x-request-id" in response.headers["access-control-expose-headers"].lower()
    assert response.json()["error"]["code"] == "internal_error"
    assert SECRET not in response.text


async def test_500_has_no_cors_headers_for_other_origin(
    cors_error_client: httpx.AsyncClient,
) -> None:
    response = await cors_error_client.get(
        "/test/crash", headers={"Origin": "https://evil.example.com"}
    )

    assert response.status_code == 500
    assert "access-control-allow-origin" not in response.headers


async def test_500_has_no_cors_headers_when_cors_disabled(
    dev_client: httpx.AsyncClient,
) -> None:
    response = await dev_client.get("/test/crash", headers={"Origin": "https://app.example.com"})

    assert response.status_code == 500
    assert "access-control-allow-origin" not in response.headers


# --- HTTPException detail safety --------------------------------------------


@pytest.mark.parametrize(
    ("status_code", "detail", "expected_message"),
    [
        (400, f"duplicate key violates unique constraint, password={SECRET}", "Bad Request"),
        (404, f"/var/lib/aegisrag/uploads/{SECRET}.pdf not found", "Not Found"),
        (409, {"sql": f"INSERT ... VALUES ('{SECRET}')"}, "Conflict"),
        (500, f"Traceback (most recent call last): {SECRET}", "Internal Server Error"),
        (503, f"could not connect to postgresql://admin:{SECRET}@db", "Service Unavailable"),
    ],
)
async def test_plain_http_exception_detail_is_never_returned(
    make_settings: SettingsFactory, status_code: int, detail: object, expected_message: str
) -> None:
    app = create_app(make_settings())

    @app.get("/test/leaky")
    async def leaky() -> None:
        raise HTTPException(status_code=status_code, detail=detail)

    async with client_for(app) as client:
        response = await client.get("/test/leaky")

    assert response.status_code == status_code
    assert response.json()["error"]["message"] == expected_message
    assert SECRET not in response.text


async def test_plain_http_exception_headers_are_preserved(make_settings: SettingsFactory) -> None:
    app = create_app(make_settings())

    @app.get("/test/rate-limited")
    async def rate_limited() -> None:
        raise HTTPException(
            status_code=429, detail=f"bucket {SECRET}", headers={"Retry-After": "30"}
        )

    async with client_for(app) as client:
        response = await client.get("/test/rate-limited")

    assert response.status_code == 429
    assert response.headers["retry-after"] == "30"
    assert response.json()["error"]["message"] == "Too Many Requests"
    assert SECRET not in response.text
