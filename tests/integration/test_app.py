"""API tests for application creation, routing, health checks and settings."""

import httpx
import pytest
from fastapi import FastAPI

from app import __version__
from app.core.config import Settings, get_settings
from app.main import create_app
from tests.support import SettingsFactory, client_for

pytestmark = pytest.mark.anyio


# --- Application creation ---------------------------------------------------


def test_create_app_returns_configured_fastapi_app(app: FastAPI) -> None:
    assert isinstance(app, FastAPI)
    assert app.title == "AegisRAG"
    assert app.version == __version__
    assert app.debug is False


def test_create_app_uses_settings_from_get_settings_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AEGIS_APP_NAME", "FromEnvironment")

    app = create_app()

    assert app.title == "FromEnvironment"
    assert app.state.settings is get_settings()


def test_create_app_stores_given_settings(make_settings: SettingsFactory) -> None:
    settings = make_settings(app_name="Custom")

    app = create_app(settings)

    assert app.state.settings is settings
    assert app.title == "Custom"


def test_debug_setting_never_enables_starlette_debug(make_settings: SettingsFactory) -> None:
    app = create_app(make_settings(debug=True))

    assert app.debug is False


def test_no_readiness_checks_are_registered_yet(app: FastAPI) -> None:
    assert app.state.readiness_checks == {}


async def test_lifespan_starts_and_stops(app: FastAPI, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="aegisrag.app"):
        async with app.router.lifespan_context(app):
            pass

    messages = [r.message for r in caplog.records if r.name == "aegisrag.app"]
    assert messages == ["application_started", "application_stopped"]


# --- Root endpoint ----------------------------------------------------------


async def test_root_describes_the_api(client: httpx.AsyncClient) -> None:
    response = await client.get("/")

    assert response.status_code == 200
    assert response.json() == {"name": "AegisRAG", "api_prefix": "/api/v1", "docs_url": "/docs"}


async def test_root_does_not_reveal_environment_or_version(client: httpx.AsyncClient) -> None:
    body = (await client.get("/")).json()

    assert "environment" not in body
    assert "version" not in body


# --- Health endpoints -------------------------------------------------------


async def test_liveness(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/v1/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


async def test_readiness_with_no_integrated_dependencies(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/v1/health/ready")

    assert response.status_code == 200
    # Nothing is reported as checked, because nothing has been checked yet.
    assert response.json() == {"status": "ready", "checks": {}}


async def test_readiness_reports_registered_checks(app: FastAPI) -> None:
    async def healthy() -> None:
        return None

    app.state.readiness_checks["postgres"] = healthy

    async with client_for(app) as client:
        response = await client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"postgres": {"status": "pass"}}}


async def test_readiness_returns_503_when_a_check_fails(app: FastAPI) -> None:
    async def healthy() -> None:
        return None

    async def down() -> None:
        raise ConnectionError("connection refused")

    app.state.readiness_checks.update({"postgres": healthy, "chroma": down})

    async with client_for(app) as client:
        response = await client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {"postgres": {"status": "pass"}, "chroma": {"status": "fail"}},
    }


async def test_liveness_ignores_failing_dependencies(app: FastAPI) -> None:
    async def down() -> None:
        raise ConnectionError

    app.state.readiness_checks["postgres"] = down

    async with client_for(app) as client:
        response = await client.get("/api/v1/health/live")

    assert response.status_code == 200


# --- Routing and configuration integration ----------------------------------


async def test_health_routes_are_under_the_api_prefix(client: httpx.AsyncClient) -> None:
    assert (await client.get("/health/live")).status_code == 404
    assert (await client.get("/api/health/live")).status_code == 404


async def test_api_prefix_follows_api_version_setting(make_settings: SettingsFactory) -> None:
    app = create_app(make_settings(api_version="v2"))

    async with client_for(app) as client:
        assert (await client.get("/api/v2/health/live")).status_code == 200
        assert (await client.get("/api/v1/health/live")).status_code == 404
        assert (await client.get("/")).json()["api_prefix"] == "/api/v2"


async def test_endpoints_receive_the_settings_given_to_the_factory(
    make_settings: SettingsFactory,
) -> None:
    app = create_app(make_settings(app_name="Injected"))

    async with client_for(app) as client:
        body = (await client.get("/")).json()

    assert body["name"] == "Injected"


async def test_dependency_override_replaces_settings(app: FastAPI) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, app_name="Overridden"
    )

    async with client_for(app) as client:
        body = (await client.get("/")).json()

    assert body["name"] == "Overridden"


async def test_docs_available_in_development(client: httpx.AsyncClient) -> None:
    assert (await client.get("/docs")).status_code == 200
    assert (await client.get("/openapi.json")).status_code == 200


async def test_openapi_lists_health_endpoints(client: httpx.AsyncClient) -> None:
    paths = (await client.get("/openapi.json")).json()["paths"]

    assert "/api/v1/health/live" in paths
    assert "/api/v1/health/ready" in paths
