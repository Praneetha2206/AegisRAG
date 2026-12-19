"""Fixtures shared by the whole test suite.

Every test runs without the developer's AEGIS_* variables or .env file, and
with a clean ``get_settings()`` cache. API tests talk to the application
in-process through HTTPX's ASGI transport: no server, network, database,
vector store or LLM is needed.
"""

from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
from fastapi import FastAPI

from app.core.config import Settings, get_settings
from app.main import create_app
from tests.support import SettingsFactory, client_for, isolate_settings_from_local_env


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run every test without the developer's environment or .env file."""
    isolate_settings_from_local_env(monkeypatch)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio only."""
    return "asyncio"


@pytest.fixture
def make_settings() -> SettingsFactory:
    """Build Settings from explicit values, ignoring any .env file."""

    def factory(**overrides: object) -> Settings:
        return Settings(_env_file=None, **overrides)

    return factory


@pytest.fixture
def app(make_settings: SettingsFactory) -> FastAPI:
    return create_app(make_settings())


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with client_for(app) as http_client:
        yield http_client
