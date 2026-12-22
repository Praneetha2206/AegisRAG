"""Fixtures shared by the whole test suite.

Every test runs without the developer's AEGIS_* variables or .env file, and
with a clean ``get_settings()`` cache. API tests talk to the application
in-process through HTTPX's ASGI transport.

PostgreSQL tests (marked ``postgres``) use a real, dedicated test database
from AEGIS_TEST_DATABASE_URL, whose name must end in "_test". If it is not
configured they are skipped with a visible reason (see ``pytest -ra``); no
other database is ever substituted.
"""

from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
from alembic import command
from fastapi import FastAPI
from sqlalchemy import create_engine

from app.core.config import Settings, get_settings, parse_database_url
from app.db.session import Database
from app.main import create_app
from tests.support import (
    TEST_CHROMA_URL_VARIABLE,
    TEST_DATABASE_URL_VARIABLE,
    TEST_OLLAMA_URL_VARIABLE,
    SettingsFactory,
    alembic_config,
    client_for,
    isolate_settings_from_local_env,
    load_test_chroma_url,
    load_test_database_url,
    load_test_ollama_url,
    SeedSnapshot,
    reset_identity_data,
    snapshot_seed_data,
)

try:
    TEST_DATABASE_URL = load_test_database_url()
    TEST_CHROMA_URL = load_test_chroma_url()
except ValueError as error:
    # Stop the whole run: an unsafe URL could point at real data.
    raise pytest.UsageError(str(error)) from None
TEST_OLLAMA_URL = load_test_ollama_url()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    missing = {
        "postgres": (TEST_DATABASE_URL, TEST_DATABASE_URL_VARIABLE),
        "chroma": (TEST_CHROMA_URL, TEST_CHROMA_URL_VARIABLE),
        "ollama": (TEST_OLLAMA_URL, TEST_OLLAMA_URL_VARIABLE),
    }
    for marker, (value, variable) in missing.items():
        if value is not None:
            continue
        skip = pytest.mark.skip(reason=f"{marker} tests need {variable} (see README, Testing)")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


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
def upload_dir(tmp_path: Path) -> Path:
    """Per-test upload storage, so tests never write into data/uploads."""
    return tmp_path / "uploads"


@pytest.fixture
def make_settings(upload_dir: Path) -> SettingsFactory:
    """Build Settings from explicit values, ignoring any .env file."""

    def factory(**overrides: object) -> Settings:
        return Settings(_env_file=None, **{"upload_dir": upload_dir, **overrides})

    return factory


@pytest.fixture
def app(make_settings: SettingsFactory) -> FastAPI:
    return create_app(make_settings())


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with client_for(app) as http_client:
        yield http_client


# --- PostgreSQL ---------------------------------------------------------------


@pytest.fixture
def test_database_url() -> str:
    if TEST_DATABASE_URL is None:  # pragma: no cover - such tests are skipped
        pytest.skip(f"{TEST_DATABASE_URL_VARIABLE} is not set")
    return TEST_DATABASE_URL


@pytest.fixture
def postgres_settings(make_settings: SettingsFactory, test_database_url: str) -> Settings:
    """Settings pointing at the dedicated test database."""
    return make_settings(database_url=test_database_url)


@pytest.fixture
def database(postgres_settings: Settings) -> Iterator[Database]:
    """A Database for the test database, whatever its schema state."""
    db = Database.from_settings(postgres_settings)
    yield db
    db.dispose()


@pytest.fixture(scope="session")
def migrated_test_database() -> str:
    """Rebuild the test database from an empty schema, once per session."""
    if TEST_DATABASE_URL is None:  # pragma: no cover - such tests are skipped
        pytest.skip(f"{TEST_DATABASE_URL_VARIABLE} is not set")
    config = alembic_config(TEST_DATABASE_URL)
    command.downgrade(config, "base")
    command.upgrade(config, "head")
    return TEST_DATABASE_URL


@pytest.fixture(scope="session")
def seed_snapshot(migrated_test_database: str) -> SeedSnapshot:
    """The seed data exactly as the migrations created it."""
    engine = create_engine(parse_database_url(migrated_test_database))
    try:
        return snapshot_seed_data(engine)
    finally:
        engine.dispose()


@pytest.fixture
def app_database(
    migrated_test_database: str, seed_snapshot: SeedSnapshot, postgres_settings: Settings
) -> Iterator[Database]:
    """The test database at the latest schema, holding only the seed data.

    Reset before the test (another test may have migrated down and up, or
    an earlier run may have been interrupted) and after it.
    """
    command.upgrade(alembic_config(migrated_test_database), "head")  # no-op if current
    db = Database.from_settings(postgres_settings)
    reset_identity_data(db.engine, seed_snapshot)
    try:
        yield db
    finally:
        reset_identity_data(db.engine, seed_snapshot)
        db.dispose()
