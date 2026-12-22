"""Helpers shared by the test suite."""

import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
import pytest
from alembic.config import Config
from dotenv import dotenv_values
from fastapi import FastAPI
from sqlalchemy import Engine, insert, select, text

from app.core.config import PROJECT_ROOT, Settings, parse_database_url
from app.db.models import PermissionRecord, Role, RolePermission

SettingsFactory = Callable[..., Settings]

# Production settings require a database URL. Tests that only need valid
# production settings use this placeholder: ".invalid" is a reserved domain
# that never resolves, and no connection is made unless the app starts up.
PLACEHOLDER_DATABASE_URL = "postgresql+psycopg://aegisrag:placeholder@db.invalid:5432/aegisrag"

# A JWT signing key for tests only (random-looking, at least 32 bytes). Never
# used outside the test suite.
TEST_JWT_SECRET = "tEsT-only-kEy_9f3K2pQ7vX1mZ8rL4wN6bH0cY5jD"

# Everything production settings require, for tests that only need valid
# production settings: make_settings(environment="production", **PRODUCTION_REQUIRED)
PRODUCTION_REQUIRED: dict[str, str] = {
    "database_url": PLACEHOLDER_DATABASE_URL,
    "jwt_secret_key": TEST_JWT_SECRET,
    # Placeholders only: settings never connect while being validated.
    "ollama_base_url": "http://ollama.invalid:11434",
    "chroma_url": "http://chroma.invalid:8000",
}


def isolate_settings_from_local_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop Settings from reading AEGIS_* variables or the project's .env file."""
    for name in list(os.environ):
        if name.upper().startswith("AEGIS_"):
            monkeypatch.delenv(name)
    monkeypatch.setitem(Settings.model_config, "env_file", None)


def client_for(app: FastAPI, *, raise_app_exceptions: bool = True) -> httpx.AsyncClient:
    """HTTPX client that sends requests straight to the ASGI application."""
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


@asynccontextmanager
async def running(app: FastAPI) -> AsyncIterator[FastAPI]:
    """Run the app's lifespan (start-up and shutdown) around a block.

    HTTPX's ASGI transport does not run the lifespan, so tests that need the
    database (created at start-up) wrap their requests in this.
    """
    async with app.router.lifespan_context(app):
        yield app


# --- ChromaDB and Ollama test services ---------------------------------------

TEST_CHROMA_URL_VARIABLE = "AEGIS_TEST_CHROMA_URL"
TEST_OLLAMA_URL_VARIABLE = "AEGIS_TEST_OLLAMA_URL"
# Every collection a test creates starts with this and is dropped by the
# test, so a misconfigured URL still cannot touch application collections
# (whose prefix is "aegisrag_chunks" unless configured otherwise).
TEST_COLLECTION_PREFIX = "aegistest"


def load_test_chroma_url() -> str | None:
    """The test Chroma server (docker compose service ``chroma-test``)."""
    url = _local_value(TEST_CHROMA_URL_VARIABLE)
    if url is not None and url == _local_value("AEGIS_CHROMA_URL"):
        raise ValueError(f"{TEST_CHROMA_URL_VARIABLE} must not point at the application's Chroma server")
    return url


def load_test_ollama_url() -> str | None:
    """An Ollama server for tests that need the real models. Tests only read
    from it (embeddings and generation); the local instance may be used."""
    return _local_value(TEST_OLLAMA_URL_VARIABLE)


# --- PostgreSQL test database -------------------------------------------------

TEST_DATABASE_URL_VARIABLE = "AEGIS_TEST_DATABASE_URL"
TEST_DATABASE_SUFFIX = "_test"


def _local_value(name: str) -> str | None:
    """A variable from the environment, else from the project's .env file."""
    value = os.environ.get(name)
    if value is None:
        value = dotenv_values(PROJECT_ROOT / ".env").get(name)
    return value or None


def load_test_database_url() -> str | None:
    """The test database URL, or None if PostgreSQL tests are not configured.

    Read once, before the autouse fixture hides AEGIS_* variables from the
    application under test. Only this one key is read from .env.
    """
    raw_url = _local_value(TEST_DATABASE_URL_VARIABLE)
    if raw_url is None:
        return None
    return require_safe_test_database_url(raw_url)


def require_safe_test_database_url(raw_url: str) -> str:
    """Refuse any URL that could point at a development or production database.

    Error messages never include the URL itself.
    """
    url = parse_database_url(raw_url)
    database_name = url.database or ""
    if not database_name.endswith(TEST_DATABASE_SUFFIX):
        raise ValueError(
            f"{TEST_DATABASE_URL_VARIABLE} must name a database ending in "
            f"'{TEST_DATABASE_SUFFIX}'; refusing to run tests against '{database_name}'"
        )
    app_url = _local_value("AEGIS_DATABASE_URL")
    if app_url is not None:
        app = parse_database_url(app_url)
        if (app.host, app.port, app.database) == (url.host, url.port, url.database):
            raise ValueError(
                f"{TEST_DATABASE_URL_VARIABLE} must not point at the application database"
            )
    return raw_url


def alembic_config(database_url: str) -> Config:
    """Alembic configuration for an explicit (test) database URL.

    Settings and .env are not used, and Alembic does not reconfigure
    logging, so pytest's log capture keeps working.
    """
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    config.attributes["configure_logger"] = False
    return config


# Identity tables are reset to a snapshot of the seed data taken right after
# a fresh migration, so tests always see what the migration really produced
# (not a copy rebuilt from app.security.permissions, which would hide drift).
SEED_TABLES = (PermissionRecord.__table__, Role.__table__, RolePermission.__table__)
PER_TEST_TABLES = (
    "users",
    "user_roles",
    "refresh_tokens",
    "documents",
    "document_permissions",
    "document_sources",
    "document_chunks",
)

SeedSnapshot = dict[str, list[dict[str, object]]]


def snapshot_seed_data(engine: Engine) -> SeedSnapshot:
    with engine.connect() as connection:
        return {
            table.name: [dict(row) for row in connection.execute(select(table)).mappings()]
            for table in SEED_TABLES
        }


def reset_identity_data(engine: Engine, seed: SeedSnapshot) -> None:
    """Remove all per-test identity data and restore the seed snapshot.

    Rows keep their original IDs and timestamps, so the result is identical
    to the database right after ``alembic upgrade head``.
    """
    names = ", ".join([*PER_TEST_TABLES, *(table.name for table in SEED_TABLES)])
    with engine.begin() as connection:
        connection.execute(text(f"TRUNCATE {names} CASCADE"))
        for table in SEED_TABLES:  # parents first
            if seed[table.name]:
                connection.execute(insert(table), seed[table.name])
