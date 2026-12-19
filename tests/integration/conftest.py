"""Fixtures for integration tests of the authenticated API.

``auth_app`` is the real application (lifespan, middleware, error handlers)
connected to the test database, with a signing key and a deliberately cheap
Argon2 cost so tests run fast. Every test starts from the freshly seeded
database (``app_database``).
"""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import select

from app.core.config import Settings
from app.db.models import PermissionRecord, Role, RolePermission
from app.db.session import Database
from app.main import create_app
from app.security.principal import Principal
from app.services.auth import AuthService
from app.services.users import create_user
from tests.support import TEST_JWT_SECRET, SettingsFactory, client_for, running


@pytest.fixture
def auth_settings(make_settings: SettingsFactory, test_database_url: str) -> Settings:
    return make_settings(
        database_url=test_database_url,
        jwt_secret_key=TEST_JWT_SECRET,
        password_hash_time_cost=1,
        password_hash_memory_kib=8,
        password_hash_parallelism=1,
        login_max_failed_attempts=3,
        auth_rate_limit_per_minute=1000,
    )


@pytest.fixture
async def auth_app(auth_settings: Settings, app_database: Database) -> AsyncIterator[FastAPI]:
    application = create_app(auth_settings)
    async with running(application):
        yield application


@pytest.fixture
async def auth_client(auth_app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with client_for(auth_app) as http:
        yield http


@pytest.fixture
def auth(auth_app: FastAPI) -> AuthService:
    return auth_app.state.auth


ACCOUNT_PASSWORD = "correct horse battery staple"


class Accounts:
    """Creates accounts and roles directly in the test database, and issues
    access tokens directly. Faster than going through the API; registration
    and login themselves are tested separately."""

    def __init__(self, database: Database, auth: AuthService) -> None:
        self.database = database
        self.auth = auth

    def create(self, name: str, *roles: str) -> tuple[uuid.UUID, dict[str, str]]:
        """A new active account ``<name>@example.com`` and its bearer header."""
        with self.database.session() as session, session.begin():
            user = create_user(
                session, email=f"{name}@example.com", password=ACCOUNT_PASSWORD,
                hasher=self.auth.hasher, role_names=roles or ("user",),
            )
        return user.id, {"Authorization": f"Bearer {self.auth.tokens.issue(user.id).token}"}

    def role(self, name: str, *permissions: str) -> None:
        with self.database.session() as session, session.begin():
            role = Role(name=name, is_system=False)
            session.add(role)
            session.flush()
            for code in permissions:
                permission_id = session.scalars(
                    select(PermissionRecord.id).where(PermissionRecord.code == code)
                ).one()
                session.add(RolePermission(role_id=role.id, permission_id=permission_id))

    def principal(self, user_id: uuid.UUID) -> Principal:
        """The user's current Principal, as a request would load it."""
        with self.database.session() as session:
            principal = self.auth.load_principal(session, user_id, datetime(2100, 1, 1, tzinfo=UTC))
        assert principal is not None
        return principal


@pytest.fixture
def accounts(app_database: Database, auth: AuthService) -> Accounts:
    return Accounts(app_database, auth)
