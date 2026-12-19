"""Database engine, connection pool and session factory.

Design:

* **Synchronous SQLAlchemy.** Database work runs in FastAPI's thread pool:
  endpoints that use a session are declared with ``def``, not ``async def``.
  This avoids Psycopg's async mode, which does not work with the
  ``ProactorEventLoop`` that Python uses on Windows.
* **No import-time state.** Nothing connects when this module is imported.
  The application lifespan creates one :class:`Database` at start-up, stores
  it on ``app.state.database`` and disposes of it at shutdown.
* **Explicit transactions.** A session never commits on its own. Code that
  writes uses ``with session.begin():`` (commits on success, rolls back on
  any exception) or calls ``session.commit()`` explicitly. Anything left
  uncommitted is rolled back when the session closes.
"""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Self

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, parse_database_url

# Close pooled connections older than this, so idle connections dropped by
# firewalls or the server are replaced before they cause errors.
POOL_RECYCLE_SECONDS = 1800
APPLICATION_NAME = "aegisrag"


def database_connect_args(settings: Settings) -> dict[str, object]:
    """Options passed to Psycopg for every new connection."""
    connect_args: dict[str, object] = {
        "connect_timeout": settings.database_connect_timeout_seconds,
        # Shown in pg_stat_activity, to identify this application's sessions.
        "application_name": APPLICATION_NAME,
    }
    if settings.database_statement_timeout_ms > 0:
        connect_args["options"] = f"-c statement_timeout={settings.database_statement_timeout_ms}"
    return connect_args


def create_db_engine(settings: Settings) -> Engine:
    """Create the SQLAlchemy engine. Does not open a connection yet."""
    if settings.database_url is None:
        raise ValueError("database_url is not configured")
    url = parse_database_url(settings.database_url.get_secret_value())

    return create_engine(
        url,
        pool_size=settings.database_pool_size,
        max_overflow=settings.database_max_overflow,
        pool_timeout=settings.database_pool_timeout_seconds,
        pool_recycle=POOL_RECYCLE_SECONDS,
        # Test each connection before use, so a restarted database does not
        # surface as errors on the first requests afterwards.
        pool_pre_ping=True,
        # Keep bound parameter values (which may be personal data or secrets)
        # out of exception messages and SQL logs.
        hide_parameters=True,
        connect_args=database_connect_args(settings),
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    # expire_on_commit=False: objects stay readable after commit without
    # silently issuing new queries (for example while building a response).
    return sessionmaker(bind=engine, expire_on_commit=False)


class Database:
    """The engine and session factory for one running application."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.session_factory = create_session_factory(engine)

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(create_db_engine(settings))

    @contextmanager
    def session(self) -> Iterator[Session]:
        """A session that always closes; uncommitted work is rolled back.

        If the block raises, the transaction is rolled back explicitly before
        the exception continues.
        """
        with self.session_factory() as session:
            try:
                yield session
            except BaseException:
                session.rollback()
                raise

    def ping(self) -> None:
        """Run ``SELECT 1``; raises if PostgreSQL cannot be reached."""
        with self.engine.connect() as connection:
            connection.execute(text("SELECT 1"))

    async def check_readiness(self) -> None:
        """Readiness check: ping in a worker thread so the event loop never blocks."""
        await asyncio.to_thread(self.ping)

    def dispose(self) -> None:
        """Close all pooled connections."""
        self.engine.dispose()
