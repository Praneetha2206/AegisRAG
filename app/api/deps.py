"""FastAPI dependencies shared by API endpoints."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.db.session import Database


def get_database(request: Request) -> Database:
    """The application's Database, created by the lifespan at start-up."""
    database: Database | None = getattr(request.app.state, "database", None)
    if database is None:
        # Becomes a generic 500 for the client; the reason is logged.
        raise RuntimeError("Database is not configured or not initialised")
    return database


def get_db_session(
    database: Annotated[Database, Depends(get_database)],
) -> Iterator[Session]:
    """One session per request; closed afterwards, rolled back on errors.

    The session does not commit automatically. Endpoints and services must
    commit explicitly (``with session.begin():``). Use it only from ``def``
    endpoints: database calls block and belong in FastAPI's thread pool.
    """
    with database.session() as session:
        yield session


DbSession = Annotated[Session, Depends(get_db_session)]
