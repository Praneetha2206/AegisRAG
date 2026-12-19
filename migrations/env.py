"""Alembic migration environment.

The database URL comes from, in order:

1. ``config.attributes["database_url"]``: set by code that runs migrations
   programmatically (the integration tests pass the test database here).
2. The application settings (``AEGIS_DATABASE_URL`` / ``.env``).

It is never read from alembic.ini and never logged.
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import URL

from app.core.config import get_settings, parse_database_url
from app.db import models  # noqa: F401  (registers every model on the metadata)
from app.db.base import Base

config = context.config

# Tests set this to False so Alembic does not replace pytest's log handlers.
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _database_url() -> URL:
    raw_url: str | None = config.attributes.get("database_url")
    if raw_url is None:
        settings = get_settings()
        if settings.database_url is None:
            raise RuntimeError(
                "AEGIS_DATABASE_URL is not set. Configure it in .env or the environment."
            )
        raw_url = settings.database_url.get_secret_value()
    return parse_database_url(raw_url)


def _configure_options() -> dict[str, object]:
    return {
        "target_metadata": target_metadata,
        # Detect column type changes, not only added or removed columns.
        "compare_type": True,
    }


def run_migrations_offline() -> None:
    """Write SQL to stdout instead of connecting (``alembic upgrade head --sql``)."""
    context.configure(
        url=_database_url(),
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        **_configure_options(),
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Connect and apply migrations, each run in one transaction."""
    # NullPool: a migration run is short-lived; keep no connections open.
    engine = create_engine(_database_url(), poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, **_configure_options())
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
