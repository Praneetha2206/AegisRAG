"""Integration tests against a real PostgreSQL test database.

Run only when AEGIS_TEST_DATABASE_URL names a database ending in "_test"
(see tests/conftest.py); otherwise they are skipped with a visible reason.
Each test cleans up after itself: scratch tables use unique names and are
dropped, and the migration tests return the schema to its starting point.
"""

import uuid
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Column, Integer, MetaData, String, Table, inspect, select, text
from sqlalchemy.exc import IntegrityError

from app.api.deps import get_db_session
from app.core.config import PROJECT_ROOT, Settings
from app.db.session import APPLICATION_NAME, Database
from app.main import create_app
from tests.support import SettingsFactory, client_for, running

pytestmark = pytest.mark.postgres


# --- Fixtures ------------------------------------------------------------------


@pytest.fixture
def scratch_table(database: Database) -> Iterator[Table]:
    """A uniquely named table, created for one test and dropped afterwards."""
    metadata = MetaData()
    table = Table(
        f"scratch_{uuid.uuid4().hex[:12]}",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("name", String(50), nullable=False, unique=True),
    )
    metadata.create_all(database.engine)
    yield table
    metadata.drop_all(database.engine)


def count_rows(database: Database, table: Table) -> int:
    with database.session() as session:
        return len(session.execute(select(table)).all())


def alembic_config(database_url: str) -> Config:
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    # Explicit URL for the test database; settings and .env are not used.
    config.attributes["database_url"] = database_url
    config.attributes["configure_logger"] = False
    return config


# --- Connectivity --------------------------------------------------------------


def test_can_connect_and_query(database: Database) -> None:
    database.ping()

    with database.session() as session:
        assert session.scalar(text("SELECT 1")) == 1


def test_connected_to_the_dedicated_test_database(database: Database) -> None:
    with database.session() as session:
        assert session.scalar(text("SELECT current_database()")).endswith("_test")


def test_connection_options_are_applied(
    make_settings: SettingsFactory, test_database_url: str
) -> None:
    database = Database.from_settings(
        make_settings(database_url=test_database_url, database_statement_timeout_ms=1234)
    )
    try:
        with database.session() as session:
            assert session.scalar(text("SHOW statement_timeout")) == "1234ms"
            assert session.scalar(text("SHOW application_name")) == APPLICATION_NAME
    finally:
        database.dispose()


def test_statement_timeout_cancels_long_queries(
    make_settings: SettingsFactory, test_database_url: str
) -> None:
    database = Database.from_settings(
        make_settings(database_url=test_database_url, database_statement_timeout_ms=200)
    )
    try:
        with pytest.raises(Exception, match="statement timeout"), database.session() as session:
            session.execute(text("SELECT pg_sleep(2)"))
    finally:
        database.dispose()


def duplicate_key_error(database: Database, table: Table, value: str) -> IntegrityError:
    with database.session() as session, session.begin():
        session.execute(table.insert().values(name=value))
    with pytest.raises(IntegrityError) as error, database.session() as session:
        with session.begin():
            session.execute(table.insert().values(name=value))
    return error.value


def test_sqlalchemy_hides_bound_parameters_in_errors(
    database: Database, scratch_table: Table
) -> None:
    error = duplicate_key_error(database, scratch_table, "value-in-a-parameter")

    # Only the rendered message is affected: error.params still holds the
    # values, so code must never log or return exception attributes.
    assert "[SQL parameters hidden due to hide_parameters=True]" in str(error)
    assert "'name': " not in str(error)  # SQLAlchemy's parameter listing


def test_postgres_error_text_contains_values_so_logs_must_sanitise(
    database: Database, scratch_table: Table
) -> None:
    """Documents why database exceptions need special handling in logs.

    hide_parameters only hides SQLAlchemy's parameter listing. PostgreSQL's
    own error DETAIL (for example "Key (name)=(...) already exists") still
    contains the value, so the exception text itself includes data. Clients
    never see it (generic 500), and app.core.exception_logging keeps it out
    of the logs; see tests/security/test_database_error_logging.py.
    """
    error = duplicate_key_error(database, scratch_table, "value-in-server-detail")

    assert "value-in-server-detail" in str(error)


def test_queries_are_parameterised(database: Database, scratch_table: Table) -> None:
    hostile = "x'); DROP TABLE users; --"
    with database.session() as session, session.begin():
        session.execute(scratch_table.insert().values(name=hostile))

    with database.session() as session:
        stored = session.scalar(select(scratch_table.c.name).where(scratch_table.c.name == hostile))

    assert stored == hostile


# --- Transactions --------------------------------------------------------------


def test_begin_block_commits(database: Database, scratch_table: Table) -> None:
    with database.session() as session, session.begin():
        session.execute(scratch_table.insert().values(name="committed"))

    assert count_rows(database, scratch_table) == 1


def test_uncommitted_work_is_discarded_on_close(
    database: Database, scratch_table: Table
) -> None:
    with database.session() as session:
        session.execute(scratch_table.insert().values(name="never committed"))

    assert count_rows(database, scratch_table) == 0


def test_error_rolls_back_the_transaction(database: Database, scratch_table: Table) -> None:
    with pytest.raises(RuntimeError), database.session() as session:
        session.execute(scratch_table.insert().values(name="rolled back"))
        raise RuntimeError("failure inside the unit of work")

    assert count_rows(database, scratch_table) == 0


def test_failed_statement_rolls_back_the_whole_transaction(
    database: Database, scratch_table: Table
) -> None:
    with pytest.raises(IntegrityError), database.session() as session, session.begin():
        session.execute(scratch_table.insert().values(name="first"))
        session.execute(scratch_table.insert().values(name="first"))  # duplicate

    assert count_rows(database, scratch_table) == 0


def test_connections_return_to_the_pool(database: Database) -> None:
    for _ in range(3):
        with database.session() as session:
            session.execute(text("SELECT 1"))

    assert database.engine.pool.checkedout() == 0  # type: ignore[attr-defined]


def test_dependency_commits_and_rolls_back(database: Database, scratch_table: Table) -> None:
    committing = get_db_session(database)
    session = next(committing)
    with session.begin():
        session.execute(scratch_table.insert().values(name="kept"))
    committing.close()

    failing = get_db_session(database)
    session = next(failing)
    session.execute(scratch_table.insert().values(name="discarded"))
    with pytest.raises(ValueError):
        failing.throw(ValueError("endpoint failed"))

    with database.session() as check:
        names = check.scalars(select(scratch_table.c.name)).all()
    assert names == ["kept"]
    assert database.engine.pool.checkedout() == 0  # type: ignore[attr-defined]


# --- Alembic -------------------------------------------------------------------


@pytest.fixture
def migrations(test_database_url: str) -> Iterator[Config]:
    config = alembic_config(test_database_url)
    command.downgrade(config, "base")
    yield config
    command.downgrade(config, "base")


def current_revision(database: Database) -> str | None:
    if not inspect(database.engine).has_table("alembic_version"):
        return None
    with database.session() as session:
        return session.scalar(text("SELECT version_num FROM alembic_version"))


def test_migrations_upgrade_and_downgrade(migrations: Config, database: Database) -> None:
    head = ScriptDirectory.from_config(migrations).get_current_head()

    command.upgrade(migrations, "head")
    assert current_revision(database) == head

    command.downgrade(migrations, "base")
    assert current_revision(database) is None

    # Upgrading again works: the history is reproducible.
    command.upgrade(migrations, "head")
    assert current_revision(database) == head


def test_models_match_migrations(migrations: Config) -> None:
    """Fails if a model changed without a matching migration."""
    command.upgrade(migrations, "head")

    command.check(migrations)


def test_migration_history_is_linear(migrations: Config) -> None:
    script = ScriptDirectory.from_config(migrations)

    assert len(script.get_heads()) == 1


# --- Readiness -----------------------------------------------------------------


@pytest.mark.anyio
async def test_readiness_passes_with_postgres(postgres_settings: Settings) -> None:
    app = create_app(postgres_settings)

    async with running(app), client_for(app) as client:
        response = await client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"postgres": {"status": "pass"}}}


@pytest.mark.anyio
async def test_readiness_fails_when_postgres_is_unreachable(
    make_settings: SettingsFactory,
) -> None:
    password = "unreachable-db-password"
    # Port 1 on localhost: nothing listens there, so the connection is refused.
    settings = make_settings(
        database_url=f"postgresql+psycopg://aegisrag:{password}@127.0.0.1:1/aegisrag",
        database_connect_timeout_seconds=1,
    )
    app = create_app(settings)

    async with running(app), client_for(app) as client:
        ready = await client.get("/api/v1/health/ready")
        live = await client.get("/api/v1/health/live")

    assert ready.status_code == 503
    assert ready.json() == {"status": "not_ready", "checks": {"postgres": {"status": "fail"}}}
    for leaked in (password, "127.0.0.1", "psycopg", "OperationalError"):
        assert leaked not in ready.text
    # Liveness never depends on the database.
    assert live.status_code == 200
