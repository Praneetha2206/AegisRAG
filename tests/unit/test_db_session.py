"""Unit tests for engine creation, sessions, the session dependency and the
database lifespan. No database is contacted: engines are created but never
connect, and session behaviour is checked with a recording fake."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy import Engine

from app.api.deps import get_database, get_db_session
from app.db.session import (
    APPLICATION_NAME,
    POOL_RECYCLE_SECONDS,
    Database,
    create_db_engine,
    create_session_factory,
    database_connect_args,
)
from app.main import READINESS_CHECK_POSTGRES, create_app
from tests.support import SettingsFactory, running

PASSWORD = "unit-test-password"
URL = f"postgresql+psycopg://aegisrag:{PASSWORD}@db.invalid:5432/aegisrag"


class RecordingSession:
    """Stands in for a SQLAlchemy Session and records what was called."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __enter__(self) -> "RecordingSession":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def commit(self) -> None:
        self.calls.append("commit")

    def rollback(self) -> None:
        self.calls.append("rollback")

    def close(self) -> None:
        self.calls.append("close")


@pytest.fixture
def recording_database() -> tuple[Database, RecordingSession]:
    session = RecordingSession()
    database = Database(MagicMock(spec=Engine))
    database.session_factory = lambda: session  # type: ignore[assignment,return-value]
    return database, session


# --- Engine --------------------------------------------------------------------


def test_engine_pool_configuration(make_settings: SettingsFactory) -> None:
    engine = create_db_engine(
        make_settings(
            database_url=URL,
            database_pool_size=7,
            database_max_overflow=3,
            database_pool_timeout_seconds=4,
        )
    )
    try:
        assert engine.dialect.driver == "psycopg"
        assert engine.pool.size() == 7  # type: ignore[attr-defined]
        assert engine.pool._max_overflow == 3  # type: ignore[attr-defined]
        assert engine.pool._timeout == 4  # type: ignore[attr-defined]
        assert engine.pool._recycle == POOL_RECYCLE_SECONDS
        assert engine.pool._pre_ping is True
        assert engine.hide_parameters is True
    finally:
        engine.dispose()


def test_engine_does_not_connect_when_created(make_settings: SettingsFactory) -> None:
    # db.invalid never resolves: creating the engine must not try to connect.
    engine = create_db_engine(make_settings(database_url=URL))

    assert engine.pool.checkedout() == 0  # type: ignore[attr-defined]
    engine.dispose()


def test_engine_repr_masks_the_password(make_settings: SettingsFactory) -> None:
    engine = create_db_engine(make_settings(database_url=URL))

    assert PASSWORD not in repr(engine)
    assert PASSWORD not in str(engine.url)
    engine.dispose()


def test_engine_requires_a_configured_url(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValueError, match="not configured"):
        create_db_engine(make_settings())


def test_connect_args(make_settings: SettingsFactory) -> None:
    args = database_connect_args(
        make_settings(database_connect_timeout_seconds=3, database_statement_timeout_ms=1500)
    )

    assert args == {
        "connect_timeout": 3,
        "application_name": APPLICATION_NAME,
        "options": "-c statement_timeout=1500",
    }


def test_statement_timeout_zero_sets_no_option(make_settings: SettingsFactory) -> None:
    args = database_connect_args(make_settings(database_statement_timeout_ms=0))

    assert "options" not in args


# --- Session factory and session lifecycle ------------------------------------


def test_session_factory_configuration() -> None:
    engine = MagicMock(spec=Engine)

    factory = create_session_factory(engine)

    assert factory.kw["bind"] is engine
    assert factory.kw["expire_on_commit"] is False


def test_session_closes_without_committing(
    recording_database: tuple[Database, RecordingSession],
) -> None:
    database, session = recording_database

    with database.session() as active:
        assert active is session

    assert session.calls == ["close"]


def test_session_rolls_back_and_closes_on_error(
    recording_database: tuple[Database, RecordingSession],
) -> None:
    database, session = recording_database

    with pytest.raises(RuntimeError), database.session():
        raise RuntimeError("failure inside the unit of work")

    assert session.calls == ["rollback", "close"]


# --- FastAPI dependency --------------------------------------------------------


def test_dependency_yields_session_and_closes_it(
    recording_database: tuple[Database, RecordingSession],
) -> None:
    database, session = recording_database
    dependency = get_db_session(database)

    assert next(dependency) is session
    with pytest.raises(StopIteration):
        next(dependency)

    assert session.calls == ["close"]


def test_dependency_rolls_back_when_the_endpoint_fails(
    recording_database: tuple[Database, RecordingSession],
) -> None:
    database, session = recording_database
    dependency = get_db_session(database)
    next(dependency)

    # FastAPI throws the endpoint's exception into the dependency.
    with pytest.raises(ValueError):
        dependency.throw(ValueError("endpoint failed"))

    assert session.calls == ["rollback", "close"]


def test_get_database_fails_clearly_when_not_configured() -> None:
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(database=None)))

    with pytest.raises(RuntimeError, match="not configured"):
        get_database(request)  # type: ignore[arg-type]


# --- Readiness check -----------------------------------------------------------


@pytest.mark.anyio
async def test_readiness_check_pings_in_a_worker_thread() -> None:
    database = Database(MagicMock(spec=Engine))
    threads: list[threading.Thread] = []
    database.ping = lambda: threads.append(threading.current_thread())  # type: ignore[method-assign]

    await database.check_readiness()

    assert threads and threads[0] is not threading.main_thread()


# --- Lifespan ------------------------------------------------------------------


@pytest.mark.anyio
async def test_lifespan_without_database_registers_nothing(
    make_settings: SettingsFactory,
) -> None:
    app = create_app(make_settings())

    async with running(app):
        assert app.state.database is None
        assert READINESS_CHECK_POSTGRES not in app.state.readiness_checks


@pytest.mark.anyio
async def test_lifespan_creates_and_disposes_the_database(
    make_settings: SettingsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    disposed: list[Database] = []
    original_dispose = Database.dispose

    def recording_dispose(self: Database) -> None:
        disposed.append(self)
        original_dispose(self)

    monkeypatch.setattr(Database, "dispose", recording_dispose)
    app = create_app(make_settings(database_url=URL))
    assert app.state.database is None  # nothing is created before start-up

    async with running(app):
        database = app.state.database
        assert isinstance(database, Database)
        assert app.state.readiness_checks[READINESS_CHECK_POSTGRES] == database.check_readiness

    assert disposed == [database]
    assert app.state.database is None
    assert READINESS_CHECK_POSTGRES not in app.state.readiness_checks
