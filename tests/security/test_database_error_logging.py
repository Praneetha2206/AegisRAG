"""Security regression tests: database errors must not leak data into logs.

PostgreSQL error messages contain row values, and SQLAlchemy repeats them
along with the SQL and (unless hidden) bound parameters. These tests check
every path by which an exception reaches the logs.

The unit-level tests use an exception chain shaped like the real one
(``sqlalchemy.exc.IntegrityError`` caused by a driver error with ``sqlstate``
and ``diag``) and need no database. The last test runs against PostgreSQL.
"""

import json
import logging
from collections.abc import Iterator
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, OperationalError

from app.api.deps import DbSession
from app.core.exception_logging import (
    WITHHELD_MESSAGE,
    DatabaseExceptionFilter,
    contains_database_exception,
    database_exception_fields,
    safe_traceback,
)
from app.core.logging import (
    APP_LOGGER_NAME,
    DATABASE_EXCEPTION_LOGGERS,
    JsonFormatter,
    configure_logging,
)
from app.core.config import Settings
from app.main import create_app
from tests.support import SettingsFactory, client_for, running

EMAIL = "alice.private@example.com"
PASSWORD = "db-password-123"
SQL = "INSERT INTO users (email) VALUES (%(email)s) RETURNING users.id"


class FakeDriverError(Exception):
    """Shaped like psycopg.errors.UniqueViolation: sqlstate and diag."""

    sqlstate = "23505"
    diag = SimpleNamespace(table_name="users", constraint_name="uq_users_email")


# Make the fake look like it comes from the driver package, as the real one does.
FakeDriverError.__module__ = "psycopg.errors"


def raise_integrity_error() -> None:
    try:
        raise FakeDriverError(
            'duplicate key value violates unique constraint "uq_users_email"\n'
            f"DETAIL:  Key (email)=({EMAIL}) already exists."
        )
    except FakeDriverError as driver_error:
        # What SQLAlchemy does: wrap the driver error, keeping it as the cause.
        raise IntegrityError(SQL, {"email": EMAIL}, driver_error) from driver_error


def integrity_error() -> IntegrityError:
    try:
        raise_integrity_error()
    except IntegrityError as error:
        return error
    raise AssertionError("unreachable")


def connection_error() -> OperationalError:
    try:
        raise OperationalError(
            None,
            None,
            Exception(f'connection failed: password authentication failed for "admin" {PASSWORD}'),
        )
    except OperationalError as error:
        return error


def record_for(exc: BaseException, name: str = "aegisrag.test") -> logging.LogRecord:
    return logging.LogRecord(
        name, logging.ERROR, __file__, 1, "unhandled_exception", None, (type(exc), exc, exc.__traceback__)
    )


def leaks(text_: str) -> list[str]:
    return [value for value in (EMAIL, PASSWORD, "Key (email)", "already exists") if value in text_]


@pytest.fixture
def configured_logging() -> Iterator[None]:
    configure_logging(debug=False)
    yield


# --- The sanitiser -------------------------------------------------------------


def test_raw_exception_text_contains_the_data() -> None:
    """Shows what is being protected against: the raw message has the e-mail."""
    assert EMAIL in str(integrity_error())


def test_database_exceptions_are_recognised() -> None:
    assert contains_database_exception(integrity_error())
    assert contains_database_exception(connection_error())
    assert not contains_database_exception(ValueError("not a database error"))


def test_wrapped_database_exception_is_recognised() -> None:
    try:
        try:
            raise_integrity_error()
        except IntegrityError as error:
            raise RuntimeError(f"could not save user: {error}") from error
    except RuntimeError as wrapper:
        assert contains_database_exception(wrapper)
        assert leaks(safe_traceback(wrapper)) == []


def test_safe_traceback_keeps_frames_but_withholds_messages() -> None:
    rendered = safe_traceback(integrity_error())

    assert leaks(rendered) == []
    assert "INSERT INTO" not in rendered
    assert "raise_integrity_error" in rendered  # stack frames are kept
    assert "psycopg.errors.FakeDriverError: " + WITHHELD_MESSAGE in rendered
    assert "sqlalchemy.exc.IntegrityError: " + WITHHELD_MESSAGE in rendered
    assert "direct cause of the following exception" in rendered


def test_diagnostic_fields_contain_no_values() -> None:
    fields = database_exception_fields(integrity_error())

    assert fields == {
        "error_type": "sqlalchemy.exc.IntegrityError",
        "error_chain": ["sqlalchemy.exc.IntegrityError", "psycopg.errors.FakeDriverError"],
        "db_operation": "INSERT",
        "db_sqlstate": "23505",
        "db_table": "users",
        "db_constraint": "uq_users_email",
    }


@pytest.mark.parametrize(
    ("statement", "operation"),
    [
        ("  select * from users where email = 'x@example.com'", "SELECT"),
        ("(SELECT 1)", "SELECT"),
        (f"'{EMAIL}'", "OTHER"),
        ("DO $$ BEGIN END $$", "OTHER"),
        (None, "OTHER"),
    ],
)
def test_operation_is_only_a_known_sql_keyword(statement: str | None, operation: str) -> None:
    error = IntegrityError(statement, None, FakeDriverError("x"))

    assert database_exception_fields(error)["db_operation"] == operation


def test_suspicious_identifiers_and_codes_are_dropped() -> None:
    class OddDriverError(Exception):
        sqlstate = f"bad {EMAIL}"
        diag = SimpleNamespace(table_name=f"users {EMAIL}", constraint_name='"quoted name"')

    OddDriverError.__module__ = "psycopg.errors"
    fields = database_exception_fields(IntegrityError(SQL, None, OddDriverError()))

    assert "db_sqlstate" not in fields
    assert "db_table" not in fields
    assert "db_constraint" not in fields


def test_filter_replaces_the_exception_on_the_record() -> None:
    record = record_for(integrity_error())

    assert DatabaseExceptionFilter().filter(record) is True  # never drops records
    assert record.exc_info is None
    assert record.db_sqlstate == "23505"  # type: ignore[attr-defined]
    assert leaks(logging.Formatter().format(record)) == []
    assert leaks(JsonFormatter().format(record)) == []


def test_other_exceptions_keep_their_full_traceback() -> None:
    try:
        raise ValueError("ordinary failure message")
    except ValueError as error:
        record = record_for(error)

    DatabaseExceptionFilter().filter(record)

    assert record.exc_info is not None
    assert "ordinary failure message" in JsonFormatter().format(record)


# --- Logging configuration -----------------------------------------------------


def test_filter_is_installed_on_every_path(configured_logging: None) -> None:
    for name in DATABASE_EXCEPTION_LOGGERS:
        assert any(isinstance(f, DatabaseExceptionFilter) for f in logging.getLogger(name).filters)
    [handler] = [
        h for h in logging.getLogger(APP_LOGGER_NAME).handlers if getattr(h, "_aegisrag", False)
    ]
    assert any(isinstance(f, DatabaseExceptionFilter) for f in handler.filters)


def test_filter_is_installed_only_once(configured_logging: None) -> None:
    configure_logging(debug=False)

    for name in DATABASE_EXCEPTION_LOGGERS:
        filters = logging.getLogger(name).filters
        assert sum(isinstance(f, DatabaseExceptionFilter) for f in filters) == 1


@pytest.mark.parametrize("logger_name", ["uvicorn.error", "sqlalchemy.pool.impl.QueuePool"])
def test_third_party_logs_are_sanitised(
    configured_logging: None, caplog: pytest.LogCaptureFixture, logger_name: str
) -> None:
    caplog.set_level(logging.ERROR, logger=logger_name)

    logging.getLogger(logger_name).error("Exception in ASGI application\n", exc_info=integrity_error())

    assert leaks(caplog.text) == []
    assert WITHHELD_MESSAGE in caplog.text


def test_app_json_handler_sanitises_other_app_loggers(configured_logging: None) -> None:
    [handler] = [
        h for h in logging.getLogger(APP_LOGGER_NAME).handlers if getattr(h, "_aegisrag", False)
    ]
    record = record_for(connection_error(), name="aegisrag.services.documents")

    assert handler.filter(record)
    rendered = handler.format(record)

    assert leaks(rendered) == []
    assert "admin" not in rendered
    assert json.loads(rendered)["error_type"] == "sqlalchemy.exc.OperationalError"


# --- Through the application ---------------------------------------------------


def add_failing_route(app: FastAPI) -> None:
    @app.post("/test/save-user")
    def save_user() -> None:
        raise_integrity_error()


@pytest.mark.anyio
async def test_request_failure_is_logged_without_data(
    make_settings: SettingsFactory, caplog: pytest.LogCaptureFixture
) -> None:
    app = create_app(make_settings())
    add_failing_route(app)

    async with client_for(app, raise_app_exceptions=False) as client:
        response = await client.post("/test/save-user")

    # The API response is unchanged: generic 500 with the request ID.
    assert response.status_code == 500
    body = response.json()["error"]
    assert body["code"] == "internal_error"
    assert body["message"] == "An unexpected error occurred."
    assert leaks(response.text) == []

    [record] = [r for r in caplog.records if r.getMessage() == "unhandled_exception"]
    assert leaks(caplog.text) == []
    assert leaks(JsonFormatter().format(record)) == []
    assert record.exc_info is None
    assert record.request_id == body["request_id"]  # type: ignore[attr-defined]
    assert record.method == "POST"  # type: ignore[attr-defined]
    assert record.path == "/test/save-user"  # type: ignore[attr-defined]
    assert record.error_type == "sqlalchemy.exc.IntegrityError"  # type: ignore[attr-defined]
    assert record.db_operation == "INSERT"  # type: ignore[attr-defined]
    assert record.db_sqlstate == "23505"  # type: ignore[attr-defined]
    assert record.db_constraint == "uq_users_email"  # type: ignore[attr-defined]
    assert "save_user" in record.exc_text  # type: ignore[operator]  # frames kept


@pytest.mark.postgres
@pytest.mark.anyio
async def test_real_postgres_unique_violation_is_logged_without_data(
    postgres_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    app = create_app(postgres_settings)

    @app.post("/test/duplicate")
    def duplicate(session: DbSession) -> None:
        with session.begin():
            session.execute(text("CREATE TEMPORARY TABLE people (email text UNIQUE)"))
            session.execute(text("INSERT INTO people VALUES (:email)"), {"email": EMAIL})
            session.execute(text("INSERT INTO people VALUES (:email)"), {"email": EMAIL})

    async with running(app), client_for(app, raise_app_exceptions=False) as client:
        response = await client.post("/test/duplicate")

    assert response.status_code == 500
    assert EMAIL not in response.text
    [record] = [r for r in caplog.records if r.getMessage() == "unhandled_exception"]
    assert EMAIL not in caplog.text
    assert EMAIL not in JsonFormatter().format(record)
    assert record.db_sqlstate == "23505"  # type: ignore[attr-defined]
    assert record.db_operation == "INSERT"  # type: ignore[attr-defined]
    assert record.db_table == "people"  # type: ignore[attr-defined]
    assert record.db_constraint == "people_email_key"  # type: ignore[attr-defined]
    assert record.error_chain[-1] == "psycopg.errors.UniqueViolation"  # type: ignore[attr-defined]
