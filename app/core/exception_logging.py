"""Safe logging of database exceptions.

Database error messages are not safe to log. PostgreSQL includes row values
in them (``DETAIL: Key (email)=(alice@example.com) already exists``),
connection errors name hosts and users, and SQLAlchemy repeats the driver
message and, unless hidden, the bound parameters. A traceback of such an
exception would copy personal data or document content into the logs.

So when a log record carries an exception whose chain contains a database
exception (SQLAlchemy or Psycopg), :class:`DatabaseExceptionFilter`:

* removes the exception itself from the record (``exc_info``);
* replaces the traceback with a *safe traceback*: the same stack frames
  (file, line, function, source line), but every exception message in the
  chain is withheld, because a wrapping exception can embed the original
  message;
* adds structured diagnostics that contain no data values:

  ``error_type``      outermost exception type, e.g. ``sqlalchemy.exc.IntegrityError``
  ``error_chain``     all types in the chain, outermost first
  ``db_operation``    SQL verb of the failed statement (``INSERT``) or ``OTHER``
  ``db_sqlstate``     PostgreSQL error code, e.g. ``23505`` (unique violation)
  ``db_table``        table named by PostgreSQL, if any
  ``db_constraint``   constraint named by PostgreSQL, if any

The request ID is added separately by the logging setup. Other exceptions
are logged unchanged.

Limits: this only covers exceptions passed as ``exc_info``. Never put an
exception's text into the log message or ``extra`` yourself
(``logger.error(f"failed: {exc}")``).
"""

import logging
import re
import traceback
from typing import Any

# Top-level packages whose exceptions are treated as database exceptions.
# Matched by module name, so this module needs no database imports.
_DATABASE_PACKAGES = frozenset({"sqlalchemy", "psycopg"})

WITHHELD_MESSAGE = "[message withheld: database error details are not logged]"

_SQL_OPERATIONS = frozenset(
    {
        "SELECT", "INSERT", "UPDATE", "DELETE", "MERGE", "WITH", "CREATE",
        "ALTER", "DROP", "TRUNCATE", "BEGIN", "COMMIT", "ROLLBACK",
        "SAVEPOINT", "RELEASE", "SET", "SHOW", "LOCK", "COPY",
    }
)  # fmt: skip
_SQLSTATE_PATTERN = re.compile(r"^[0-9A-Z]{5}$")
# Plain identifiers only; anything else (quoted names, odd text) is dropped.
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_$.]{0,127}$")
_FIRST_WORD_PATTERN = re.compile(r"\s*\(?\s*([A-Za-z]+)")

_CAUSE_SEPARATOR = (
    "\nThe above exception was the direct cause of the following exception:\n\n"
)
_CONTEXT_SEPARATOR = (
    "\nDuring handling of the above exception, another exception occurred:\n\n"
)


def _exception_chain(exc: BaseException) -> list[BaseException]:
    """The exception and its causes/contexts, outermost first."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        if current.__cause__ is not None:
            current = current.__cause__
        elif current.__suppress_context__:
            current = None
        else:
            current = current.__context__
    return chain


def _is_database_exception(exc: BaseException) -> bool:
    return any(
        cls.__module__.partition(".")[0] in _DATABASE_PACKAGES for cls in type(exc).__mro__
    )


def contains_database_exception(exc: BaseException) -> bool:
    return any(_is_database_exception(item) for item in _exception_chain(exc))


def _qualified_name(exc: BaseException) -> str:
    cls = type(exc)
    return f"{cls.__module__}.{cls.__qualname__}"


def _sql_operation(statement: object) -> str:
    if isinstance(statement, str):
        match = _FIRST_WORD_PATTERN.match(statement)
        if match and match.group(1).upper() in _SQL_OPERATIONS:
            return match.group(1).upper()
    return "OTHER"


def _safe_value(value: object, pattern: re.Pattern[str]) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def database_exception_fields(exc: BaseException) -> dict[str, Any]:
    """Diagnostics for a database exception chain, free of data values."""
    chain = _exception_chain(exc)
    fields: dict[str, Any] = {
        "error_type": _qualified_name(exc),
        "error_chain": [_qualified_name(item) for item in chain],
        "db_operation": "OTHER",
    }
    for item in chain:
        # sqlalchemy.exc.StatementError carries the SQL text; only its first
        # keyword is kept, since literal SQL can contain values.
        statement = getattr(item, "statement", None)
        if statement is not None and fields["db_operation"] == "OTHER":
            fields["db_operation"] = _sql_operation(statement)
        # psycopg.Error carries the SQLSTATE code and diagnostic fields.
        sqlstate = _safe_value(getattr(item, "sqlstate", None), _SQLSTATE_PATTERN)
        if sqlstate is not None:
            fields.setdefault("db_sqlstate", sqlstate)
        diag = getattr(item, "diag", None)
        for attribute, key in (("table_name", "db_table"), ("constraint_name", "db_constraint")):
            value = _safe_value(getattr(diag, attribute, None), _IDENTIFIER_PATTERN)
            if value is not None:
                fields.setdefault(key, value)
    return fields


def safe_traceback(exc: BaseException) -> str:
    """A traceback with every frame, but no exception messages."""
    parts: list[str] = []
    chain = list(reversed(_exception_chain(exc)))  # oldest first, like Python
    for index, item in enumerate(chain):
        if index:
            caused = item.__cause__ is chain[index - 1]
            parts.append(_CAUSE_SEPARATOR if caused else _CONTEXT_SEPARATOR)
        if item.__traceback__ is not None:
            parts.append("Traceback (most recent call last):\n")
            parts.extend(traceback.format_list(traceback.extract_tb(item.__traceback__)))
        parts.append(f"{_qualified_name(item)}: {WITHHELD_MESSAGE}\n")
    return "".join(parts).rstrip("\n")


class DatabaseExceptionFilter(logging.Filter):
    """Replace database exceptions on log records with safe diagnostics.

    Attach to a logger to clean records before any handler (including ones
    added later, such as a log shipper) sees them, or to a handler to clean
    everything that handler writes. Never drops a record.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        if exc is not None and contains_database_exception(exc):
            for key, value in database_exception_fields(exc).items():
                setattr(record, key, value)
            record.exc_info = None
            # Standard formatters print exc_text when exc_info is absent.
            record.exc_text = safe_traceback(exc)
        return True
