"""Structured (JSON) application logging.

Every record from the ``aegisrag`` logger hierarchy is written as one JSON
object per line, which log collectors can parse without fragile regexes.
The current request ID is attached automatically.

Rules for callers:

* Use ``logging.getLogger("aegisrag.<module>")``.
* Log a short event name as the message and put data in ``extra``:
  ``logger.info("request_completed", extra={"status_code": 200})``.
* Never log passwords, tokens, secrets, query strings or document contents.
* Pass exceptions as ``exc_info``, never as text: database exceptions are
  then logged without their messages (see ``app.core.exception_logging``).
"""

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from app.core.exception_logging import DatabaseExceptionFilter

APP_LOGGER_NAME = "aegisrag"

# Loggers that can receive database exceptions from outside our own modules,
# or that log them before the record reaches any handler. A logger-level
# filter cleans the record itself, so every handler (including ones added
# later) sees only the safe version.
DATABASE_EXCEPTION_LOGGERS = (
    "aegisrag.errors",  # unhandled request exceptions (app.core.errors)
    "uvicorn.error",  # "Exception in ASGI application" after the re-raise
    "sqlalchemy.pool.impl.QueuePool",  # connection pool failures
)

# One shared instance, so adding it again is a no-op (filters are compared
# by identity).
_database_exception_filter = DatabaseExceptionFilter()

# Request ID of the request being handled in the current task, if any.
request_id_context: ContextVar[str | None] = ContextVar("request_id", default=None)

# Attributes every LogRecord has; anything else was passed through ``extra``.
_STANDARD_RECORD_ATTRIBUTES = frozenset(
    vars(logging.LogRecord("", 0, "", 0, "", None, None))
) | {"message", "asctime", "taskName"}


class RequestIdFilter(logging.Filter):
    """Attach the current request ID unless the caller already supplied one."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "request_id", None) is None:
            record.request_id = request_id_context.get()
        return True


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD_RECORD_ATTRIBUTES and not key.startswith("_"):
                entry[key] = value
        if record.exc_info:
            # Stack traces go to the server log only, never to clients.
            entry["exception"] = self.formatException(record.exc_info)
        elif record.exc_text:
            # Already rendered, e.g. a safe traceback for a database error.
            entry["exception"] = record.exc_text
        return json.dumps(entry, default=str)


def configure_logging(*, debug: bool) -> None:
    """Configure the ``aegisrag`` logger. Safe to call more than once."""
    logger = logging.getLogger(APP_LOGGER_NAME)
    logger.setLevel(logging.DEBUG if debug else logging.INFO)

    if not any(getattr(handler, "_aegisrag", False) for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        handler.addFilter(RequestIdFilter())
        # Covers database exceptions logged by any aegisrag.* module.
        handler.addFilter(_database_exception_filter)
        handler._aegisrag = True  # type: ignore[attr-defined]  # marks our handler
        logger.addHandler(handler)

    for name in DATABASE_EXCEPTION_LOGGERS:
        logging.getLogger(name).addFilter(_database_exception_filter)
