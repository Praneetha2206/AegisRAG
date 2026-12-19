"""Unit tests for app.core.logging."""

import json
import logging

from app.core.logging import (
    APP_LOGGER_NAME,
    JsonFormatter,
    RequestIdFilter,
    configure_logging,
    request_id_context,
)


def make_record(message: str = "event", **extra: object) -> logging.LogRecord:
    record = logging.LogRecord("aegisrag.test", logging.INFO, __file__, 1, message, None, None)
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_json_formatter_produces_one_json_object_per_record() -> None:
    output = JsonFormatter().format(make_record("request_completed", status_code=200))

    entry = json.loads(output)
    assert "\n" not in output
    assert entry["message"] == "request_completed"
    assert entry["level"] == "INFO"
    assert entry["logger"] == "aegisrag.test"
    assert entry["status_code"] == 200
    assert "timestamp" in entry


def test_json_formatter_includes_exception_for_server_logs() -> None:
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        record = logging.LogRecord(
            "aegisrag.test", logging.ERROR, __file__, 1, "failed", None, sys.exc_info()
        )

    entry = json.loads(JsonFormatter().format(record))

    assert "RuntimeError: boom" in entry["exception"]


def test_request_id_filter_uses_current_context() -> None:
    token = request_id_context.set("req-123")
    try:
        record = make_record()
        RequestIdFilter().filter(record)
    finally:
        request_id_context.reset(token)

    assert record.request_id == "req-123"


def test_request_id_filter_keeps_explicit_request_id() -> None:
    record = make_record(request_id="explicit")

    RequestIdFilter().filter(record)

    assert record.request_id == "explicit"


def test_configure_logging_is_idempotent_and_sets_level() -> None:
    logger = logging.getLogger(APP_LOGGER_NAME)
    original_handlers = list(logger.handlers)
    original_level = logger.level
    try:
        configure_logging(debug=True)
        configure_logging(debug=True)
        ours = [h for h in logger.handlers if getattr(h, "_aegisrag", False)]

        assert len(ours) == 1
        assert logger.level == logging.DEBUG

        configure_logging(debug=False)
        assert logger.level == logging.INFO
    finally:
        logger.handlers[:] = original_handlers
        logger.setLevel(original_level)
