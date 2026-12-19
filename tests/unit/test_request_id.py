"""Unit tests for request ID validation in app.core.middleware."""

import re

import pytest

from app.core.middleware import resolve_request_id

GENERATED_ID = re.compile(r"^[0-9a-f]{32}$")


@pytest.mark.parametrize(
    "incoming",
    ["abc123", "req-2026.12.19_01", "A" * 128, "550e8400-e29b-41d4-a716-446655440000"],
)
def test_valid_incoming_request_id_is_reused(incoming: str) -> None:
    assert resolve_request_id(incoming) == incoming


@pytest.mark.parametrize(
    "incoming",
    [
        None,
        "",
        "A" * 129,
        "has space",
        "line\nbreak",
        "carriage\rreturn",
        '{"json": true}',
        "semi;colon",
        "ünïcode",
    ],
)
def test_missing_or_unsafe_request_id_is_replaced(incoming: str | None) -> None:
    request_id = resolve_request_id(incoming)

    assert request_id != incoming
    assert GENERATED_ID.fullmatch(request_id)


def test_generated_request_ids_are_unique() -> None:
    assert len({resolve_request_id(None) for _ in range(1000)}) == 1000
