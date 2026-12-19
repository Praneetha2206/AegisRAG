"""API tests for error formatting, request IDs and request logging."""

import re
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from app.core.errors import ApiError
from tests.support import client_for

pytestmark = pytest.mark.anyio

GENERATED_ID = re.compile(r"^[0-9a-f]{32}$")


def add_test_routes(app: FastAPI) -> None:
    """Routes that exist only in tests, to trigger each kind of error."""

    @app.get("/test/items/{item_id}")
    async def get_item(item_id: int, limit: int = 10) -> dict[str, int]:
        return {"item_id": item_id, "limit": limit}

    @app.get("/test/forbidden")
    async def forbidden() -> None:
        raise ApiError(403, "You may not do that.", code="action_forbidden")

    @app.get("/test/plain-http-exception")
    async def plain_http_exception() -> None:
        raise HTTPException(status_code=403, detail="You may not do that.")

    @app.get("/test/unauthorized")
    async def unauthorized() -> None:
        raise ApiError(
            401, "Authentication is required.", headers={"WWW-Authenticate": "Bearer"}
        )

    @app.get("/test/stream-fails-midway")
    async def stream_fails_midway() -> StreamingResponse:
        async def chunks():
            yield b"first chunk"
            raise RuntimeError("stream broke")

        return StreamingResponse(chunks(), status_code=200, media_type="text/plain")

    @app.get("/test/crash")
    async def crash() -> None:
        raise RuntimeError("database password is hunter2")


@pytest.fixture
async def error_client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    add_test_routes(app)
    # The 500 handler responds, then Starlette re-raises so servers can log
    # the error; don't turn that into a test failure.
    async with client_for(app, raise_app_exceptions=False) as client:
        yield client


# --- Consistent error format ------------------------------------------------


async def test_unknown_route_returns_error_envelope(error_client: httpx.AsyncClient) -> None:
    response = await error_client.get("/does-not-exist")

    assert response.status_code == 404
    assert response.headers["content-type"] == "application/json"
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert error["message"] == "Not Found"
    assert error["request_id"] == response.headers["x-request-id"]


async def test_wrong_method_returns_405_with_allow_header(
    error_client: httpx.AsyncClient,
) -> None:
    response = await error_client.post("/api/v1/health/live")

    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"
    assert "GET" in response.headers["allow"]


async def test_api_error_returns_its_public_message_and_code(
    error_client: httpx.AsyncClient,
) -> None:
    response = await error_client.get("/test/forbidden")

    assert response.status_code == 403
    assert response.json()["error"] == {
        "code": "action_forbidden",
        "message": "You may not do that.",
        "request_id": response.headers["x-request-id"],
    }


async def test_plain_http_exception_keeps_status_but_uses_standard_phrase(
    error_client: httpx.AsyncClient,
) -> None:
    response = await error_client.get("/test/plain-http-exception")

    assert response.status_code == 403
    assert response.json()["error"] == {
        "code": "forbidden",
        "message": "Forbidden",
        "request_id": response.headers["x-request-id"],
    }


async def test_api_error_keeps_required_headers(error_client: httpx.AsyncClient) -> None:
    response = await error_client.get("/test/unauthorized")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["error"]["code"] == "unauthorized"
    assert response.json()["error"]["message"] == "Authentication is required."


async def test_validation_error_lists_invalid_fields(error_client: httpx.AsyncClient) -> None:
    response = await error_client.get("/test/items/abc?limit=xyz")

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["message"] == "The request is invalid."
    locations = sorted(detail["location"] for detail in error["details"])
    assert locations == [["path", "item_id"], ["query", "limit"]]
    for detail in error["details"]:
        assert set(detail) == {"location", "message", "type"}


async def test_unhandled_exception_returns_generic_500(error_client: httpx.AsyncClient) -> None:
    response = await error_client.get("/test/crash")

    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "code": "internal_error",
            "message": "An unexpected error occurred.",
            "request_id": response.headers["x-request-id"],
        }
    }


async def test_unhandled_exception_is_logged_server_side(
    error_client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("ERROR", logger="aegisrag.errors"):
        response = await error_client.get("/test/crash")

    [record] = [r for r in caplog.records if r.message == "unhandled_exception"]
    assert record.request_id == response.headers["x-request-id"]
    assert record.path == "/test/crash"
    assert record.exc_info is not None


async def test_successful_responses_are_unchanged(error_client: httpx.AsyncClient) -> None:
    response = await error_client.get("/test/items/5?limit=3")

    assert response.status_code == 200
    assert response.json() == {"item_id": 5, "limit": 3}


# --- Request IDs ------------------------------------------------------------


async def test_request_id_is_generated_when_missing(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/v1/health/live")

    assert GENERATED_ID.fullmatch(response.headers["x-request-id"])


async def test_each_request_gets_a_different_id(client: httpx.AsyncClient) -> None:
    ids = {(await client.get("/api/v1/health/live")).headers["x-request-id"] for _ in range(5)}

    assert len(ids) == 5


async def test_valid_client_request_id_is_echoed(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/v1/health/live", headers={"X-Request-ID": "trace-42.a_b"})

    assert response.headers["x-request-id"] == "trace-42.a_b"


async def test_invalid_client_request_id_is_replaced(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/v1/health/live", headers={"X-Request-ID": "bad id;x=1"})

    assert GENERATED_ID.fullmatch(response.headers["x-request-id"])


async def test_request_id_header_present_on_500(error_client: httpx.AsyncClient) -> None:
    response = await error_client.get("/test/crash", headers={"X-Request-ID": "crash-1"})

    assert response.headers["x-request-id"] == "crash-1"
    assert response.json()["error"]["request_id"] == "crash-1"


# --- Request logging --------------------------------------------------------


async def test_each_request_is_logged_with_its_request_id(
    client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="aegisrag.request"):
        response = await client.get("/api/v1/health/live", headers={"X-Request-ID": "log-1"})

    [record] = [r for r in caplog.records if r.message == "request_completed"]
    assert record.request_id == "log-1" == response.headers["x-request-id"]
    assert record.method == "GET"
    assert record.path == "/api/v1/health/live"
    assert record.status_code == 200
    assert record.duration_ms >= 0


async def test_query_string_is_not_logged(
    client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="aegisrag.request"):
        await client.get("/api/v1/health/live?token=super-secret-value")

    [record] = [r for r in caplog.records if r.message == "request_completed"]
    assert record.path == "/api/v1/health/live"
    assert "super-secret-value" not in caplog.text


async def test_failed_request_is_logged_as_500(
    error_client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="aegisrag.request"):
        await error_client.get("/test/crash")

    [record] = [r for r in caplog.records if r.message == "request_failed"]
    assert record.status_code == 500


async def test_unhandled_exception_is_logged_once(
    error_client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("ERROR", logger="aegisrag.errors"):
        await error_client.get("/test/crash")

    assert [r.message for r in caplog.records] == ["unhandled_exception"]


async def test_request_id_header_is_not_duplicated_on_500(
    error_client: httpx.AsyncClient,
) -> None:
    response = await error_client.get("/test/crash", headers={"X-Request-ID": "once-1"})

    assert response.headers.get_list("x-request-id") == ["once-1"]


# --- Logged status for failures before and after headers are sent -----------


async def test_exception_before_headers_logs_500(
    error_client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="aegisrag.request"):
        response = await error_client.get("/test/crash")

    [record] = [r for r in caplog.records if r.message == "request_failed"]
    assert response.status_code == 500
    assert record.status_code == 500


async def test_exception_after_headers_logs_status_actually_sent(
    error_client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="aegisrag.request"):
        response = await error_client.get("/test/stream-fails-midway")

    [record] = [r for r in caplog.records if r.message == "request_failed"]
    # The client already received 200 and part of the body; no 500 could be sent.
    assert response.status_code == 200
    assert response.content == b"first chunk"
    assert record.status_code == 200
    assert record.response_started is True


async def test_exception_after_headers_is_still_logged_server_side(
    error_client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("ERROR", logger="aegisrag.errors"):
        await error_client.get("/test/stream-fails-midway")

    [record] = [r for r in caplog.records if r.message == "unhandled_exception"]
    assert record.path == "/test/stream-fails-midway"
