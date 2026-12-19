"""Unit tests for app.services.health readiness checks."""

import asyncio

import pytest

from app.schemas.health import CheckStatus, ReadinessStatus
from app.services.health import run_readiness_checks


async def passing_check() -> None:
    return None


async def failing_check() -> None:
    raise ConnectionError("postgresql://admin:secret@db:5432 refused")


async def hanging_check() -> None:
    await asyncio.sleep(10)


def test_no_registered_checks_means_ready_with_empty_checks() -> None:
    result = asyncio.run(run_readiness_checks({}))

    assert result.status is ReadinessStatus.READY
    assert result.checks == {}


def test_all_checks_passing_is_ready() -> None:
    result = asyncio.run(run_readiness_checks({"a": passing_check, "b": passing_check}))

    assert result.status is ReadinessStatus.READY
    assert {name: c.status for name, c in result.checks.items()} == {
        "a": CheckStatus.PASS,
        "b": CheckStatus.PASS,
    }


def test_one_failing_check_makes_service_not_ready() -> None:
    result = asyncio.run(
        run_readiness_checks({"postgres": failing_check, "chroma": passing_check})
    )

    assert result.status is ReadinessStatus.NOT_READY
    assert result.checks["postgres"].status is CheckStatus.FAIL
    assert result.checks["chroma"].status is CheckStatus.PASS


def test_failure_details_are_not_included_in_result() -> None:
    result = asyncio.run(run_readiness_checks({"postgres": failing_check}))

    serialised = result.model_dump_json()
    assert "secret" not in serialised
    assert "refused" not in serialised


def test_failure_is_logged_without_exception_message(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="aegisrag.health"):
        asyncio.run(run_readiness_checks({"postgres": failing_check}))

    [record] = [r for r in caplog.records if r.message == "readiness_check_failed"]
    assert record.check == "postgres"
    assert record.error_type == "ConnectionError"
    assert "secret" not in caplog.text


def test_hanging_check_times_out_as_failure() -> None:
    result = asyncio.run(run_readiness_checks({"ollama": hanging_check}, timeout=0.05))

    assert result.status is ReadinessStatus.NOT_READY
    assert result.checks["ollama"].status is CheckStatus.FAIL


def test_checks_run_concurrently() -> None:
    async def slow_check() -> None:
        await asyncio.sleep(0.2)

    async def measure() -> float:
        loop = asyncio.get_running_loop()
        started = loop.time()
        await run_readiness_checks({f"c{i}": slow_check for i in range(5)})
        return loop.time() - started

    # Five 0.2 s checks run one after another would take about 1 s.
    assert asyncio.run(measure()) < 0.6
