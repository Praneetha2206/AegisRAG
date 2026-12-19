"""Readiness checks for external dependencies.

A readiness check is an async callable that returns normally when its
dependency is usable and raises an exception when it is not. Checks are
registered by name on ``app.state.readiness_checks``, for example::

    app.state.readiness_checks["postgres"] = database.check_readiness

Current behaviour: when a database is configured, the application lifespan
registers a "postgres" check (``SELECT 1``, run in a worker thread).
ChromaDB and Ollama are not integrated yet. Without a database the
``checks`` object is empty. A dependency is never reported as healthy
without being checked.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping

from app.schemas.health import (
    CheckStatus,
    DependencyCheck,
    ReadinessResponse,
    ReadinessStatus,
)

ReadinessCheck = Callable[[], Awaitable[None]]

# A dependency that does not answer within this time is treated as down, so a
# hanging service cannot hang the readiness probe.
DEFAULT_CHECK_TIMEOUT_SECONDS = 2.0

logger = logging.getLogger("aegisrag.health")


async def _run_check(name: str, check: ReadinessCheck, timeout: float) -> DependencyCheck:
    try:
        async with asyncio.timeout(timeout):
            await check()
    except Exception as exc:
        # The reason stays in the server log; the response only says "fail",
        # so connection strings or hostnames are never exposed to callers.
        logger.warning(
            "readiness_check_failed",
            extra={"check": name, "error_type": type(exc).__name__},
        )
        return DependencyCheck(status=CheckStatus.FAIL)
    return DependencyCheck(status=CheckStatus.PASS)


async def run_readiness_checks(
    checks: Mapping[str, ReadinessCheck],
    timeout: float = DEFAULT_CHECK_TIMEOUT_SECONDS,
) -> ReadinessResponse:
    """Run all checks concurrently; ready only if every check passes."""
    names = list(checks)
    results = await asyncio.gather(*(_run_check(n, checks[n], timeout) for n in names))
    by_name = dict(zip(names, results, strict=True))
    all_passed = all(result.status is CheckStatus.PASS for result in results)
    return ReadinessResponse(
        status=ReadinessStatus.READY if all_passed else ReadinessStatus.NOT_READY,
        checks=by_name,
    )
