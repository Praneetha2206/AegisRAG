"""Health-check endpoints for container orchestrators and load balancers.

* ``/live``: is the process running and able to answer? Never checks
  dependencies, so a database outage does not get the container restarted.
* ``/ready``: can the application serve traffic? Runs the registered
  dependency checks and answers 503 if any fails, so traffic is held back.
"""

from collections.abc import Mapping
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status

from app.schemas.health import LivenessResponse, ReadinessResponse, ReadinessStatus
from app.services.health import ReadinessCheck, run_readiness_checks

router = APIRouter()


def get_readiness_checks(request: Request) -> Mapping[str, ReadinessCheck]:
    """Readiness checks registered on the application by the factory."""
    return request.app.state.readiness_checks


@router.get("/live", response_model=LivenessResponse, summary="Liveness probe")
async def liveness() -> LivenessResponse:
    return LivenessResponse()


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness probe",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
async def readiness(
    response: Response,
    checks: Annotated[Mapping[str, ReadinessCheck], Depends(get_readiness_checks)],
) -> ReadinessResponse:
    result = await run_readiness_checks(checks)
    if result.status is ReadinessStatus.NOT_READY:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return result
