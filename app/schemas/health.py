"""Health-check response schemas."""

from enum import StrEnum

from pydantic import BaseModel


class LivenessStatus(StrEnum):
    ALIVE = "alive"


class LivenessResponse(BaseModel):
    status: LivenessStatus = LivenessStatus.ALIVE


class CheckStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"


class ReadinessStatus(StrEnum):
    READY = "ready"
    NOT_READY = "not_ready"


class DependencyCheck(BaseModel):
    status: CheckStatus


class ReadinessResponse(BaseModel):
    """Readiness result. ``checks`` lists only dependencies actually checked."""

    status: ReadinessStatus
    checks: dict[str, DependencyCheck]
