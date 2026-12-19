"""Unversioned root endpoint describing where the API lives."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.schemas.root import RootResponse

router = APIRouter()


@router.get("/", response_model=RootResponse, summary="Service information")
async def root(settings: Annotated[Settings, Depends(get_settings)]) -> RootResponse:
    # Deliberately omits the environment, version and dependency details.
    return RootResponse(
        name=settings.app_name,
        api_prefix=settings.api_prefix,
        docs_url="/docs" if settings.docs_enabled else None,
    )
