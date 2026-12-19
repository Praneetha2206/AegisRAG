"""Version 1 API router: collects every v1 endpoint module.

The URL prefix (``/api/v1``) is applied by the application factory from
``Settings.api_prefix``, so this module stays independent of start-up logic.
"""

from fastapi import APIRouter

from app.api.v1.endpoints import health

api_router = APIRouter()
api_router.include_router(health.router, prefix="/health", tags=["health"])
