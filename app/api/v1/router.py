"""Version 1 API router: collects every v1 endpoint module.

The URL prefix (``/api/v1``) is applied by the application factory from
``Settings.api_prefix``, so this module stays independent of start-up logic.
"""

from fastapi import APIRouter

from app.api.v1.endpoints import auth, documents, health, rag, roles, users

api_router = APIRouter()
api_router.include_router(health.router, prefix="/health", tags=["health"])
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(roles.roles_router, prefix="/roles", tags=["roles"])
api_router.include_router(roles.permissions_router, prefix="/permissions", tags=["roles"])
api_router.include_router(documents.router, prefix="/documents", tags=["documents"])
api_router.include_router(rag.router, tags=["search"])
