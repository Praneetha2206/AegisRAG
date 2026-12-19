"""Application factory.

Run with Uvicorn's factory mode, which calls ``create_app()`` at start-up
instead of building an app when this module is imported:

    uvicorn app.main:create_app --factory
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api import root
from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.errors import UnhandledExceptionMiddleware, register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import REQUEST_ID_HEADER, RequestContextMiddleware
from app.services.health import ReadinessCheck

logger = logging.getLogger("aegisrag.app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    # Configuration only: no secrets are logged here.
    logger.info(
        "application_started",
        extra={
            "app_name": settings.app_name,
            "environment": settings.environment.value,
            "version": __version__,
            "api_prefix": settings.api_prefix,
        },
    )
    yield
    logger.info("application_stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build a configured FastAPI application.

    ``settings`` defaults to :func:`get_settings`. Passing a ``Settings``
    object (as tests do) makes every ``Depends(get_settings)`` in the app
    receive that same object, so configuration is never read from two places.
    """
    settings = settings or get_settings()
    configure_logging(debug=settings.debug)

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        # Never pass settings.debug here: Starlette's debug mode returns full
        # stack traces to clients. Debug only raises the log level.
        debug=False,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.dependency_overrides[get_settings] = lambda: settings
    # Dependency checks are registered here as integrations are added
    # (PostgreSQL, ChromaDB, Ollama). None exist yet.
    app.state.readiness_checks: dict[str, ReadinessCheck] = {}

    # Middleware added last runs first. Resulting order, outermost first:
    #   RequestContextMiddleware      request ID and logging for everything,
    #                                 including CORS preflight responses
    #   CORSMiddleware                only when origins are configured
    #   UnhandledExceptionMiddleware  generic 500 sent back through CORS
    app.add_middleware(UnhandledExceptionMiddleware)
    if settings.cors_allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allowed_origins,
            # Authentication will use bearer tokens, not cookies.
            allow_credentials=False,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
            allow_headers=["Authorization", "Content-Type", REQUEST_ID_HEADER],
            expose_headers=[REQUEST_ID_HEADER],
            max_age=600,
        )
    app.add_middleware(RequestContextMiddleware)

    register_exception_handlers(app)

    app.include_router(root.router)
    app.include_router(api_router, prefix=settings.api_prefix)
    return app
