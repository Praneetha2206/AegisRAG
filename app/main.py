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
from app.api.errors import register_service_error_handler
from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.errors import UnhandledExceptionMiddleware, register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import REQUEST_ID_HEADER, RequestContextMiddleware
from app.db.session import Database
from app.security.rate_limit import SlidingWindowRateLimiter
from app.services.auth import AuthService
from app.services.health import ReadinessCheck

logger = logging.getLogger("aegisrag.app")


READINESS_CHECK_POSTGRES = "postgres"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings

    # The engine is created here, not at import time, and does not connect
    # yet: a database that is down delays readiness, not start-up. Migrations
    # are never run automatically; see README "Database migrations".
    database: Database | None = None
    if settings.database_url is not None:
        database = Database.from_settings(settings)
        app.state.database = database
        app.state.readiness_checks[READINESS_CHECK_POSTGRES] = database.check_readiness

    # Configuration only: no secrets (and never the database URL) are logged.
    logger.info(
        "application_started",
        extra={
            "app_name": settings.app_name,
            "environment": settings.environment.value,
            "version": __version__,
            "api_prefix": settings.api_prefix,
            "database_configured": database is not None,
            "authentication_configured": app.state.auth is not None,
            "self_registration_enabled": settings.self_registration_enabled,
        },
    )
    try:
        yield
    finally:
        if database is not None:
            app.state.readiness_checks.pop(READINESS_CHECK_POSTGRES, None)
            app.state.database = None
            database.dispose()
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
    # Readiness checks are registered by name as integrations start up.
    # PostgreSQL registers "postgres" in the lifespan when configured;
    # ChromaDB and Ollama will follow in later milestones.
    app.state.readiness_checks: dict[str, ReadinessCheck] = {}
    # Set by the lifespan when a database is configured.
    app.state.database = None
    # Authentication needs a signing key; without one, auth endpoints and
    # protected endpoints answer 503 (fail closed). Production requires it.
    app.state.auth = AuthService.from_settings(settings) if settings.jwt_secret_key else None
    # One limiter per application, shared by login, register and refresh,
    # each counted separately per client IP.
    app.state.auth_rate_limiter = SlidingWindowRateLimiter(settings.auth_rate_limit_per_minute)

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
    register_service_error_handler(app)

    app.include_router(root.router)
    app.include_router(api_router, prefix=settings.api_prefix)
    return app
