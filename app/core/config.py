"""Centralised application configuration.

All runtime configuration is read here, once, from environment variables and
an optional local ``.env`` file. The rest of the application should depend on
:func:`get_settings` instead of reading ``os.environ`` directly.

Precedence, highest first:

1. Arguments passed to ``Settings(...)`` (used by tests).
2. Environment variables (used in Docker and production).
3. The project's ``.env`` file (local development only; never committed).
4. The defaults declared on :class:`Settings`.

Every variable uses the ``AEGIS_`` prefix, for example ``AEGIS_DEBUG=true``.
The prefix prevents clashes with unrelated variables such as ``DEBUG`` that
other tools on the same machine or container might set.

Secrets policy: any future secret (JWT key, database password, ...) must be
declared as ``pydantic.SecretStr`` with no default value. ``SecretStr`` is
masked as ``'**********'`` in ``repr()``, ``str()`` and JSON dumps, so logging
or printing the settings object cannot leak it. Never log
``secret.get_secret_value()``.
"""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, StringConstraints, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# app/core/config.py -> parents[2] is the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Environment(StrEnum):
    """Deployment environments the application knows how to run in."""

    DEVELOPMENT = "development"
    PRODUCTION = "production"


class Settings(BaseSettings):
    """Typed, validated application settings."""

    model_config = SettingsConfigDict(
        env_prefix="AEGIS_",
        # Absolute path, so the file is found whatever the working directory.
        # A missing file is not an error: containers use real env variables.
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        # Ignore unrelated keys in .env (for example Docker Compose values).
        extra="ignore",
        # Settings are read-only after start-up.
        frozen=True,
    )

    app_name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ] = "AegisRAG"
    environment: Environment = Environment.DEVELOPMENT
    api_version: Annotated[str, Field(pattern=r"^v[1-9][0-9]*$")] = "v1"
    # Off by default so that a missing variable can never turn debug on in
    # production. Enable it explicitly for local development in .env.
    debug: bool = False

    @model_validator(mode="after")
    def _reject_debug_in_production(self) -> Self:
        if self.environment is Environment.PRODUCTION and self.debug:
            raise ValueError("debug must be disabled when environment is 'production'")
        return self

    @property
    def api_prefix(self) -> str:
        """URL prefix for versioned API routes, for example ``/api/v1``."""
        return f"/api/{self.api_version}"


@lru_cache
def get_settings() -> Settings:
    """Return the application settings, loaded once and then reused.

    Use this as a FastAPI dependency (``Depends(get_settings)``) so tests can
    replace it through ``app.dependency_overrides``.
    """
    return Settings()
