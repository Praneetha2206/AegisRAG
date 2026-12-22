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

from pydantic import Field, SecretStr, StringConstraints, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError

# app/core/config.py -> parents[2] is the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# A browser origin: scheme, host and optional port. No path, no trailing
# slash and no wildcards, so "*" can never be configured.
_ORIGIN_PATTERN = r"^https?://[A-Za-z0-9.-]+(:[0-9]{1,5})?$"

# The only supported database driver: PostgreSQL through Psycopg 3.
DATABASE_DRIVER = "postgresql+psycopg"

# HS256 keys shorter than the hash output (32 bytes) weaken the signature.
JWT_SECRET_MIN_BYTES = 32
# Fragments that mark a copied example value rather than a generated secret.
_PLACEHOLDER_SECRET_MARKERS = ("change-me", "changeme", "placeholder", "example", "your-secret")

# OWASP minimum for Argon2id: 19 MiB memory, 2 iterations. Enforced in production.
ARGON2_MIN_PRODUCTION_MEMORY_KIB = 19_456
ARGON2_MIN_PRODUCTION_TIME_COST = 2

MEBIBYTE = 1024 * 1024

# An HTTP(S) service URL: scheme, host, optional port, no path, no query, no
# credentials. Keeps secrets out of URLs and makes the URL safe to log.
_SERVICE_URL_PATTERN = r"^https?://[A-Za-z0-9._-]+(:[0-9]{1,5})?$"
# Model and collection names (Ollama tags such as "qwen3:4b").
_MODEL_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,99}$"


class InjectionPolicy(StrEnum):
    """What to do with a retrieved chunk that looks like instructions."""

    EXCLUDE = "exclude"  # leave it out of the prompt (default)
    ANNOTATE = "annotate"  # keep it, marked as suspicious, inside the data block


def parse_database_url(raw_url: str) -> URL:
    """Parse and check a PostgreSQL URL without ever echoing it.

    Error messages never contain the URL, because it includes the password.
    """
    try:
        url = make_url(raw_url)
    except ArgumentError:
        raise ValueError("database URL is not a valid SQLAlchemy URL") from None
    if url.drivername != DATABASE_DRIVER:
        raise ValueError(f"database URL must use the '{DATABASE_DRIVER}' driver")
    if not url.database:
        raise ValueError("database URL must include a database name")
    return url


def check_jwt_secret(secret: str) -> None:
    """Reject secrets that are too short or obviously not random.

    Error messages never contain the secret.
    """
    if len(secret.encode("utf-8")) < JWT_SECRET_MIN_BYTES:
        raise ValueError(f"jwt_secret_key must be at least {JWT_SECRET_MIN_BYTES} bytes")
    lowered = secret.lower()
    if any(marker in lowered for marker in _PLACEHOLDER_SECRET_MARKERS):
        raise ValueError("jwt_secret_key looks like a placeholder; generate a random secret")
    if len(set(secret)) < 10:
        raise ValueError("jwt_secret_key is not random enough; generate a random secret")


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
        # Never copy rejected values into validation errors: a database URL
        # contains a password, and errors end up in logs and tracebacks.
        hide_input_in_errors=True,
    )

    app_name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ] = "AegisRAG"
    environment: Environment = Environment.DEVELOPMENT
    api_version: Annotated[str, Field(pattern=r"^v[1-9][0-9]*$")] = "v1"
    # Off by default so that a missing variable can never turn debug on in
    # production. Enable it explicitly for local development in .env.
    # Debug only raises the log level; it never sends stack traces to clients.
    debug: bool = False
    # Browser origins allowed to call the API cross-origin, as a JSON list:
    # AEGIS_CORS_ALLOWED_ORIGINS=["http://localhost:3000"]
    # Empty by default: no cross-origin browser access at all.
    cors_allowed_origins: list[Annotated[str, Field(pattern=_ORIGIN_PATTERN)]] = []

    # PostgreSQL connection URL, e.g. postgresql+psycopg://user:pass@host:5432/db.
    # SecretStr: shown as '**********' when printed or logged. Optional in
    # development (the app then runs without a database); required in
    # production.
    database_url: SecretStr | None = None
    # Connection pool: up to pool_size + max_overflow connections per process.
    database_pool_size: Annotated[int, Field(ge=1, le=100)] = 5
    database_max_overflow: Annotated[int, Field(ge=0, le=100)] = 10
    # How long a request waits for a free pooled connection before failing.
    database_pool_timeout_seconds: Annotated[float, Field(gt=0, le=120)] = 10
    # How long to wait for PostgreSQL to accept a new connection.
    database_connect_timeout_seconds: Annotated[int, Field(ge=1, le=60)] = 5
    # Server-side limit for any single SQL statement (0 disables it).
    database_statement_timeout_ms: Annotated[int, Field(ge=0, le=3_600_000)] = 30_000

    # --- Authentication ---------------------------------------------------
    # HMAC key that signs access tokens (HS256). Secret; at least 32 bytes.
    # Generate with: python -c "import secrets; print(secrets.token_urlsafe(48))"
    # Optional in development (authentication endpoints are then unavailable);
    # required in production. Changing it invalidates every access token.
    jwt_secret_key: SecretStr | None = None
    jwt_issuer: Annotated[str, Field(pattern=r"^[A-Za-z0-9._:/-]{1,100}$")] = "aegisrag"
    jwt_audience: Annotated[str, Field(pattern=r"^[A-Za-z0-9._:/-]{1,100}$")] = "aegisrag-api"
    # Short-lived access tokens; sessions continue through refresh tokens.
    access_token_ttl_minutes: Annotated[int, Field(ge=1, le=60)] = 15
    # Each refresh token is valid this long, and is replaced on every use.
    refresh_token_ttl_days: Annotated[int, Field(ge=1, le=90)] = 7
    # Absolute limit for one login session, however often it is refreshed.
    refresh_session_max_days: Annotated[int, Field(ge=1, le=365)] = 30

    # Self-registration (POST /auth/register). Unset: enabled in development,
    # disabled in production. Set explicitly to override.
    allow_self_registration: bool | None = None

    # Argon2id cost. Defaults: RFC 9106 low-memory profile (about 60 ms and
    # 64 MiB per hash). Production requires at least the OWASP minimum.
    password_hash_time_cost: Annotated[int, Field(ge=1, le=10)] = 3
    password_hash_memory_kib: Annotated[int, Field(ge=8, le=1_048_576)] = 65_536
    password_hash_parallelism: Annotated[int, Field(ge=1, le=16)] = 4
    # Simultaneous hashes per process; each uses password_hash_memory_kib.
    password_hash_max_concurrency: Annotated[int, Field(ge=1, le=64)] = 4

    # Account lockout after repeated failed logins.
    login_max_failed_attempts: Annotated[int, Field(ge=1, le=100)] = 5
    login_lockout_minutes: Annotated[int, Field(ge=1, le=1440)] = 15
    # Requests per client IP per minute to login, register and refresh
    # (in-process limit; production should also limit at the reverse proxy).
    auth_rate_limit_per_minute: Annotated[int, Field(ge=1, le=10_000)] = 20

    # --- Document ingestion -------------------------------------------------
    # Where uploaded files are stored (local filesystem storage). Files are
    # named by random keys, never by their original names. Must not be
    # served by a web server: content is only available through the API,
    # after an access check.
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    # Largest accepted file. The request is refused before it is read when
    # its Content-Length is larger; bodies without one (chunked) are counted
    # while they are received and cut off at the limit.
    max_upload_bytes: Annotated[int, Field(ge=1024, le=512 * MEBIBYTE)] = 25 * MEBIBYTE
    # Process uploads in the API process right after the response. Disable
    # when a separate worker runs ``python -m scripts.ingestion process``.
    ingestion_auto_process: bool = True
    # A document stuck in "processing" longer than this (for example after
    # a crash) may be claimed again.
    ingestion_lease_seconds: Annotated[int, Field(ge=30, le=86_400)] = 600
    # Time limit for extracting one document's text, checked between pages
    # and parser blocks (it cannot interrupt a single parser call). Must be
    # shorter than the lease, so a slow document fails before another
    # worker would claim it again.
    extraction_timeout_seconds: Annotated[int, Field(ge=1, le=86_400)] = 120
    # Longest an upload transaction may stay open, enforced by PostgreSQL
    # (transaction_timeout, PostgreSQL 17 or later). Bounds the window in
    # which a stored file is not yet referenced by a committed row, so the
    # orphan clean-up can tell abandoned files from uploads in progress.
    upload_transaction_timeout_seconds: Annotated[int, Field(ge=5, le=1_800)] = 300
    # Extraction limits, against oversized and decompression-bomb files.
    pdf_max_pages: Annotated[int, Field(ge=1, le=100_000)] = 2_000
    extracted_text_max_chars: Annotated[int, Field(ge=1_000, le=100_000_000)] = 5_000_000
    # DOCX files are ZIP archives: limit on the decompressed main document.
    docx_max_uncompressed_bytes: Annotated[
        int, Field(ge=MEBIBYTE, le=1024 * MEBIBYTE)
    ] = 100 * MEBIBYTE
    # Chunking, in characters. The overlap repeats the end of one chunk at
    # the start of the next, so a sentence cut at a boundary stays findable.
    chunk_size_chars: Annotated[int, Field(ge=100, le=20_000)] = 1_000
    chunk_overlap_chars: Annotated[int, Field(ge=0, le=10_000)] = 150

    # --- Ollama (embeddings and generation) --------------------------------
    # Base URL of the Ollama server, for example http://127.0.0.1:11434.
    # Unset: no embeddings and no generation (documents are chunked but not
    # indexed, and the query endpoints answer 503). Required in production.
    ollama_base_url: Annotated[str, Field(pattern=_SERVICE_URL_PATTERN)] | None = None
    ollama_connect_timeout_seconds: Annotated[float, Field(gt=0, le=60)] = 5
    # Read timeouts: embedding one batch, generating one answer (CPU-only
    # generation with qwen3:4b takes 10-60 seconds).
    ollama_embed_timeout_seconds: Annotated[float, Field(gt=0, le=600)] = 60
    ollama_generate_timeout_seconds: Annotated[float, Field(gt=0, le=1_800)] = 180

    # --- Embeddings ---------------------------------------------------------
    embedding_model: Annotated[str, Field(pattern=_MODEL_NAME_PATTERN)] = "nomic-embed-text"
    # Must match the model; every vector is checked against it.
    embedding_dimensions: Annotated[int, Field(ge=8, le=8_192)] = 768
    # Optional Ollama model digest (sha256, as ``ollama list`` shows its
    # start). When set, the embedder refuses to work with any other build of
    # the model, and the digest becomes part of the model identifier, so
    # re-pulling a changed model forces a re-index instead of mixing vectors.
    embedding_model_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{12,64}$")] | None = None
    # Task prefixes the model was trained with (nomic-embed-text uses these).
    embedding_document_prefix: Annotated[str, Field(max_length=100)] = "search_document: "
    embedding_query_prefix: Annotated[str, Field(max_length=100)] = "search_query: "
    embedding_batch_size: Annotated[int, Field(ge=1, le=512)] = 32
    # Longest text sent to the model; longer input is refused, never cut.
    embedding_max_input_chars: Annotated[int, Field(ge=100, le=100_000)] = 6_000
    # Retries of one request after a connection error, timeout or 5xx.
    embedding_max_retries: Annotated[int, Field(ge=0, le=10)] = 3

    # --- ChromaDB -------------------------------------------------------------
    # Base URL of the Chroma server (v2 API). Chroma 1.x has no built-in
    # authentication: keep it on a private network, never publish its port.
    # Unset: indexing and retrieval are disabled.
    chroma_url: Annotated[str, Field(pattern=_SERVICE_URL_PATTERN)] | None = None
    chroma_tenant: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")] = "default_tenant"
    chroma_database: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")] = "default_database"
    # The collection name is this prefix plus a hash of the embedding model.
    chroma_collection_prefix: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{2,40}$")] = "aegisrag_chunks"
    chroma_timeout_seconds: Annotated[float, Field(gt=0, le=300)] = 15

    # --- Retrieval --------------------------------------------------------------
    retrieval_top_k: Annotated[int, Field(ge=1, le=50)] = 5
    retrieval_max_top_k: Annotated[int, Field(ge=1, le=50)] = 20
    # Candidates fetched per requested result, so results discarded by the
    # checks do not leave the answer short.
    retrieval_candidate_multiplier: Annotated[int, Field(ge=1, le=20)] = 3
    # Cosine distance (0 = same direction, 2 = opposite); worse is dropped.
    retrieval_max_distance: Annotated[float, Field(gt=0, le=2)] = 0.55
    # Document IDs per vector-store query filter (larger sets are split).
    retrieval_filter_batch_size: Annotated[int, Field(ge=1, le=5_000)] = 500

    # --- Generation ---------------------------------------------------------
    llm_model: Annotated[str, Field(pattern=_MODEL_NAME_PATTERN)] = "qwen3:4b"
    llm_temperature: Annotated[float, Field(ge=0, le=2)] = 0.1
    # Token budget for one answer, including the model's hidden reasoning.
    llm_max_output_tokens: Annotated[int, Field(ge=64, le=32_768)] = 2_048
    # Model context window (Ollama num_ctx).
    llm_context_tokens: Annotated[int, Field(ge=1_024, le=131_072)] = 8_192
    # Retrieved text placed in one prompt, at most.
    llm_max_context_chars: Annotated[int, Field(ge=500, le=200_000)] = 12_000
    # Longest answer returned; longer output is cut and marked incomplete.
    answer_max_chars: Annotated[int, Field(ge=200, le=100_000)] = 6_000
    # Simultaneous generations per process, and how long a request waits for
    # a free slot before it is refused with 503.
    llm_max_concurrency: Annotated[int, Field(ge=1, le=64)] = 2
    llm_queue_timeout_seconds: Annotated[float, Field(gt=0, le=600)] = 30
    question_max_chars: Annotated[int, Field(ge=10, le=10_000)] = 2_000
    # Questions per user per minute (in-process; also limit at the proxy).
    query_rate_limit_per_minute: Annotated[int, Field(ge=1, le=10_000)] = 10
    injection_policy: InjectionPolicy = InjectionPolicy.EXCLUDE

    # --- Worker -------------------------------------------------------------
    worker_poll_interval_seconds: Annotated[float, Field(gt=0, le=3_600)] = 5
    worker_batch_size: Annotated[int, Field(ge=1, le=1_000)] = 10
    # Documents whose indexing failed for a temporary reason (embedding or
    # vector store unavailable) are retried automatically, this often and
    # after this delay.
    indexing_max_attempts: Annotated[int, Field(ge=1, le=100)] = 5
    indexing_retry_delay_seconds: Annotated[int, Field(ge=1, le=86_400)] = 120

    @field_validator("jwt_secret_key")
    @classmethod
    def _check_jwt_secret(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None:
            check_jwt_secret(value.get_secret_value())
        return value

    @field_validator("database_url")
    @classmethod
    def _check_database_url(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None:
            parse_database_url(value.get_secret_value())
        return value

    @model_validator(mode="after")
    def _reject_debug_in_production(self) -> Self:
        if self.environment is Environment.PRODUCTION and self.debug:
            raise ValueError("debug must be disabled when environment is 'production'")
        return self

    @model_validator(mode="after")
    def _require_https_origins_in_production(self) -> Self:
        if self.environment is Environment.PRODUCTION:
            insecure = [o for o in self.cors_allowed_origins if not o.startswith("https://")]
            if insecure:
                raise ValueError(
                    "cors_allowed_origins must use https:// when environment is 'production'"
                )
        return self

    @model_validator(mode="after")
    def _require_database_in_production(self) -> Self:
        if self.environment is Environment.PRODUCTION and self.database_url is None:
            raise ValueError("database_url is required when environment is 'production'")
        return self

    @model_validator(mode="after")
    def _require_jwt_secret_in_production(self) -> Self:
        if self.environment is Environment.PRODUCTION and self.jwt_secret_key is None:
            raise ValueError("jwt_secret_key is required when environment is 'production'")
        return self

    @model_validator(mode="after")
    def _require_strong_password_hashing_in_production(self) -> Self:
        if self.environment is Environment.PRODUCTION and (
            self.password_hash_memory_kib < ARGON2_MIN_PRODUCTION_MEMORY_KIB
            or self.password_hash_time_cost < ARGON2_MIN_PRODUCTION_TIME_COST
        ):
            raise ValueError(
                "password hashing in production needs at least "
                f"{ARGON2_MIN_PRODUCTION_MEMORY_KIB} KiB memory and "
                f"{ARGON2_MIN_PRODUCTION_TIME_COST} iterations"
            )
        return self

    @model_validator(mode="after")
    def _check_refresh_lifetimes(self) -> Self:
        if self.refresh_token_ttl_days > self.refresh_session_max_days:
            raise ValueError("refresh_token_ttl_days cannot exceed refresh_session_max_days")
        return self

    @model_validator(mode="after")
    def _check_ingestion_timing(self) -> Self:
        if self.extraction_timeout_seconds >= self.ingestion_lease_seconds:
            raise ValueError("extraction_timeout_seconds must be shorter than ingestion_lease_seconds")
        return self

    @model_validator(mode="after")
    def _require_rag_services_in_production(self) -> Self:
        # In production "ready" must always mean "indexed and searchable".
        if self.environment is Environment.PRODUCTION and (
            self.ollama_base_url is None or self.chroma_url is None
        ):
            raise ValueError("ollama_base_url and chroma_url are required when environment is 'production'")
        return self

    @model_validator(mode="after")
    def _check_rag_limits(self) -> Self:
        if self.chunk_size_chars > self.embedding_max_input_chars:
            raise ValueError("chunk_size_chars cannot exceed embedding_max_input_chars")
        if self.retrieval_top_k > self.retrieval_max_top_k:
            raise ValueError("retrieval_top_k cannot exceed retrieval_max_top_k")
        if self.llm_max_context_chars < self.chunk_size_chars:
            raise ValueError("llm_max_context_chars must hold at least one chunk")
        return self

    @property
    def rag_enabled(self) -> bool:
        """Indexing, retrieval and generation are configured."""
        return self.ollama_base_url is not None and self.chroma_url is not None

    @model_validator(mode="after")
    def _check_chunking(self) -> Self:
        # Each chunk must advance by at least half its size.
        if self.chunk_overlap_chars > self.chunk_size_chars // 2:
            raise ValueError("chunk_overlap_chars cannot exceed half of chunk_size_chars")
        return self

    @property
    def self_registration_enabled(self) -> bool:
        """Explicit setting if given, else on in development and off in production."""
        if self.allow_self_registration is not None:
            return self.allow_self_registration
        return self.environment is Environment.DEVELOPMENT

    @property
    def api_prefix(self) -> str:
        """URL prefix for versioned API routes, for example ``/api/v1``."""
        return f"/api/{self.api_version}"

    @property
    def docs_enabled(self) -> bool:
        """Interactive API docs (/docs, /redoc, /openapi.json) are development-only."""
        return self.environment is Environment.DEVELOPMENT


@lru_cache
def get_settings() -> Settings:
    """Return the application settings, loaded once and then reused.

    Use this as a FastAPI dependency (``Depends(get_settings)``) so tests can
    replace it through ``app.dependency_overrides``.
    """
    return Settings()
