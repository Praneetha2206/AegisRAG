"""Unit tests for app.core.config.

Tests must never depend on the developer's own .env file or shell
environment. The autouse ``isolated_settings`` fixture in tests/conftest.py
guarantees this for every test by:

* removing AEGIS_* variables from the environment,
* pointing the class-level ``env_file`` at nothing, so ``Settings()`` and
  ``get_settings()`` ignore the real project .env file,
* clearing the ``get_settings()`` cache before and after the test.

``monkeypatch`` restores both the environment and ``model_config`` when each
test ends, so production behaviour is untouched outside the tests.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import PROJECT_ROOT, Environment, Settings, get_settings
from tests.support import (
    PLACEHOLDER_DATABASE_URL,
    PRODUCTION_REQUIRED,
    TEST_JWT_SECRET,
    isolate_settings_from_local_env,
)

# Captured at import time, before any fixture runs: the .env path that
# production code uses.
PRODUCTION_ENV_FILE = Settings.model_config.get("env_file")


def make_settings(**overrides: object) -> Settings:
    """Build Settings from defaults and environment only, ignoring any .env file."""
    return Settings(_env_file=None, **overrides)


# --- Defaults ---------------------------------------------------------------


def test_defaults() -> None:
    settings = make_settings()

    assert settings.app_name == "AegisRAG"
    assert settings.environment is Environment.DEVELOPMENT
    assert settings.api_version == "v1"
    assert settings.debug is False
    assert settings.api_prefix == "/api/v1"
    assert settings.cors_allowed_origins == []
    assert settings.docs_enabled is True


# --- Environment variable overrides ------------------------------------------


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEGIS_APP_NAME", "AegisRAG Test")
    monkeypatch.setenv("AEGIS_ENVIRONMENT", "production")
    monkeypatch.setenv("AEGIS_DATABASE_URL", PLACEHOLDER_DATABASE_URL)
    monkeypatch.setenv("AEGIS_JWT_SECRET_KEY", TEST_JWT_SECRET)
    monkeypatch.setenv("AEGIS_OLLAMA_BASE_URL", "http://ollama.invalid:11434")
    monkeypatch.setenv("AEGIS_CHROMA_URL", "http://chroma.invalid:8000")
    monkeypatch.setenv("AEGIS_API_VERSION", "v2")
    monkeypatch.setenv("AEGIS_DEBUG", "false")

    settings = make_settings()

    assert settings.app_name == "AegisRAG Test"
    assert settings.environment is Environment.PRODUCTION
    assert settings.api_version == "v2"
    assert settings.debug is False
    assert settings.api_prefix == "/api/v2"


def test_variable_names_are_case_insensitive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("aegis_debug", "true")

    assert make_settings().debug is True


def test_unprefixed_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("ENVIRONMENT", "production")

    settings = make_settings()

    assert settings.debug is False
    assert settings.environment is Environment.DEVELOPMENT


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [("true", True), ("1", True), ("yes", True), ("false", False), ("0", False), ("no", False)],
)
def test_debug_accepts_common_boolean_strings(
    monkeypatch: pytest.MonkeyPatch, raw_value: str, expected: bool
) -> None:
    monkeypatch.setenv("AEGIS_DEBUG", raw_value)

    assert make_settings().debug is expected


def test_app_name_is_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEGIS_APP_NAME", "  AegisRAG  ")

    assert make_settings().app_name == "AegisRAG"


# --- .env file loading ------------------------------------------------------


def test_values_are_loaded_from_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("AEGIS_APP_NAME=FromFile\nAEGIS_DEBUG=true\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.app_name == "FromFile"
    assert settings.debug is True


def test_environment_variables_take_precedence_over_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("AEGIS_APP_NAME=FromFile\n", encoding="utf-8")
    monkeypatch.setenv("AEGIS_APP_NAME", "FromEnvironment")

    assert Settings(_env_file=env_file).app_name == "FromEnvironment"


def test_unrelated_keys_in_env_file_are_ignored(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("POSTGRES_PASSWORD=not-used-here\nAEGIS_APP_NAME=X\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.app_name == "X"
    assert "not-used-here" not in repr(settings)


def test_missing_env_file_falls_back_to_defaults(tmp_path: Path) -> None:
    settings = Settings(_env_file=tmp_path / "does-not-exist.env")

    assert settings.app_name == "AegisRAG"


def test_env_example_template_is_valid() -> None:
    """The committed template must always produce valid settings."""
    settings = Settings(_env_file=PROJECT_ROOT / ".env.example")

    assert settings.environment is Environment.DEVELOPMENT
    assert settings.api_version == "v1"


# --- Invalid configuration --------------------------------------------------


@pytest.mark.parametrize("value", ["staging", "prod", ""])
def test_unknown_environment_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("AEGIS_ENVIRONMENT", value)

    with pytest.raises(ValidationError, match="environment"):
        make_settings()


@pytest.mark.parametrize("value", ["maybe", "2", "enabled"])
def test_non_boolean_debug_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("AEGIS_DEBUG", value)

    with pytest.raises(ValidationError, match="debug"):
        make_settings()


@pytest.mark.parametrize("value", ["1", "V1", "v0", "v1.0", "version1", "v", "/v1"])
def test_malformed_api_version_is_rejected(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("AEGIS_API_VERSION", value)

    with pytest.raises(ValidationError, match="api_version"):
        make_settings()


@pytest.mark.parametrize("value", ["", "   ", "x" * 101])
def test_invalid_app_name_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("AEGIS_APP_NAME", value)

    with pytest.raises(ValidationError, match="app_name"):
        make_settings()


def test_debug_is_rejected_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEGIS_ENVIRONMENT", "production")
    monkeypatch.setenv("AEGIS_DEBUG", "true")

    with pytest.raises(ValidationError, match="debug must be disabled"):
        make_settings()


# --- Immutability and caching -----------------------------------------------


def test_settings_are_immutable() -> None:
    settings = make_settings()

    with pytest.raises(ValidationError):
        settings.debug = True  # type: ignore[misc]


def test_get_settings_returns_cached_instance() -> None:
    assert get_settings() is get_settings()


def test_get_settings_cache_can_be_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    first = get_settings()
    get_settings.cache_clear()
    monkeypatch.setenv("AEGIS_APP_NAME", "Reloaded")

    second = get_settings()

    assert second is not first
    assert second.app_name == "Reloaded"


# --- Production .env loading and test isolation -------------------------------


def test_production_settings_load_the_project_env_file() -> None:
    """Outside the tests, Settings reads <project root>/.env."""
    assert PRODUCTION_ENV_FILE == PROJECT_ROOT / ".env"


def test_get_settings_reads_the_configured_env_file(tmp_path: Path) -> None:
    """get_settings() uses the class-level env_file, as it does in production."""
    local_env = tmp_path / ".env"
    local_env.write_text("AEGIS_APP_NAME=FromConfiguredFile\n", encoding="utf-8")

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(Settings.model_config, "env_file", local_env)
        get_settings.cache_clear()

        assert get_settings().app_name == "FromConfiguredFile"

    get_settings.cache_clear()


def test_invalid_local_env_file_cannot_interfere(tmp_path: Path) -> None:
    """A broken developer .env breaks get_settings() unless the tests isolate it."""
    invalid_env = tmp_path / ".env"
    invalid_env.write_text(
        "AEGIS_ENVIRONMENT=staging\nAEGIS_DEBUG=maybe\nAEGIS_API_VERSION=1.0\n",
        encoding="utf-8",
    )
    config_before = Settings.model_config.get("env_file")

    with pytest.MonkeyPatch.context() as patch:
        # Without isolation: get_settings() reads the broken file and fails.
        patch.setitem(Settings.model_config, "env_file", invalid_env)
        get_settings.cache_clear()
        with pytest.raises(ValidationError):
            get_settings()

        # With the same isolation the autouse fixture applies to every test,
        # the broken file is ignored and the defaults are used.
        isolate_settings_from_local_env(patch)
        get_settings.cache_clear()
        settings = get_settings()

        assert settings.environment is Environment.DEVELOPMENT
        assert settings.debug is False
        assert settings.api_version == "v1"

    # Leaving the context restores the previous configuration.
    assert Settings.model_config.get("env_file") == config_before
    get_settings.cache_clear()


# --- CORS origins and API docs ------------------------------------------------


def test_cors_origins_are_parsed_from_json_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "AEGIS_CORS_ALLOWED_ORIGINS", '["http://localhost:3000", "https://app.example.com"]'
    )

    assert make_settings().cors_allowed_origins == [
        "http://localhost:3000",
        "https://app.example.com",
    ]


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "https://*.example.com",
        "http://localhost:3000/",
        "https://example.com/path",
        "example.com",
        "ftp://example.com",
        "null",
    ],
)
def test_invalid_cors_origins_are_rejected(origin: str) -> None:
    with pytest.raises(ValidationError, match="cors_allowed_origins"):
        make_settings(cors_allowed_origins=[origin])


def test_production_requires_https_cors_origins() -> None:
    with pytest.raises(ValidationError, match="must use https://"):
        make_settings(environment="production", cors_allowed_origins=["http://example.com"])


def test_production_accepts_https_cors_origins() -> None:
    settings = make_settings(
        environment="production",
        cors_allowed_origins=["https://app.example.com"],
        **PRODUCTION_REQUIRED,
    )

    assert settings.cors_allowed_origins == ["https://app.example.com"]


def test_docs_are_disabled_in_production() -> None:
    settings = make_settings(environment="production", **PRODUCTION_REQUIRED)

    assert settings.docs_enabled is False


# --- RAG services -----------------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["ollama_base_url", "chroma_url"])
def test_production_requires_the_rag_services(missing: str) -> None:
    required = dict(PRODUCTION_REQUIRED)
    del required[missing]
    with pytest.raises(ValidationError, match="ollama_base_url and chroma_url"):
        make_settings(environment="production", **required)


def test_rag_is_disabled_without_its_services() -> None:
    assert make_settings().rag_enabled is False
    assert make_settings(ollama_base_url="http://127.0.0.1:11434").rag_enabled is False
    enabled = make_settings(ollama_base_url="http://127.0.0.1:11434", chroma_url="http://chroma:8000")
    assert enabled.rag_enabled is True


@pytest.mark.parametrize(
    "url",
    [
        "http://user:secret@ollama:11434",  # credentials never in URLs
        "http://ollama:11434/api",  # no path
        "ftp://ollama:11434",
        "http://ollama:11434?x=1",
        "ollama:11434",
        "http://ollama:11434/",
    ],
)
def test_service_urls_are_plain_origins(url: str) -> None:
    with pytest.raises(ValidationError):
        make_settings(ollama_base_url=url)
    with pytest.raises(ValidationError):
        make_settings(chroma_url=url)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"chunk_size_chars": 7_000, "chunk_overlap_chars": 100}, "embedding_max_input_chars"),
        ({"retrieval_top_k": 21}, "retrieval_max_top_k"),
        ({"llm_max_context_chars": 900}, "at least one chunk"),
    ],
)
def test_rag_limits_are_consistent(overrides: dict[str, int], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        make_settings(**overrides)


@pytest.mark.parametrize("name", ["", "-model", "model name", "a" * 101, "model;rm"])
def test_model_names_are_validated(name: str) -> None:
    with pytest.raises(ValidationError):
        make_settings(embedding_model=name)
    with pytest.raises(ValidationError):
        make_settings(llm_model=name)


# --- Ingestion timing ----------------------------------------------------------------------


def test_ingestion_timing_defaults() -> None:
    settings = make_settings()
    assert settings.extraction_timeout_seconds == 120
    assert settings.upload_transaction_timeout_seconds == 300
    assert settings.extraction_timeout_seconds < settings.ingestion_lease_seconds


@pytest.mark.parametrize(("timeout", "lease"), [(600, 600), (601, 600), (60, 30)])
def test_extraction_timeout_must_be_shorter_than_the_lease(timeout: int, lease: int) -> None:
    with pytest.raises(ValidationError, match="extraction_timeout_seconds"):
        make_settings(extraction_timeout_seconds=timeout, ingestion_lease_seconds=lease)


@pytest.mark.parametrize(
    "overrides",
    [
        {"extraction_timeout_seconds": 0},
        {"upload_transaction_timeout_seconds": 4},
        {"upload_transaction_timeout_seconds": 1801},
    ],
)
def test_ingestion_timing_ranges(overrides: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        make_settings(**overrides)
