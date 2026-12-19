"""Unit tests for the database settings and the test-database guard."""

import pytest
from pydantic import ValidationError

from app.core.config import parse_database_url
from tests.support import (
    PLACEHOLDER_DATABASE_URL,
    SettingsFactory,
    require_safe_test_database_url,
)

PASSWORD = "s3cret-Pa55word"
VALID_URL = f"postgresql+psycopg://aegisrag:{PASSWORD}@localhost:5432/aegisrag"


# --- Defaults and valid values -------------------------------------------------


def test_database_is_optional_in_development(make_settings: SettingsFactory) -> None:
    settings = make_settings()

    assert settings.database_url is None


def test_database_pool_defaults(make_settings: SettingsFactory) -> None:
    settings = make_settings()

    assert settings.database_pool_size == 5
    assert settings.database_max_overflow == 10
    assert settings.database_pool_timeout_seconds == 10
    assert settings.database_connect_timeout_seconds == 5
    assert settings.database_statement_timeout_ms == 30_000


def test_database_url_is_read_from_environment(
    make_settings: SettingsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AEGIS_DATABASE_URL", VALID_URL)
    monkeypatch.setenv("AEGIS_DATABASE_POOL_SIZE", "20")

    settings = make_settings()

    assert settings.database_url is not None
    assert settings.database_url.get_secret_value() == VALID_URL
    assert settings.database_pool_size == 20


def test_percent_encoded_password_is_decoded() -> None:
    url = parse_database_url("postgresql+psycopg://user:p%40ss%2Fword@localhost/db")

    assert url.password == "p@ss/word"


# --- The URL is a secret -------------------------------------------------------


def test_database_url_is_masked_when_printed(make_settings: SettingsFactory) -> None:
    settings = make_settings(database_url=VALID_URL)

    for rendered in (repr(settings), str(settings), settings.model_dump_json()):
        assert PASSWORD not in rendered
        assert "localhost" not in rendered


# --- Invalid values ------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        f"postgresql://aegisrag:{PASSWORD}@localhost/aegisrag",
        f"postgresql+asyncpg://aegisrag:{PASSWORD}@localhost/aegisrag",
        f"postgresql+psycopg2://aegisrag:{PASSWORD}@localhost/aegisrag",
        "sqlite:///aegisrag.db",
    ],
)
def test_other_drivers_are_rejected(make_settings: SettingsFactory, url: str) -> None:
    with pytest.raises(ValidationError, match="postgresql\\+psycopg") as error:
        make_settings(database_url=url)

    assert PASSWORD not in str(error.value)


@pytest.mark.parametrize("url", [f"not a url {PASSWORD}", f"://{PASSWORD}@", ""])
def test_malformed_url_is_rejected_without_echoing_it(
    make_settings: SettingsFactory, url: str
) -> None:
    with pytest.raises(ValidationError, match="database_url") as error:
        make_settings(database_url=url)

    assert PASSWORD not in str(error.value)


def test_url_without_database_name_is_rejected(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValidationError, match="database name") as error:
        make_settings(database_url=f"postgresql+psycopg://aegisrag:{PASSWORD}@localhost:5432")

    assert PASSWORD not in str(error.value)


def test_validation_errors_never_include_input_values(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValidationError) as error:
        make_settings(environment=f"staging-{PASSWORD}")

    assert PASSWORD not in str(error.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("database_pool_size", 0),
        ("database_pool_size", 101),
        ("database_max_overflow", -1),
        ("database_pool_timeout_seconds", 0),
        ("database_connect_timeout_seconds", 0),
        ("database_statement_timeout_ms", -1),
    ],
)
def test_out_of_range_pool_settings_are_rejected(
    make_settings: SettingsFactory, field: str, value: int
) -> None:
    with pytest.raises(ValidationError, match=field):
        make_settings(**{field: value})


def test_production_requires_a_database(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValidationError, match="database_url is required"):
        make_settings(environment="production")


def test_production_accepts_a_database(make_settings: SettingsFactory) -> None:
    settings = make_settings(environment="production", database_url=PLACEHOLDER_DATABASE_URL)

    assert settings.database_url is not None


# --- Test database guard -------------------------------------------------------


def test_guard_accepts_database_ending_in_test() -> None:
    url = f"postgresql+psycopg://aegisrag:{PASSWORD}@localhost:5432/aegisrag_test"

    assert require_safe_test_database_url(url) == url


@pytest.mark.parametrize("database", ["aegisrag", "production", "test_aegisrag", "aegisrag_tests"])
def test_guard_rejects_non_test_databases(database: str) -> None:
    url = f"postgresql+psycopg://aegisrag:{PASSWORD}@localhost:5432/{database}"

    with pytest.raises(ValueError, match="refusing") as error:
        require_safe_test_database_url(url)

    assert PASSWORD not in str(error.value)


def test_guard_rejects_the_application_database(monkeypatch: pytest.MonkeyPatch) -> None:
    url = f"postgresql+psycopg://aegisrag:{PASSWORD}@localhost:5432/shared_test"
    monkeypatch.setenv("AEGIS_DATABASE_URL", url)

    with pytest.raises(ValueError, match="must not point at the application database"):
        require_safe_test_database_url(url)


def test_guard_rejects_other_drivers() -> None:
    with pytest.raises(ValueError, match="postgresql\\+psycopg"):
        require_safe_test_database_url("sqlite:///aegisrag_test")
