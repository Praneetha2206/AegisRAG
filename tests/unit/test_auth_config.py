"""Unit tests for the authentication settings."""

import secrets

import pytest
from pydantic import ValidationError

from tests.support import PRODUCTION_REQUIRED, TEST_JWT_SECRET, SettingsFactory


def test_auth_defaults(make_settings: SettingsFactory) -> None:
    settings = make_settings()

    assert settings.jwt_secret_key is None
    assert settings.jwt_issuer == "aegisrag"
    assert settings.jwt_audience == "aegisrag-api"
    assert settings.access_token_ttl_minutes == 15
    assert settings.refresh_token_ttl_days == 7
    assert settings.refresh_session_max_days == 30
    assert (settings.password_hash_time_cost, settings.password_hash_memory_kib) == (3, 65_536)
    assert settings.password_hash_parallelism == 4
    assert settings.password_hash_max_concurrency == 4
    assert (settings.login_max_failed_attempts, settings.login_lockout_minutes) == (5, 15)


def test_generated_secret_is_accepted(make_settings: SettingsFactory) -> None:
    secret = secrets.token_urlsafe(48)

    settings = make_settings(jwt_secret_key=secret)

    assert settings.jwt_secret_key is not None
    assert settings.jwt_secret_key.get_secret_value() == secret


def test_secret_is_masked(make_settings: SettingsFactory) -> None:
    settings = make_settings(jwt_secret_key=TEST_JWT_SECRET)

    for rendered in (repr(settings), str(settings), settings.model_dump_json()):
        assert TEST_JWT_SECRET not in rendered


@pytest.mark.parametrize(
    ("secret", "reason"),
    [
        ("short-but-random-Xy9", "at least 32 bytes"),
        ("change-me-change-me-change-me-change-me", "placeholder"),
        ("my-EXAMPLE-secret-value-0123456789abcdef", "placeholder"),
        ("ab" * 20, "not random enough"),
    ],
)
def test_weak_secrets_are_rejected_without_echoing_them(
    make_settings: SettingsFactory, secret: str, reason: str
) -> None:
    with pytest.raises(ValidationError, match=reason) as error:
        make_settings(jwt_secret_key=secret)

    assert secret not in str(error.value)


def test_production_requires_a_jwt_secret(make_settings: SettingsFactory) -> None:
    required = dict(PRODUCTION_REQUIRED)
    del required["jwt_secret_key"]

    with pytest.raises(ValidationError, match="jwt_secret_key is required"):
        make_settings(environment="production", **required)


@pytest.mark.parametrize(
    "weak", [{"password_hash_memory_kib": 8}, {"password_hash_time_cost": 1}]
)
def test_production_requires_strong_password_hashing(
    make_settings: SettingsFactory, weak: dict[str, int]
) -> None:
    with pytest.raises(ValidationError, match="password hashing in production"):
        make_settings(environment="production", **PRODUCTION_REQUIRED, **weak)


def test_cheap_hashing_is_allowed_in_development(make_settings: SettingsFactory) -> None:
    settings = make_settings(password_hash_memory_kib=8, password_hash_time_cost=1)

    assert settings.password_hash_memory_kib == 8


def test_production_accepts_the_owasp_minimum(make_settings: SettingsFactory) -> None:
    settings = make_settings(
        environment="production",
        **PRODUCTION_REQUIRED,
        password_hash_memory_kib=19_456,
        password_hash_time_cost=2,
    )

    assert settings.password_hash_memory_kib == 19_456


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("access_token_ttl_minutes", 0),
        ("access_token_ttl_minutes", 61),
        ("refresh_token_ttl_days", 0),
        ("password_hash_max_concurrency", 0),
        ("login_max_failed_attempts", 0),
        ("jwt_issuer", "has spaces"),
        ("jwt_audience", ""),
    ],
)
def test_out_of_range_auth_settings_are_rejected(
    make_settings: SettingsFactory, field: str, value: object
) -> None:
    with pytest.raises(ValidationError, match=field):
        make_settings(**{field: value})


def test_refresh_token_cannot_outlive_the_session(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValidationError, match="cannot exceed"):
        make_settings(refresh_token_ttl_days=30, refresh_session_max_days=7)


@pytest.mark.parametrize(
    ("environment", "explicit", "expected"),
    [
        ("development", None, True),
        ("production", None, False),
        ("production", True, True),
        ("development", False, False),
    ],
)
def test_self_registration_default_depends_on_environment(
    make_settings: SettingsFactory, environment: str, explicit: bool | None, expected: bool
) -> None:
    settings = make_settings(
        environment=environment, allow_self_registration=explicit, **PRODUCTION_REQUIRED
    )

    assert settings.self_registration_enabled is expected


def test_jwt_secret_is_read_from_environment(
    make_settings: SettingsFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AEGIS_JWT_SECRET_KEY", TEST_JWT_SECRET)

    settings = make_settings()

    assert settings.jwt_secret_key is not None
    assert settings.jwt_secret_key.get_secret_value() == TEST_JWT_SECRET
