"""Unit tests for access tokens and refresh-token primitives.

Includes the classic JWT attacks: forged signature, ``alg: none``, other
algorithms, wrong issuer/audience/type, missing claims and expiry.
"""

import base64
import json
import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from app.security.tokens import (
    ACCESS_TOKEN_TYPE,
    MAX_TOKEN_LENGTH,
    AccessTokenService,
    AuthenticationNotConfiguredError,
    ExpiredTokenError,
    TokenError,
    generate_refresh_token,
    hash_refresh_token,
    refresh_token_matches,
)
from tests.support import TEST_JWT_SECRET, SettingsFactory

ISSUER, AUDIENCE = "aegisrag", "aegisrag-api"
USER_ID = uuid.UUID("12345678-1234-5678-1234-567812345678")


@pytest.fixture
def service() -> AccessTokenService:
    return AccessTokenService(
        secret_key=TEST_JWT_SECRET, issuer=ISSUER, audience=AUDIENCE, ttl=timedelta(minutes=15)
    )


def claims(**overrides: object) -> dict[str, object]:
    now = datetime.now(UTC).replace(microsecond=0)
    values: dict[str, object] = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": str(USER_ID),
        "jti": uuid.uuid4().hex,
        "iat": now,
        "nbf": now,
        "exp": now + timedelta(minutes=5),
        "typ": ACCESS_TOKEN_TYPE,
    }
    values.update(overrides)
    return {key: value for key, value in values.items() if value is not None}


def sign(payload: dict[str, object], key: str = TEST_JWT_SECRET, algorithm: str = "HS256") -> str:
    return jwt.encode(payload, key, algorithm=algorithm)


def b64(data: dict[str, object]) -> str:
    raw = json.dumps(data, default=str).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


# --- Issuing and verifying -------------------------------------------------------


def test_issue_and_verify_round_trip(service: AccessTokenService) -> None:
    issued = service.issue(USER_ID)

    result = service.verify(issued.token)

    assert result.user_id == USER_ID
    assert issued.expires_in_seconds == 900
    assert result.expires_at == issued.expires_at
    assert result.expires_at - result.issued_at == timedelta(minutes=15)


def test_token_contains_only_identity_claims(service: AccessTokenService) -> None:
    payload = jwt.decode(service.issue(USER_ID).token, options={"verify_signature": False})

    assert set(payload) == {"iss", "aud", "sub", "jti", "iat", "nbf", "exp", "typ"}
    assert payload["sub"] == str(USER_ID)
    assert payload["typ"] == "access"


def test_timestamps_have_millisecond_precision(service: AccessTokenService) -> None:
    moment = datetime(2026, 12, 19, 10, 30, 15, 123_456, tzinfo=UTC)

    issued = service.issue(USER_ID, now=moment)
    payload = jwt.decode(issued.token, options={"verify_signature": False})

    assert payload["iat"] == payload["nbf"] == round(moment.timestamp(), 3)
    assert issued.expires_at == datetime(2026, 12, 19, 10, 45, 15, 123_000, tzinfo=UTC)


def test_every_token_has_a_unique_id(service: AccessTokenService) -> None:
    first, second = service.issue(USER_ID).token, service.issue(USER_ID).token

    assert service.verify(first).token_id != service.verify(second).token_id


def test_from_settings(make_settings: SettingsFactory) -> None:
    settings = make_settings(jwt_secret_key=TEST_JWT_SECRET, access_token_ttl_minutes=5)

    issued = AccessTokenService.from_settings(settings).issue(USER_ID)

    assert issued.expires_in_seconds == 300


def test_from_settings_without_secret_fails_closed(make_settings: SettingsFactory) -> None:
    with pytest.raises(AuthenticationNotConfiguredError):
        AccessTokenService.from_settings(make_settings())


# --- Expiry and timing -------------------------------------------------------------


def test_expired_token(service: AccessTokenService) -> None:
    past = datetime.now(UTC) - timedelta(hours=1)
    token = service.issue(USER_ID, now=past).token

    with pytest.raises(ExpiredTokenError) as error:
        service.verify(token)

    assert error.value.code == "token_expired"


def test_small_clock_difference_is_tolerated(service: AccessTokenService) -> None:
    now = datetime.now(UTC)
    token = sign(claims(iat=now + timedelta(seconds=5), nbf=now + timedelta(seconds=5)))

    assert service.verify(token).user_id == USER_ID


def test_token_from_the_future_is_rejected(service: AccessTokenService) -> None:
    future = datetime.now(UTC) + timedelta(minutes=10)
    token = sign(claims(iat=future, nbf=future, exp=future + timedelta(minutes=5)))

    with pytest.raises(TokenError):
        service.verify(token)


# --- Attacks -----------------------------------------------------------------------


def test_wrong_key_is_rejected(service: AccessTokenService) -> None:
    forged = sign(claims(), key="another-key-of-sufficient-length-1234567890")

    with pytest.raises(TokenError) as error:
        service.verify(forged)

    assert not isinstance(error.value, ExpiredTokenError)
    assert error.value.code == "invalid_token"


def test_modified_payload_is_rejected(service: AccessTokenService) -> None:
    header, _, signature = service.issue(USER_ID).token.split(".")
    other_user = b64(claims(sub=str(uuid.uuid4()), iat=None, nbf=None, exp=None) | {
        "iat": 1, "nbf": 1, "exp": 4_000_000_000,
    })

    with pytest.raises(TokenError):
        service.verify(f"{header}.{other_user}.{signature}")


def test_alg_none_is_rejected(service: AccessTokenService) -> None:
    unsigned = f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64(claims())}."

    with pytest.raises(TokenError):
        service.verify(unsigned)


@pytest.mark.parametrize("algorithm", ["HS384", "HS512"])
def test_other_algorithms_are_rejected(service: AccessTokenService, algorithm: str) -> None:
    with pytest.raises(TokenError):
        # Signed with a key long enough for the algorithm; it must still fail.
        service.verify(sign(claims(), key=TEST_JWT_SECRET * 2, algorithm=algorithm))


@pytest.mark.parametrize(
    "overrides",
    [
        {"iss": "someone-else"},
        {"aud": "another-api"},
        {"aud": [AUDIENCE, "another-api"]},
        {"typ": "refresh"},
        {"sub": "not-a-uuid"},
        {"sub": 12345},
        {"jti": ""},
    ],
    ids=["issuer", "audience", "audience-list", "type", "subject", "subject-int", "jti"],
)
def test_wrong_claims_are_rejected(service: AccessTokenService, overrides: dict[str, object]) -> None:
    with pytest.raises(TokenError):
        service.verify(sign(claims(**overrides)))


@pytest.mark.parametrize("missing", ["iss", "aud", "sub", "jti", "iat", "nbf", "exp", "typ"])
def test_missing_claims_are_rejected(service: AccessTokenService, missing: str) -> None:
    payload = claims()
    del payload[missing]

    with pytest.raises(TokenError):
        service.verify(sign(payload))


@pytest.mark.parametrize(
    "token", ["", "garbage", "a.b.c", "x" * (MAX_TOKEN_LENGTH + 1), "Bearer abc.def.ghi"]
)
def test_malformed_tokens_are_rejected(service: AccessTokenService, token: str) -> None:
    with pytest.raises(TokenError):
        service.verify(token)


def test_error_messages_do_not_echo_the_token(service: AccessTokenService) -> None:
    token = sign(claims(), key="another-key-of-sufficient-length-1234567890")

    with pytest.raises(TokenError) as error:
        service.verify(token)

    assert token not in str(error.value)
    assert error.value.__cause__ is None  # PyJWT's detailed error is not chained


# --- Refresh-token primitives --------------------------------------------------------


def test_refresh_tokens_are_random_and_long() -> None:
    tokens = {generate_refresh_token() for _ in range(100)}

    assert len(tokens) == 100
    assert all(len(token) >= 43 for token in tokens)  # 32 bytes, base64url


def test_refresh_token_hash() -> None:
    token = generate_refresh_token()
    stored = hash_refresh_token(token)

    assert len(stored) == 64 and token not in stored
    assert refresh_token_matches(token, stored)
    assert not refresh_token_matches(token + "x", stored)
    assert not refresh_token_matches(generate_refresh_token(), stored)
