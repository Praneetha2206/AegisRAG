"""Access tokens (JWT) and refresh-token primitives.

Access tokens are short-lived JWTs signed with HS256. They prove who the
caller is and nothing more: no roles or permissions are stored in them.
Every request loads those from PostgreSQL, so changes apply immediately.

Claims: ``iss``, ``aud``, ``sub`` (user UUID), ``jti`` (unique token ID),
``iat``, ``nbf``, ``exp`` and ``typ`` (always ``"access"``). Decoding accepts
only HS256 (so ``alg: none`` and algorithm confusion are impossible) and
requires every claim.

Refresh tokens are opaque random strings, not JWTs. Only their SHA-256 hash
is stored; a fast hash is enough because they carry 256 bits of randomness.

Token values and the signing key are never logged.
"""

import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Self

import jwt

from app.core.config import Settings

ALGORITHM = "HS256"
ACCESS_TOKEN_TYPE = "access"
REQUIRED_CLAIMS = ("iss", "aud", "sub", "jti", "iat", "nbf", "exp", "typ")
# Tolerated clock difference between servers when checking exp/nbf/iat.
CLOCK_LEEWAY = timedelta(seconds=10)
# Far above any token we issue; rejects oversized input before parsing.
MAX_TOKEN_LENGTH = 2048
REFRESH_TOKEN_BYTES = 32


class TokenError(Exception):
    """The token is missing, malformed, forged or not acceptable."""

    code = "invalid_token"


class ExpiredTokenError(TokenError):
    """The token was valid but has expired: the client should refresh."""

    code = "token_expired"


class AuthenticationNotConfiguredError(RuntimeError):
    """No JWT signing key is configured, so tokens cannot be issued or checked."""


@dataclass(frozen=True, slots=True)
class AccessTokenClaims:
    user_id: uuid.UUID
    token_id: str
    issued_at: datetime
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class IssuedAccessToken:
    token: str
    expires_at: datetime
    expires_in_seconds: int


class AccessTokenService:
    """Issues and verifies access tokens."""

    def __init__(
        self,
        *,
        secret_key: str,
        issuer: str,
        audience: str,
        ttl: timedelta,
    ) -> None:
        self._key = secret_key
        self._issuer = issuer
        self._audience = audience
        self._ttl = ttl

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        if settings.jwt_secret_key is None:
            raise AuthenticationNotConfiguredError("jwt_secret_key is not configured")
        return cls(
            secret_key=settings.jwt_secret_key.get_secret_value(),
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            ttl=timedelta(minutes=settings.access_token_ttl_minutes),
        )

    def issue(self, user_id: uuid.UUID, *, now: datetime | None = None) -> IssuedAccessToken:
        issued_at = truncate_to_milliseconds(now or datetime.now(UTC))
        expires_at = issued_at + self._ttl
        payload = {
            "iss": self._issuer,
            "aud": self._audience,
            "sub": str(user_id),
            "jti": uuid.uuid4().hex,
            # Millisecond timestamps (RFC 7519 allows non-integer NumericDate
            # values), so "tokens issued before X" checks are precise.
            "iat": _numeric_date(issued_at),
            "nbf": _numeric_date(issued_at),
            "exp": _numeric_date(expires_at),
            "typ": ACCESS_TOKEN_TYPE,
        }
        token = jwt.encode(payload, self._key, algorithm=ALGORITHM)
        return IssuedAccessToken(
            token=token,
            expires_at=expires_at,
            expires_in_seconds=int(self._ttl.total_seconds()),
        )

    def verify(self, token: str) -> AccessTokenClaims:
        """Return the claims of a valid access token, or raise TokenError."""
        if not token or len(token) > MAX_TOKEN_LENGTH:
            raise TokenError("token missing or too long")
        try:
            payload = jwt.decode(
                token,
                self._key,
                algorithms=[ALGORITHM],
                audience=self._audience,
                issuer=self._issuer,
                leeway=CLOCK_LEEWAY,
                options={"require": list(REQUIRED_CLAIMS), "strict_aud": True},
            )
        except jwt.ExpiredSignatureError:
            raise ExpiredTokenError("token expired") from None
        except jwt.PyJWTError:
            # Signature, algorithm, issuer, audience, timing or format problem.
            # The specific reason is not exposed to callers.
            raise TokenError("token rejected") from None

        if payload.get("typ") != ACCESS_TOKEN_TYPE:
            raise TokenError("wrong token type")
        token_id = payload.get("jti")
        if not isinstance(token_id, str) or not 1 <= len(token_id) <= 64:
            raise TokenError("invalid token id")
        try:
            user_id = uuid.UUID(payload["sub"])
        except (ValueError, TypeError, AttributeError):
            raise TokenError("invalid subject") from None
        return AccessTokenClaims(
            user_id=user_id,
            token_id=token_id,
            issued_at=_from_numeric_date(payload["iat"]),
            expires_at=_from_numeric_date(payload["exp"]),
        )


def truncate_to_milliseconds(moment: datetime) -> datetime:
    """The precision used for token timestamps and their revocation checks."""
    return moment.replace(microsecond=moment.microsecond // 1000 * 1000)


def _numeric_date(moment: datetime) -> float:
    return round(moment.timestamp(), 3)


def _from_numeric_date(value: float) -> datetime:
    return truncate_to_milliseconds(datetime.fromtimestamp(round(float(value), 3), UTC))


def generate_refresh_token() -> str:
    """A new opaque refresh token (256 random bits, URL-safe)."""
    return secrets.token_urlsafe(REFRESH_TOKEN_BYTES)


def hash_refresh_token(token: str) -> str:
    """The SHA-256 hex digest stored in place of the refresh token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def refresh_token_matches(token: str, stored_hash: str) -> bool:
    """Constant-time comparison of a presented token with a stored hash."""
    return hmac.compare_digest(hash_refresh_token(token), stored_hash)
