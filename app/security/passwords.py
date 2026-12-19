"""Password policy and Argon2id password hashing.

Policy (NIST SP 800-63B style): length matters, composition rules do not.

* 12 to 128 characters, counted after Unicode NFKC normalisation, so that
  visually identical passwords typed on different keyboards hash the same.
* Not a single repeated character, no control characters, and not built
  around the account's e-mail address.

Hashing uses Argon2id through argon2-cffi. Each hash needs
``memory_cost`` KiB of RAM, so the number of simultaneous hashes is capped
per process: unbounded, 40 concurrent logins at the default cost would need
about 2.5 GB (measured in Phase 0).

Plaintext passwords never leave this module except as Argon2 hashes, and no
function here logs or returns them.
"""

import logging
import threading
import unicodedata
from typing import Self

from argon2 import PasswordHasher as Argon2Hasher
from argon2 import Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.core.config import Settings

MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 128
# How long a request waits for a free hashing slot before giving up.
HASH_SLOT_TIMEOUT_SECONDS = 10.0

logger = logging.getLogger("aegisrag.security.passwords")


class PasswordPolicyError(ValueError):
    """The password breaks the policy. The message is safe to show to users."""


class PasswordHasherBusyError(RuntimeError):
    """No hashing slot became free in time (the server is overloaded)."""


def normalize_password(password: str) -> str:
    """NFKC-normalise, so equivalent Unicode input always hashes the same."""
    return unicodedata.normalize("NFKC", password)


def validate_new_password(password: str, *, email: str | None = None) -> str:
    """Check a new password against the policy; return the normalised form.

    Only used when a password is set. Login never applies the policy, so a
    policy change cannot lock out existing users.
    """
    normalized = normalize_password(password)
    if len(normalized) < MIN_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )
    if len(normalized) > MAX_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"Password must be at most {MAX_PASSWORD_LENGTH} characters long."
        )
    if any(unicodedata.category(char) == "Cc" for char in normalized):
        raise PasswordPolicyError("Password must not contain control characters.")
    if len(set(normalized)) == 1:
        raise PasswordPolicyError("Password must not be a single repeated character.")
    if email:
        local_part = email.partition("@")[0].casefold()
        lowered = normalized.casefold()
        if lowered == email.casefold() or (len(local_part) >= 4 and local_part in lowered):
            raise PasswordPolicyError("Password must not contain your e-mail address.")
    return normalized


class PasswordHasher:
    """Argon2id hashing with a per-process limit on simultaneous hashes.

    Methods block (each call takes tens of milliseconds by design), so call
    them from FastAPI's thread pool (``def`` endpoints), never directly from
    ``async`` code.
    """

    def __init__(
        self,
        *,
        time_cost: int,
        memory_cost_kib: int,
        parallelism: int,
        max_concurrency: int,
    ) -> None:
        self._hasher = Argon2Hasher(
            time_cost=time_cost,
            memory_cost=memory_cost_kib,
            parallelism=parallelism,
            hash_len=32,
            salt_len=16,
            type=Type.ID,
        )
        self._slots = threading.BoundedSemaphore(max_concurrency)
        self._dummy_hash: str | None = None
        self._dummy_lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            time_cost=settings.password_hash_time_cost,
            memory_cost_kib=settings.password_hash_memory_kib,
            parallelism=settings.password_hash_parallelism,
            max_concurrency=settings.password_hash_max_concurrency,
        )

    def _acquire_slot(self) -> None:
        if not self._slots.acquire(timeout=HASH_SLOT_TIMEOUT_SECONDS):
            raise PasswordHasherBusyError("no password hashing slot available")

    def hash(self, password: str) -> str:
        """Hash a password (already checked with validate_new_password)."""
        normalized = normalize_password(password)
        self._acquire_slot()
        try:
            return self._hasher.hash(normalized)
        finally:
            self._slots.release()

    def verify(self, password_hash: str, password: str) -> bool:
        """True if the password matches. Never raises for a wrong password."""
        normalized = normalize_password(password)
        self._acquire_slot()
        try:
            return self._hasher.verify(password_hash, normalized)
        except VerifyMismatchError:
            return False
        except (InvalidHashError, VerificationError):
            # A corrupt or unsupported stored hash: deny, and log without data.
            logger.warning("password_hash_unusable")
            return False
        finally:
            self._slots.release()

    def needs_rehash(self, password_hash: str) -> bool:
        """True if the hash was made with different (older) parameters."""
        try:
            return self._hasher.check_needs_rehash(password_hash)
        except InvalidHashError:
            return True

    def verify_dummy(self, password: str) -> None:
        """Spend the same time as a real verification, for unknown accounts.

        Login calls this when no account matches, so response time does not
        reveal whether an e-mail address is registered.
        """
        if self._dummy_hash is None:
            with self._dummy_lock:
                if self._dummy_hash is None:
                    self._dummy_hash = self.hash("dummy-password-for-timing-only")
        self.verify(self._dummy_hash, password)
