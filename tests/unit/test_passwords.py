"""Unit tests for the password policy and Argon2id hashing.

Most tests use a deliberately cheap Argon2 cost (fast tests); one test uses
the real default cost to check the production configuration end to end.
"""

import logging
import threading
import time

import pytest

from app.security.passwords import (
    MAX_PASSWORD_LENGTH,
    PasswordHasher,
    PasswordHasherBusyError,
    PasswordPolicyError,
    normalize_password,
    validate_new_password,
)
from tests.support import SettingsFactory

GOOD_PASSWORD = "correct horse battery staple"


@pytest.fixture
def hasher() -> PasswordHasher:
    return PasswordHasher(time_cost=1, memory_cost_kib=8, parallelism=1, max_concurrency=4)


# --- Policy --------------------------------------------------------------------


def test_good_password_is_accepted() -> None:
    assert validate_new_password(GOOD_PASSWORD, email="alice@example.com") == GOOD_PASSWORD


@pytest.mark.parametrize(
    ("password", "message"),
    [
        ("a1b2c3d4e5f", "at least"),  # 11 characters, one below the minimum
        ("Short1!", "at least"),
        ("x" * (MAX_PASSWORD_LENGTH + 1), "at most"),
        ("z" * 20, "single repeated character"),
        ("line\nbreak-password-x", "control characters"),
        ("null\x00byte-password-x", "control characters"),
    ],
)
def test_policy_violations(password: str, message: str) -> None:
    with pytest.raises(PasswordPolicyError, match=message):
        validate_new_password(password)


@pytest.mark.parametrize("password", ["alice.smith@example.com", "my-ALICE.SMITH-password"])
def test_password_must_not_contain_the_email(password: str) -> None:
    with pytest.raises(PasswordPolicyError, match="e-mail"):
        validate_new_password(password, email="alice.smith@example.com")


def test_short_local_parts_are_not_matched() -> None:
    # "bob" is too short to be a meaningful match inside a long passphrase.
    assert validate_new_password("bobcat jumps over walls", email="bob@example.com")


def test_composition_rules_are_not_required() -> None:
    assert validate_new_password("all lowercase words only here")


def test_length_is_counted_after_normalisation() -> None:
    # "ﬃ" (one character) normalises to "ffi" (three characters).
    assert len(normalize_password("ﬃ" * 4)) == 12
    assert validate_new_password("ﬃ" * 2 + "abcdef") == "ffiffiabcdef"


def test_policy_error_messages_never_contain_the_password() -> None:
    secret = "Secret\x01Value-1234"
    with pytest.raises(PasswordPolicyError) as error:
        validate_new_password(secret)

    assert secret not in str(error.value)


# --- Hashing -------------------------------------------------------------------


def test_hash_is_argon2id_and_salted(hasher: PasswordHasher) -> None:
    first, second = hasher.hash(GOOD_PASSWORD), hasher.hash(GOOD_PASSWORD)

    assert first.startswith("$argon2id$v=19$")
    assert first != second
    assert GOOD_PASSWORD not in first


def test_verify_correct_and_wrong_passwords(hasher: PasswordHasher) -> None:
    stored = hasher.hash(GOOD_PASSWORD)

    assert hasher.verify(stored, GOOD_PASSWORD) is True
    assert hasher.verify(stored, GOOD_PASSWORD + "x") is False
    assert hasher.verify(stored, "") is False
    assert hasher.verify(stored, GOOD_PASSWORD.upper()) is False


def test_equivalent_unicode_input_verifies(hasher: PasswordHasher) -> None:
    composed = "caf\u00e9 au lait please"  # é as one code point
    decomposed = "cafe\u0301 au lait please"  # e + combining accent

    assert hasher.verify(hasher.hash(composed), decomposed) is True


def test_unusable_stored_hash_is_denied_and_logged_without_data(
    hasher: PasswordHasher, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="aegisrag.security.passwords"):
        assert hasher.verify("not-an-argon2-hash", GOOD_PASSWORD) is False

    assert "password_hash_unusable" in caplog.text
    assert GOOD_PASSWORD not in caplog.text


def test_needs_rehash_detects_old_parameters(hasher: PasswordHasher) -> None:
    stronger = PasswordHasher(time_cost=2, memory_cost_kib=16, parallelism=1, max_concurrency=1)
    old_hash = hasher.hash(GOOD_PASSWORD)

    assert stronger.needs_rehash(old_hash) is True
    assert stronger.needs_rehash(stronger.hash(GOOD_PASSWORD)) is False
    assert stronger.needs_rehash("garbage") is True


def test_dummy_verification_runs_a_real_hash(hasher: PasswordHasher) -> None:
    calls: list[str] = []
    original = hasher.verify

    def recording_verify(password_hash: str, password: str) -> bool:
        calls.append(password_hash)
        return original(password_hash, password)

    hasher.verify = recording_verify  # type: ignore[method-assign]
    hasher.verify_dummy("anything at all")
    hasher.verify_dummy("something else")

    assert len(calls) == 2
    assert calls[0] == calls[1]  # one dummy hash, computed once
    assert calls[0].startswith("$argon2id$")


def test_from_settings_uses_configured_cost(make_settings: SettingsFactory) -> None:
    hasher = PasswordHasher.from_settings(
        make_settings(password_hash_time_cost=2, password_hash_memory_kib=16, password_hash_parallelism=1)
    )

    assert "$m=16,t=2,p=1$" in hasher.hash(GOOD_PASSWORD)


def test_default_production_cost(make_settings: SettingsFactory) -> None:
    """The real default profile: RFC 9106 low-memory, verified end to end."""
    hasher = PasswordHasher.from_settings(make_settings())

    stored = hasher.hash(GOOD_PASSWORD)

    assert "$m=65536,t=3,p=4$" in stored
    assert hasher.verify(stored, GOOD_PASSWORD)


# --- Concurrency limit -----------------------------------------------------------


def test_concurrent_hashes_are_limited() -> None:
    hasher = PasswordHasher(time_cost=1, memory_cost_kib=8, parallelism=1, max_concurrency=2)
    active, peak = 0, 0
    lock = threading.Lock()
    real_hasher = hasher._hasher

    class SlowHasher:
        """Stands in for argon2's hasher and records how many run at once."""

        def hash(self, password: str) -> str:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return real_hasher.hash(password)

    hasher._hasher = SlowHasher()  # type: ignore[assignment]
    threads = [threading.Thread(target=hasher.hash, args=(GOOD_PASSWORD,)) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert peak == 2


def test_busy_error_when_no_slot_frees_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.security.passwords.HASH_SLOT_TIMEOUT_SECONDS", 0.05)
    hasher = PasswordHasher(time_cost=1, memory_cost_kib=8, parallelism=1, max_concurrency=1)
    hasher._slots.acquire()  # simulate a stuck, long-running hash
    try:
        with pytest.raises(PasswordHasherBusyError):
            hasher.hash(GOOD_PASSWORD)
    finally:
        hasher._slots.release()


def test_slots_are_released_after_errors(hasher: PasswordHasher) -> None:
    for _ in range(10):
        hasher.verify("not-a-hash", GOOD_PASSWORD)

    assert hasher.verify(hasher.hash(GOOD_PASSWORD), GOOD_PASSWORD)
