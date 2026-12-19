"""Unit tests for e-mail normalisation."""

import pytest

from app.security.emails import InvalidEmailError, normalize_email


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("alice@example.com", "alice@example.com"),
        ("  Alice.Smith@Example.COM ", "alice.smith@example.com"),
        ("first+tag@sub.example.co.uk", "first+tag@sub.example.co.uk"),
        ("o'brien@example.ie", "o'brien@example.ie"),
        ("a@b-c.io", "a@b-c.io"),
    ],
)
def test_valid_addresses_are_normalised(raw: str, expected: str) -> None:
    assert normalize_email(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "no-at-sign",
        "@example.com",
        "alice@",
        "alice@localhost",
        "alice@example",
        "alice@@example.com",
        "al ice@example.com",
        ".alice@example.com",
        "alice.@example.com",
        "al..ice@example.com",
        "alice@-example.com",
        "alice@example-.com",
        "alice@exa_mple.com",
        "alice@example..com",
        "alice@192.168.0.1",
        '"quoted"@example.com',
        "alice@example.com\nx",
        "alice\x00@example.com",
        "a" * 65 + "@example.com",
        "a@" + "b" * 250 + ".com",
    ],
)
def test_invalid_addresses_are_rejected(raw: str) -> None:
    with pytest.raises(InvalidEmailError):
        normalize_email(raw)


def test_non_ascii_addresses_are_rejected_with_a_clear_message() -> None:
    with pytest.raises(InvalidEmailError, match="ASCII"):
        normalize_email("jörg@example.de")


def test_error_messages_do_not_echo_the_input() -> None:
    raw = "secret-looking-value@@example.com"
    with pytest.raises(InvalidEmailError) as error:
        normalize_email(raw)

    assert raw not in str(error.value)


def test_maximum_length_is_accepted() -> None:
    local = "a" * 64
    domain = ".".join(["b" * 63, "c" * 63, "d" * 57, "com"])
    email = f"{local}@{domain}"
    assert len(email) == 254

    assert normalize_email(email) == email
