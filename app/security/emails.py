"""E-mail address normalisation for account identifiers.

Deliberately strict and dependency-free: the address is an account
identifier, and nothing is sent to it yet.

* Surrounding whitespace is removed and the whole address is lower-cased,
  so ``Alice@Example.com`` and ``alice@example.com`` are one account.
  (Strictly, the part before ``@`` may be case-sensitive, but no common
  provider treats it that way, and case-variant duplicates are a classic
  account-confusion problem.)
* ASCII only. Internationalised addresses can be added later.
* At most 254 characters (the limit for an address in an SMTP path), local
  part at most 64, and a domain with at least one dot.
"""

import re

MAX_EMAIL_LENGTH = 254
MAX_LOCAL_PART_LENGTH = 64

# Dot-atom local part: letters, digits and the RFC 5322 "atext" symbols,
# separated by single dots. Quoted local parts are not accepted.
_LOCAL_PART = re.compile(r"^[a-z0-9!#$%&'*+/=?^_`{|}~-]+(\.[a-z0-9!#$%&'*+/=?^_`{|}~-]+)*$")
_DOMAIN_LABEL = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")


class InvalidEmailError(ValueError):
    """The address is not acceptable. The message is safe to show to users."""


def normalize_email(raw: str) -> str:
    """Return the canonical form of an e-mail address, or raise InvalidEmailError."""
    email = raw.strip().lower()
    if not email or len(email) > MAX_EMAIL_LENGTH:
        raise InvalidEmailError("Enter a valid e-mail address.")
    if not email.isascii():
        raise InvalidEmailError("E-mail addresses must use ASCII characters.")
    local, at, domain = email.rpartition("@")
    if not at or not local or len(local) > MAX_LOCAL_PART_LENGTH or not _LOCAL_PART.match(local):
        raise InvalidEmailError("Enter a valid e-mail address.")
    labels = domain.split(".")
    if len(labels) < 2 or not all(_DOMAIN_LABEL.match(label) for label in labels):
        raise InvalidEmailError("Enter a valid e-mail address.")
    if labels[-1].isdigit():
        raise InvalidEmailError("Enter a valid e-mail address.")
    return email
