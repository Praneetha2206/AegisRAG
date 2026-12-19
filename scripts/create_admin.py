"""Create the first administrator account, or promote an existing account.

Administrators can only be created here, never through the API, so a fresh
installation has no path to administrative access for anonymous callers.

Usage (from the project root, with the virtual environment active):

    python -m scripts.create_admin --email admin@example.com
    python -m scripts.create_admin --email admin@example.com --promote-existing

The password is asked for interactively (twice, not echoed). For automated
setups, ``--password-stdin`` reads it from standard input instead. It is
never accepted as a command-line argument or environment variable, because
those end up in shell history and process listings.

Uses AEGIS_DATABASE_URL and the password-hashing settings from the
environment or .env. Run migrations first (``alembic upgrade head``).
"""

import argparse
import getpass
import sys
from collections.abc import Callable, Sequence
from typing import TextIO

from sqlalchemy import select

from app.core.config import Settings, get_settings
from app.db.models import Role, UserRole
from app.db.session import Database
from app.security.emails import InvalidEmailError, normalize_email
from app.security.passwords import PasswordHasher, PasswordPolicyError
from app.security.permissions import DEFAULT_ROLE, SystemRole
from app.services.exceptions import EmailAlreadyRegisteredError, RoleNotFoundError
from app.services.users import create_user, get_user_by_email

EXIT_OK, EXIT_ERROR = 0, 1


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.create_admin",
        description="Create an AegisRAG administrator account.",
    )
    parser.add_argument("--email", required=True, help="E-mail address of the administrator.")
    parser.add_argument("--display-name", help="Optional display name.")
    parser.add_argument(
        "--password-stdin",
        action="store_true",
        help="Read the password from standard input instead of prompting.",
    )
    parser.add_argument(
        "--promote-existing",
        action="store_true",
        help="Give the admin role to an existing account (its password is unchanged).",
    )
    return parser.parse_args(argv)


def _read_password(
    args: argparse.Namespace, prompt: Callable[[str], str], stdin: TextIO
) -> str | None:
    if args.password_stdin:
        return stdin.readline().rstrip("\r\n")
    first = prompt("Password: ")
    if prompt("Repeat password: ") != first:
        return None
    return first


def run(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    prompt: Callable[[str], str] = getpass.getpass,
    stdin: TextIO = sys.stdin,
    out: TextIO = sys.stdout,
) -> int:
    args = _parse_args(argv)
    settings = settings or get_settings()
    if settings.database_url is None:
        print("AEGIS_DATABASE_URL is not set.", file=out)
        return EXIT_ERROR
    try:
        email = normalize_email(args.email)
    except InvalidEmailError as error:
        print(str(error), file=out)
        return EXIT_ERROR

    database = Database.from_settings(settings)
    try:
        with database.session() as session, session.begin():
            admin_role = session.scalar(select(Role).where(Role.name == SystemRole.ADMIN.value))
            if admin_role is None:
                print("The admin role does not exist. Run 'alembic upgrade head' first.", file=out)
                return EXIT_ERROR

            existing = get_user_by_email(session, email)
            if existing is not None:
                if not args.promote_existing:
                    print(
                        "An account with this e-mail already exists. "
                        "Use --promote-existing to make it an administrator.",
                        file=out,
                    )
                    return EXIT_ERROR
                already = session.get(UserRole, (existing.id, admin_role.id)) is not None
                if not already:
                    session.add(UserRole(user_id=existing.id, role_id=admin_role.id))
                state = "already an administrator" if already else "promoted to administrator"
                print(f"Account {existing.id} {state} (status: {existing.status}).", file=out)
                return EXIT_OK

            password = _read_password(args, prompt, stdin)
            if password is None:
                print("The passwords do not match.", file=out)
                return EXIT_ERROR
            user = create_user(
                session,
                email=email,
                password=password,
                hasher=PasswordHasher.from_settings(settings),
                display_name=args.display_name,
                role_names=(SystemRole.ADMIN.value, DEFAULT_ROLE.value),
            )
            print(f"Administrator account created: {user.id}", file=out)
            return EXIT_OK
    except (PasswordPolicyError, EmailAlreadyRegisteredError, RoleNotFoundError) as error:
        print(str(error), file=out)
        return EXIT_ERROR
    finally:
        database.dispose()


if __name__ == "__main__":
    sys.exit(run())
